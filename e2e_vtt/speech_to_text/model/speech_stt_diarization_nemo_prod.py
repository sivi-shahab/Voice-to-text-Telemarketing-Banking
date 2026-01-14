import os
import tempfile
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any
from fastapi import HTTPException, UploadFile
from faster_whisper import WhisperModel
import threading
import wave
import struct
import numpy as np

os.environ["HF_HOME"] = "/data/.cache/huggingface" 

# Import untuk NeMo diarization
try:
    import nemo.collections.asr as nemo_asr
    import torch
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("NVIDIA NeMo not available. Diarization disabled.")

logger = logging.getLogger(__name__)

class SpeakerSegment:
    """Data class untuk segment dengan informasi pembicara"""
    def __init__(self, start: float, end: float, text: str, speaker: str, confidence: Optional[float] = None):
        self.start = start
        self.end = end
        self.text = text
        self.speaker = speaker
        self.confidence = confidence

class SpeechSTT:
    
    def __init__(
        self, 
        model_name: str, 
        max_file_size: int, 
        max_concurrent: int = 3,
        diarization_enabled: bool = False,
        diarization_model: str = "titanet_large",
        device: str = "cuda"
    ):
        self.ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac'}
        self.ALLOWED_MIME_TYPES = {
            'audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/wave',
            'audio/m4a', 'audio/flac', 'audio/x-flac', 'audio/x-wav'
        }
        self.MAX_FILE_SIZE = max_file_size * 1024 * 1024
        self.model_name = model_name
        self.model = None
        
        # Simpan default setting
        self._default_diarization_enabled = diarization_enabled and DIARIZATION_AVAILABLE
        self.diarization_enabled = self._default_diarization_enabled
        
        self.diarization_model_name = diarization_model
        self.device = device
        self.speaker_model = None
        self._warmup_done = False
        self._model_lock = threading.Lock()
        
        if self.diarization_enabled:
            logger.info(f"Diarization enabled using NeMo model: {self.diarization_model_name}")
        else:
            logger.info(f"Diarization disabled. Available: {DIARIZATION_AVAILABLE}")
    
    def _log_timestamp(self, message: str, start_time: float = None, job_id: str = None):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        prefix = f"[Job: {job_id}]" if job_id else ""
        
        if start_time:
            duration = time.time() - start_time
            logger.info(f"[{timestamp}] {prefix} {message} (Duration: {duration:.3f}s)")
        else:
            logger.info(f"[{timestamp}] {prefix} {message}")

    # ========================
    # 🔒 Model Initialization
    # ========================
    def load_model(self):
        start_time = time.time()
        self._log_timestamp(f"Initializing Whisper model: {self.model_name}")
        try:
            self.model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type="float16" if self.device == "cuda" else "int8"
            )
            self._log_timestamp(f"Whisper model initialized successfully ({self.device.upper()})", start_time)
            self._warmup_model()
        except Exception as e:
            logger.error(f"Failed to initialize Whisper model on {self.device}: {str(e)}")
            try:
                self._log_timestamp("Falling back to CPU model...")
                cpu_start = time.time()
                self.model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8"
                )
                self._log_timestamp("CPU Whisper model initialized successfully", cpu_start)
                self._warmup_model()
            except Exception as cpu_error:
                logger.error(f"Failed to initialize CPU model: {str(cpu_error)}")
                self.model = None
        
        # Load diarization model jika diaktifkan
        if self.diarization_enabled:
            self._load_diarization_model()

    def _load_diarization_model(self):
        """Load NeMo speaker diarization model"""
        try:
            if not DIARIZATION_AVAILABLE:
                logger.warning("NeMo not available. Diarization disabled.")
                self.diarization_enabled = False
                return
                
            start_time = time.time()
            self._log_timestamp(f"Loading NeMo diarization model: {self.diarization_model_name}")
            
            # Load speaker embedding model
            self.speaker_model = nemo_asr.models.EncDecSpeakerLabelModel.from_pretrained(
                model_name=f"nvidia/{self.diarization_model_name}"
            )
            
            # Move to appropriate device
            self.speaker_model = self.speaker_model.to(self.device)
            self.speaker_model.eval()
            
            self._log_timestamp(f"NeMo diarization model loaded ({self.device.upper()})", start_time)
            
            # Log model info
            total_params = sum(p.numel() for p in self.speaker_model.parameters())
            logger.info(f"Diarization model parameters: {total_params:,}")
            
        except Exception as e:
            logger.error(f"Failed to load NeMo diarization model: {str(e)}")
            self.diarization_enabled = False
            self.speaker_model = None

    def _warmup_model(self):
        if self.model and not self._warmup_done:
            try:
                warmup_start = time.time()
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as dummy_audio:
                    with wave.open(dummy_audio.name, 'w') as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(16000)
                        silent_frames = b''.join([struct.pack('<h', 0) for _ in range(32000)])
                        wav_file.writeframes(silent_frames)
                    segments, _ = self.model.transcribe(dummy_audio.name, beam_size=1, vad_filter=False)
                    list(segments)
                os.unlink(dummy_audio.name)
                self._warmup_done = True
                self._log_timestamp("Model warm-up completed", warmup_start)
            except Exception as e:
                logger.warning(f"Model warm-up failed: {e}")

    # ========================
    # 🎤 NeMo Diarization Methods
    # ========================
    def perform_diarization(self, audio_file_path: str) -> List[Dict[str, Any]]:
        """
        Melakukan diarization menggunakan NeMo
        Returns:
            List of dict dengan keys: 'start', 'end', 'speaker'
        """
        if not self.diarization_enabled or not self.speaker_model:
            return []
        
        try:
            start_time = time.time()
            self._log_timestamp("Starting NeMo diarization...")
            
            # Load audio file
            import soundfile as sf
            
            audio, sample_rate = sf.read(audio_file_path)
            
            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)
            
            # Resample to 16kHz if needed
            if sample_rate != 16000:
                from scipy import signal
                audio = signal.resample_poly(audio, 16000, sample_rate)
                sample_rate = 16000
            
            # Segment audio into chunks (3-second windows with 1.5-second overlap)
            window_size = 3.0  # seconds
            hop_size = 1.5     # seconds
            samples_per_window = int(window_size * sample_rate)
            hop_samples = int(hop_size * sample_rate)
            
            segments = []
            embeddings = []
            
            # Extract embeddings for each segment
            for i in range(0, len(audio) - samples_per_window, hop_samples):
                segment = audio[i:i + samples_per_window]
                start_time_seg = i / sample_rate
                end_time_seg = (i + samples_per_window) / sample_rate
                
                # Convert to tensor
                segment_tensor = torch.from_numpy(segment).float().to(self.device)
                
                # Get speaker embedding
                with torch.no_grad():
                    embedding = self.speaker_model.get_embedding(segment_tensor.unsqueeze(0))
                    embeddings.append(embedding.cpu().numpy())
                    segments.append({
                        'start': start_time_seg,
                        'end': end_time_seg,
                        'embedding': embedding.cpu().numpy()
                    })
            
            # Cluster embeddings to identify speakers
            speaker_segments = self._cluster_speakers(segments, embeddings)
            
            self._log_timestamp(f"Diarization completed. Found {len(speaker_segments)} segments", start_time)
            
            # Log distribusi pembicara
            speakers = {}
            for seg in speaker_segments:
                speaker = seg['speaker']
                duration = seg['end'] - seg['start']
                speakers[speaker] = speakers.get(speaker, 0) + duration
            
            for speaker, total_duration in speakers.items():
                logger.info(f"Speaker {speaker}: {total_duration:.2f}s")
            
            return speaker_segments
            
        except Exception as e:
            logger.error(f"Diarization failed: {str(e)}", exc_info=True)
            return []

    def _cluster_speakers(self, segments: List[Dict], embeddings: List[np.ndarray]) -> List[Dict]:
        """Cluster embeddings untuk mengidentifikasi speaker"""
        from sklearn.cluster import AgglomerativeClustering
        
        if len(embeddings) < 2:
            # Tidak cukup data untuk clustering
            return [{
                'start': seg['start'],
                'end': seg['end'],
                'speaker': 'SPEAKER_00'
            } for seg in segments]
        
        # Stack embeddings
        X = np.vstack([e.squeeze() for e in embeddings])
        
        # Cluster menggunakan Agglomerative Clustering
        n_clusters = min(5, len(embeddings))  # Maksimal 5 speaker
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric='cosine',
            linkage='average'
        ).fit(X)
        
        # Assign speaker labels
        speaker_segments = []
        for i, seg in enumerate(segments):
            speaker_segments.append({
                'start': seg['start'],
                'end': seg['end'],
                'speaker': f'SPEAKER_{clustering.labels_[i]:02d}',
                'confidence': 0.8  # Default confidence
            })
        
        return speaker_segments

    def align_speakers_with_transcription(
        self, 
        whisper_segments: List[Any], 
        diarization_segments: List[Dict[str, Any]]
    ) -> List[SpeakerSegment]:
        """
        Align hasil transcription dengan diarization segments
        """
        if not diarization_segments:
            # Jika tidak ada diarization, kembalikan hasil biasa
            return [
                SpeakerSegment(
                    start=seg.start,
                    end=seg.end,
                    text=seg.text,
                    speaker="SPEAKER_00",
                    confidence=getattr(seg, 'confidence', None)
                )
                for seg in whisper_segments
            ]
        
        aligned_segments = []
        
        for whisper_seg in whisper_segments:
            seg_start = whisper_seg.start
            seg_end = whisper_seg.end
            seg_text = whisper_seg.text
            seg_confidence = getattr(whisper_seg, 'confidence', None)
            
            # Cari speaker yang paling overlap dengan segment ini
            best_speaker = None
            max_overlap = 0
            
            for diar_seg in diarization_segments:
                diar_start = diar_seg['start']
                diar_end = diar_seg['end']
                
                # Hitung overlap
                overlap_start = max(seg_start, diar_start)
                overlap_end = min(seg_end, diar_end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = diar_seg['speaker']
            
            # Jika tidak ada overlap, cari speaker terdekat
            if not best_speaker and diarization_segments:
                # Cari speaker dengan waktu mulai terdekat
                closest_segment = min(
                    diarization_segments,
                    key=lambda x: min(abs(x['start'] - seg_start), abs(x['end'] - seg_end))
                )
                best_speaker = closest_segment['speaker']
            
            aligned_segments.append(
                SpeakerSegment(
                    start=seg_start,
                    end=seg_end,
                    text=seg_text,
                    speaker=best_speaker or "UNKNOWN",
                    confidence=seg_confidence
                )
            )
        
        return aligned_segments

    def format_output_with_speakers(
        self, 
        aligned_segments: List[SpeakerSegment],
        include_raw_segments: bool = False
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Format output dengan informasi pembicara
        """
        # Format teks dengan pembicara
        formatted_text_parts = []
        current_speaker = None
        
        for seg in aligned_segments:
            if seg.speaker != current_speaker:
                formatted_text_parts.append(f"\n[{seg.speaker}]:")
                current_speaker = seg.speaker
            
            time_str = f"[{seg.start:.2f}s-{seg.end:.2f}s]"
            confidence_str = f" (conf: {seg.confidence:.2f})" if seg.confidence else ""
            formatted_text_parts.append(f"  {time_str} {seg.text}{confidence_str}")
        
        formatted_text = "\n".join(formatted_text_parts).strip()
        
        # Hitung statistik pembicara
        speaker_stats = {}
        for seg in aligned_segments:
            speaker = seg.speaker
            duration = seg.end - seg.start
            
            if speaker not in speaker_stats:
                speaker_stats[speaker] = {
                    'total_duration': 0,
                    'segment_count': 0,
                    'text_length': 0,
                    'avg_confidence': 0
                }
            
            stats = speaker_stats[speaker]
            stats['total_duration'] += duration
            stats['segment_count'] += 1
            stats['text_length'] += len(seg.text)
            if seg.confidence:
                stats['avg_confidence'] = (stats['avg_confidence'] * (stats['segment_count'] - 1) + seg.confidence) / stats['segment_count']
        
        # Metadata
        metadata = {
            "speaker_count": len(speaker_stats),
            "speaker_statistics": speaker_stats,
            "total_segments": len(aligned_segments),
            "diarization_enabled": True,
            "diarization_model": self.diarization_model_name,
            "diarization_framework": "nemo",
            "transcription_method": "whisper_with_diarization"
        }
        
        if include_raw_segments:
            metadata["raw_segments"] = [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "speaker": seg.speaker,
                    "confidence": seg.confidence
                }
                for seg in aligned_segments
            ]
        
        return formatted_text, metadata

    # ========================
    # 🎙️ Enhanced Transcription with Diarization
    # ========================
    def transcribe_with_diarization(
        self, 
        audio_file_path: str, 
        language: str = "id"
    ) -> Tuple[str, float, dict]:
        """
        Transcribe audio dengan diarization menggunakan NeMo
        """
        overall_start = time.time()
        self._log_timestamp("🎙️ Starting transcription with NeMo diarization...")

        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")

        try:
            # Lakukan diarization terlebih dahulu (jika diaktifkan)
            diarization_segments = []
            if self.diarization_enabled:
                diarization_segments = self.perform_diarization(audio_file_path)
            
            # Transcribe dengan Whisper
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                language=language,
                beam_size=3,
                best_of=2,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                log_prob_threshold=None,
                no_speech_threshold=None,
                compression_ratio_threshold=None,
            )

            # Konversi ke list
            whisper_segments = list(segments_generator)
            
            # Align dengan diarization
            aligned_segments = self.align_speakers_with_transcription(
                whisper_segments, 
                diarization_segments
            )
            
            # Format output
            transcribed_text, metadata = self.format_output_with_speakers(
                aligned_segments,
                include_raw_segments=True
            )
            
            confidence_score = getattr(info, 'language_probability', 0.95)
            
            # Tambahkan info tambahan ke metadata
            audio_duration = self.analyze_audio_duration(audio_file_path)
            last_end = max((s.end for s in aligned_segments), default=0)
            gap = (audio_duration - last_end) if audio_duration else 0
            
            transcription_info = {
                **metadata,
                "detected_language": info.language,
                "language_probability": getattr(info, 'language_probability', None),
                "processing_time_sec": time.time() - overall_start,
                "audio_duration_sec": audio_duration,
                "last_segment_end_sec": last_end,
                "truncation_gap_sec": gap,
                "whisper_segments_count": len(whisper_segments),
                "diarization_segments_count": len(diarization_segments)
            }

            self._log_timestamp(
                f"✅ Transcription DONE. "
                f"Speakers: {transcription_info['speaker_count']}, "
                f"Audio: {audio_duration:.2f}s",
                overall_start
            )

            return transcribed_text, confidence_score, transcription_info

        except Exception as e:
            logger.error(f"Transcription error: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    # ========================
    # 🔧 Helper Methods
    # ========================
    def analyze_audio_duration(self, audio_file_path: str) -> Optional[float]:
        try:
            with wave.open(audio_file_path, 'rb') as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                duration = frames / float(rate)
                return duration
        except Exception as e:
            logger.warning(f"Could not analyze duration (non-WAV?): {e}")
            return None

    def save_to_temp_file(self, file: UploadFile) -> str:
        start_time = time.time()
        self._log_timestamp("Saving uploaded file to temporary location...")

        try:
            file_content = file.file.read()
            file_extension = Path(file.filename).suffix.lower() if file.filename else ".wav"
            temp_fd, temp_path = tempfile.mkstemp(suffix=file_extension, prefix="speech_")
            
            try:
                os.write(temp_fd, file_content)
                os.fsync(temp_fd)
            finally:
                os.close(temp_fd)

            self._log_timestamp(f"✅ File saved to: {temp_path}", start_time)
            return temp_path

        except Exception as e:
            logger.error(f"Error saving uploaded file: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail="Failed to save uploaded audio file")

    def cleanup_temp_file(self, file_path: str):
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                self._log_timestamp(f"Cleaned up temporary file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up temp file {file_path}: {e}")

    # ========================
    # ✅ Validation Methods
    # ========================
    def validate_audio_file(self, file: UploadFile) -> bool:
        file_extension = Path(file.filename).suffix.lower() if file.filename else ""
        if file_extension not in self.ALLOWED_AUDIO_EXTENSIONS:
            return False
        if file.content_type and file.content_type.lower() not in self.ALLOWED_MIME_TYPES:
            return False
        return True

    def validate_file_size(self, file: UploadFile) -> int:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
        if file_size > self.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Max: {self.MAX_FILE_SIZE // (1024*1024)} MB."
            )
        return file_size

    # ========================
    # 🚀 Main Processing Flow
    # ========================
    def process_audio_file(
        self, 
        file: UploadFile, 
        language: str = "id",
        enable_diarization: Optional[bool] = None
    ) -> Tuple[str, float, Dict]:
        """
        Process audio file dengan atau tanpa diarization
        
        Args:
            file: UploadFile
            language: Bahasa untuk transcription
            enable_diarization: Override diarization setting (optional)
        """
        process_start = time.time()
        self._log_timestamp(f"===== Processing: {file.filename} =====")
        
        # Tentukan apakah akan menggunakan diarization
        use_diarization = enable_diarization if enable_diarization is not None else self.diarization_enabled
        
        self._log_timestamp(f"Diarization mode: {'ENABLED' if use_diarization else 'DISABLED'}")
        
        temp_file_path = None
        try:
            # Validasi format
            if not self.validate_audio_file(file):
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid format. Supported: {', '.join(self.ALLOWED_AUDIO_EXTENSIONS)}"
                )

            # Validasi ukuran
            file_size = self.validate_file_size(file)

            # Simpan file
            temp_file_path = self.save_to_temp_file(file)
            
            # Pilih metode berdasarkan diarization
            if use_diarization:
                # Pastikan model diarization sudah loaded
                if not self.speaker_model and DIARIZATION_AVAILABLE:
                    self._log_timestamp("Loading diarization model...")
                    self._load_diarization_model()
                
                # Gunakan metode dengan diarization
                result = self.transcribe_with_diarization(temp_file_path, language)
            else:
                # Gunakan metode simple tanpa diarization
                result = self.transcribe_simple_complete(temp_file_path, language)
            
            total_time = time.time() - process_start
            self._log_timestamp(f"===== ✅ SUCCESS - Total time: {total_time:.2f}s =====", process_start)
            
            return result
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Processing failed: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail="Internal error during transcription")
        finally:
            if temp_file_path:
                self.cleanup_temp_file(temp_file_path)

    # ========================
    # 🔄 Original Method (untuk compatibility)
    # ========================
    def transcribe_simple_complete(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        Original transcription method tanpa diarization
        """
        overall_start = time.time()
        self._log_timestamp("🎙️ Starting transcription (no diarization)...")

        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")

        try:
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                language=language,
                beam_size=3,
                best_of=2,
                temperature=0.0,
                vad_filter=False,
                condition_on_previous_text=False,
                log_prob_threshold=None,
                no_speech_threshold=None,
                compression_ratio_threshold=None,
            )

            segments_list = list(segments_generator)

            # Format tanpa pembicara
            segment_texts = []
            for segment in segments_list:
                h_s = int(segment.start // 3600)
                m_s = int((segment.start % 3600) // 60)
                s_s = segment.start % 60
                h_e = int(segment.end // 3600)
                m_e = int((segment.end % 3600) // 60)
                s_e = segment.end % 60
                segment_texts.append(f"[{h_s:02}:{m_s:02}:{s_s:05.2f} -> {h_e:02}:{m_e:02}:{s_e:05.2f}] {segment.text}")

            transcribed_text = "\n".join(segment_texts)
            confidence_score = getattr(info, 'language_probability', 0.95)

            audio_duration = self.analyze_audio_duration(audio_file_path)
            last_end = max((s.end for s in segments_list), default=0)
            gap = (audio_duration - last_end) if audio_duration else 0

            transcription_info = {
                "detected_language": info.language,
                "language_probability": getattr(info, 'language_probability', None),
                "processing_time_sec": time.time() - overall_start,
                "segments_count": len(segments_list),
                "audio_duration_sec": audio_duration,
                "last_segment_end_sec": last_end,
                "truncation_gap_sec": gap,
                "method": "whisper_only",
                "speaker_count": 1,
                "speaker_statistics": {"SPEAKER_00": {"total_duration": audio_duration}},
                "diarization_enabled": False,
                "diarization_framework": "none"
            }

            self._log_timestamp(
                f"✅ Transcription DONE. Audio: {audio_duration:.2f}s",
                overall_start
            )

            return transcribed_text, confidence_score, transcription_info

        except Exception as e:
            logger.error(f"Transcription error: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")