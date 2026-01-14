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
import json
from dataclasses import dataclass

# Import untuk diarization (try-except untuk handle jika tidak ada)
try:
    from pyannote.audio import Pipeline
    from pyannote.core import Segment
    DIARIZATION_AVAILABLE = True
except ImportError:
    DIARIZATION_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("pyannote.audio not available. Diarization disabled.")

logger = logging.getLogger(__name__)

@dataclass
class SpeakerSegment:
    """Data class untuk segment dengan informasi pembicara"""
    start: float
    end: float
    text: str
    speaker: str
    confidence: Optional[float] = None

class SpeechSTT:
    
    def __init__(
        self, 
        model_name: str, 
        max_file_size: int, 
        max_concurrent: int = 3,
        diarization_enabled: bool = False,
        diarization_model_path: Optional[str] = None,
        hf_token: Optional[str] = None
    ):
        self.ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac'}
        self.ALLOWED_MIME_TYPES = {
            'audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/wave',
            'audio/m4a', 'audio/flac', 'audio/x-flac'
        }
        self.MAX_FILE_SIZE = max_file_size * 1024 * 1024
        self.model_name = model_name
        self.model = None
        self.diarization_enabled = diarization_enabled and DIARIZATION_AVAILABLE
        self.diarization_pipeline = None
        self.diarization_model_path = diarization_model_path or "./speaker-diarization-3.1-model"
        self.hf_token = hf_token
        self._warmup_done = False
        self._model_lock = threading.Lock()
        
        if self.diarization_enabled:
            logger.info(f"Diarization enabled. Model path: {self.diarization_model_path}")
            if not os.path.exists(self.diarization_model_path):
                logger.warning(f"Diarization model path not found: {self.diarization_model_path}")
    
    def _log_timestamp(self, message: str, start_time: float = None):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if start_time:
            duration = time.time() - start_time
            logger.info(f"[{timestamp}] {message} (Duration: {duration:.3f}s)")
        else:
            logger.info(f"[{timestamp}] {message}")

    # ========================
    # 🔒 Model Initialization
    # ========================
    def load_model(self):
        start_time = time.time()
        self._log_timestamp(f"Initializing Whisper model: {self.model_name}")
        try:
            self.model = WhisperModel(
                self.model_name,
                device="cuda",
                compute_type="float16"
            )
            self._log_timestamp("Whisper model initialized successfully (GPU)", start_time)
            self._warmup_model()
        except Exception as e:
            logger.error(f"Failed to initialize Whisper model on GPU: {str(e)}")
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
        """Load pyannote diarization model dari lokal"""
        try:
            start_time = time.time()
            
            # Cek apakah path model lokal ada
            model_path = Path(self.diarization_model_path)
            if not model_path.exists():
                logger.warning(f"Diarization model path not found: {model_path}")
                logger.info("Attempting to download from Hugging Face...")
                self._download_diarization_model()
                return
            
            self._log_timestamp(f"Loading diarization model from: {model_path}")
            
            # Load dari path lokal
            self.diarization_pipeline = Pipeline.from_pretrained(
                str(model_path),
                use_auth_token=False  # Tidak perlu token untuk model lokal
            )
            
            # Cek device yang tersedia
            try:
                import torch
                if torch.cuda.is_available():
                    self.diarization_pipeline.to(torch.device("cuda"))
                    self._log_timestamp("Diarization model loaded (GPU)", start_time)
                else:
                    self.diarization_pipeline.to(torch.device("cpu"))
                    self._log_timestamp("Diarization model loaded (CPU)", start_time)
            except:
                self._log_timestamp("Diarization model loaded (device auto)", start_time)
                
        except Exception as e:
            logger.error(f"Failed to load diarization model: {str(e)}")
            self.diarization_enabled = False
            self.diarization_pipeline = None

    def _download_diarization_model(self):
        """Download diarization model jika tidak ada secara lokal"""
        try:
            if not self.hf_token:
                logger.warning("No Hugging Face token provided for diarization download")
                self.diarization_enabled = False
                return
            
            from huggingface_hub import snapshot_download
            
            self._log_timestamp("Downloading diarization model from Hugging Face...")
            
            # Download model
            model_path = snapshot_download(
                repo_id="pyannote/speaker-diarization-3.1",
                token=self.hf_token,
                local_dir=self.diarization_model_path,
                local_files_only=False
            )
            
            self._log_timestamp(f"Diarization model downloaded to: {model_path}")
            
            # Update path
            self.diarization_model_path = model_path
            
            # Coba load lagi
            self._load_diarization_model()
            
        except Exception as e:
            logger.error(f"Failed to download diarization model: {str(e)}")
            self.diarization_enabled = False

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
    # 🎤 Diarization Methods
    # ========================
    def perform_diarization(self, audio_file_path: str) -> List[Dict[str, Any]]:
        """
        Melakukan diarization untuk mengidentifikasi pembicara
        
        Returns:
            List of dict dengan keys: 'start', 'end', 'speaker'
        """
        if not self.diarization_enabled or not self.diarization_pipeline:
            return []
        
        try:
            start_time = time.time()
            self._log_timestamp("Starting diarization...")
            
            # Jalankan diarization
            diarization_result = self.diarization_pipeline(audio_file_path)
            
            # Format hasil
            speaker_segments = []
            for segment, _, speaker in diarization_result.itertracks(yield_label=True):
                speaker_segments.append({
                    'start': segment.start,
                    'end': segment.end,
                    'speaker': speaker,
                    'duration': segment.end - segment.start
                })
            
            self._log_timestamp(f"Diarization completed. Found {len(speaker_segments)} segments", start_time)
            
            # Log distribusi pembicara
            speakers = {}
            for seg in speaker_segments:
                speaker = seg['speaker']
                duration = seg['duration']
                speakers[speaker] = speakers.get(speaker, 0) + duration
            
            for speaker, total_duration in speakers.items():
                logger.info(f"Speaker {speaker}: {total_duration:.2f}s")
            
            return speaker_segments
            
        except Exception as e:
            logger.error(f"Diarization failed: {str(e)}")
            return []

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
            "diarization_enabled": self.diarization_enabled,
            "diarization_model_source": "local" if os.path.exists(self.diarization_model_path) else "downloaded",
            "transcription_method": "whisper_with_diarization" if self.diarization_enabled else "whisper_only"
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
        Transcribe audio dengan diarization
        """
        overall_start = time.time()
        self._log_timestamp("🎙️ Starting transcription with diarization...")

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
            logger.error(f"Transcription error: {str(e)}")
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
            logger.error(f"Error saving uploaded file: {str(e)}")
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

            # Transcribe (dengan atau tanpa diarization)
            if use_diarization:
                result = self.transcribe_with_diarization(temp_file_path, language)
            else:
                result = self.transcribe_simple_complete(temp_file_path, language)

            total_time = time.time() - process_start
            self._log_timestamp(f"===== ✅ SUCCESS - Total time: {total_time:.2f}s =====", process_start)

            return result

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Processing failed: {str(e)}")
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
                "diarization_enabled": False
            }

            self._log_timestamp(
                f"✅ Transcription DONE. Audio: {audio_duration:.2f}s",
                overall_start
            )

            return transcribed_text, confidence_score, transcription_info

        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")