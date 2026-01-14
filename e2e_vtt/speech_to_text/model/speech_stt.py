import os
import tempfile
import logging
import time
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, UploadFile
from typing import Optional, Tuple, Dict
from faster_whisper import WhisperModel
import threading
import wave
import struct

logger = logging.getLogger(__name__)

class SpeechSTT:
    
    def __init__(self, model_name: str, max_file_size: int, max_concurrent: int = 3):
        self.ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3', '.m4a', '.flac'}
        self.ALLOWED_MIME_TYPES = {
            'audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/wave',
            'audio/m4a', 'audio/flac', 'audio/x-flac'
        }
        self.MAX_FILE_SIZE = max_file_size * 1024 * 1024
        self.model_name = model_name
        self.model = None
        self._warmup_done = False
        self._model_lock = threading.Lock()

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
    # 🔧 Helper: Audio Duration
    # ========================
    def analyze_audio_duration(self, audio_file_path: str) -> Optional[float]:
        try:
            with wave.open(audio_file_path, 'rb') as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                duration = frames / float(rate)
                return duration
        except Exception as e:
            # For non-WAV, return None (we'll rely on file size as fallback if needed)
            logger.warning(f"Could not analyze duration (non-WAV?): {e}")
            return None

    # ========================
    # ✅ SOLUSI 1: Save file dengan jaminan utuh
    # ========================
    def save_to_temp_file(self, file: UploadFile) -> str:
        start_time = time.time()
        self._log_timestamp("Saving uploaded file to temporary location (ensuring full upload)...")

        try:
            # Baca SEMUA konten sekaligus → ini akan memblokir sampai seluruh file diterima
            file_content = file.file.read()  # 🔑 KUNCI: menunggu upload selesai

            file_extension = Path(file.filename).suffix.lower() if file.filename else ".wav"
            temp_fd, temp_path = tempfile.mkstemp(suffix=file_extension, prefix="speech_")
            
            try:
                os.write(temp_fd, file_content)
                os.fsync(temp_fd)  # 🔥 Pastikan data benar-benar tersimpan di disk
            finally:
                os.close(temp_fd)

            self._log_timestamp(f"✅ File saved and fully flushed to: {temp_path}", start_time)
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
    # ✅ Validasi dasar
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
    # ✅ SOLUSI 2: Transcribe tanpa batasan yang hentikan dini
    # ========================
    def transcribe_simple_complete(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        Transcribe seluruh audio SAMPAI AKHIR, tanpa henti dini.
        - VAD dimatikan
        - Semua threshold dinonaktifkan
        """
        overall_start = time.time()
        self._log_timestamp("🎙️ Starting COMPLETE transcription (no early stop)...")

        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")

        try:
            # 🔥 SOLUSI 2: Nonaktifkan VAD dan semua threshold yang berisiko hentikan inference
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                language=language,
                beam_size=3,
                best_of=2,
                temperature=0.0,
                # --- KRITIS: MATIKAN SEMUA YANG BISA HENTIKAN DINI ---
                vad_filter=False,                # ← Matikan VAD
                condition_on_previous_text=False,
                log_prob_threshold=None,         # ← Biarkan default (tidak hentikan)
                no_speech_threshold=None,        # ← Biarkan default
                compression_ratio_threshold=None, # ← Biarkan default
                # -------------------------------------------------
            )

            # Konsumsi SEMUA segment sampai habis
            segments_list = list(segments_generator)

            # Format hasil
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

            # Logging info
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
                "method": "complete_no_vad_no_threshold"
            }

            self._log_timestamp(
                f"✅ Transcription DONE. "
                f"Audio: {audio_duration:.2f}s, "
                f"Last segment: {last_end:.2f}s, "
                f"Gap: {gap:.2f}s",
                overall_start
            )

            # Peringatan jika ada gap signifikan (untuk debugging)
            if gap > 3.0:
                logger.warning(f"⚠️ Possible truncation: {gap:.2f}s of audio not transcribed!")

            return transcribed_text, confidence_score, transcription_info

        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    # ========================
    # 🚀 Main Processing Flow
    # ========================
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float, Dict]:
        process_start = time.time()
        self._log_timestamp(f"===== Processing: {file.filename} =====")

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

            # ✅ SOLUSI 1: Simpan file — pastikan utuh
            temp_file_path = self.save_to_temp_file(file)

            # ✅ SOLUSI 2: Transcribe lengkap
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