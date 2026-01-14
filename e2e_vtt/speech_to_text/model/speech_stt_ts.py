import os
import tempfile
import shutil
import logging
import time
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, UploadFile
from typing import Optional, Tuple
from faster_whisper import WhisperModel

# Configure logging
logger = logging.getLogger(__name__)

class SpeechSTT:
    
    def __init__(self, model_name: str, max_file_size: int):
        self.ALLOWED_AUDIO_EXTENSIONS = {'.wav', '.mp3'}
        self.ALLOWED_MIME_TYPES = {
            'audio/wav', 'audio/mp3', 'audio/mpeg', 'audio/wave'
        }
        self.MAX_FILE_SIZE = max_file_size * 1024 * 1024
        self.model_name = model_name
        self.model = None

    def _log_timestamp(self, message: str, start_time: float = None):
        """Helper untuk log dengan timestamp dan durasi"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if start_time:
            duration = time.time() - start_time
            logger.info(f"[{timestamp}] {message} (Duration: {duration:.3f}s)")
        else:
            logger.info(f"[{timestamp}] {message}")

    def load_model(self):
        """Load Whisper model once per worker process."""
        start_time = time.time()
        self._log_timestamp(f"Initializing Whisper model: {self.model_name}")
        
        try:
            model_load_start = time.time()
            self.model = WhisperModel(
                self.model_name,
                device="cuda",
                compute_type="float16"
            )
            self._log_timestamp("Whisper model initialized successfully (GPU)", model_load_start)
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
            except Exception as cpu_error:
                logger.error(f"Failed to initialize CPU model: {str(cpu_error)}")
                self.model = None
    
    def validate_audio_file(self, file: UploadFile) -> bool:
        start_time = time.time()
        self._log_timestamp(f"Validating audio file: {file.filename}")
        
        file_extension = Path(file.filename).suffix.lower() if file.filename else ""
        if file_extension not in self.ALLOWED_AUDIO_EXTENSIONS:
            self._log_timestamp(f"Invalid extension: {file_extension}", start_time)
            return False
        
        if file.content_type and file.content_type.lower() not in self.ALLOWED_MIME_TYPES:
            self._log_timestamp(f"Invalid MIME type: {file.content_type}", start_time)
            return False
        
        self._log_timestamp("File validation passed", start_time)
        return True
    
    def validate_file_size(self, file: UploadFile) -> int:
        start_time = time.time()
        self._log_timestamp("Checking file size...")
        
        file_size = 0
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
        
        if file_size > self.MAX_FILE_SIZE:
            self._log_timestamp(f"File too large: {file_size} bytes", start_time)
            raise HTTPException(
                status_code=400, 
                detail=f"File size too large. Maximum size is {self.MAX_FILE_SIZE // (1024*1024)}MB."
            )
        
        self._log_timestamp(f"File size validated: {file_size // 1024}KB", start_time)
        return file_size
    
    def save_to_temp_file(self, file: UploadFile) -> str:
        start_time = time.time()
        self._log_timestamp("Saving file to temporary location...")
        
        try:
            file_extension = Path(file.filename).suffix.lower() if file.filename else ".wav"
            temp_file = tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=file_extension,
                prefix="speech_"
            )
            
            with temp_file:
                shutil.copyfileobj(file.file, temp_file)
            
            self._log_timestamp(f"Audio file saved to temporary location: {temp_file.name}", start_time)
            return temp_file.name
            
        except Exception as e:
            logger.error(f"Error saving file to temp location: {str(e)}")
            raise HTTPException(status_code=500, detail="Error processing uploaded file")
    
    def cleanup_temp_file(self, file_path: str):
        start_time = time.time()
        self._log_timestamp(f"Cleaning up temporary file: {file_path}")
        
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                self._log_timestamp("Temporary file cleaned up", start_time)
        except Exception as e:
            logger.warning(f"Could not clean up temporary file {file_path}: {str(e)}")
    
    def format_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02}:{minutes:02}:{secs:05.2f}"

    
    def transcribe_with_whisper(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        overall_start = time.time()
        self._log_timestamp(f"Starting transcription with language: {language}")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            transcribe_start = time.time()
            self._log_timestamp("Calling Whisper transcribe...")
            
            segments, info = self.model.transcribe(
                audio_file_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=200),
                language=language
            )
            
            self._log_timestamp("Whisper transcribe completed", transcribe_start)
            
            segment_start = time.time()
            self._log_timestamp("Processing segments...")
            
            transcribed_text = ""
            segment_count = 0
            for segment in segments:
                start_formatted = self.format_time(segment.start)
                end_formatted = self.format_time(segment.end)
                transcribed_text += f"[{start_formatted} -> {end_formatted}] {segment.text} \n"
                segment_count += 1
            
            transcribed_text = transcribed_text.strip()
            self._log_timestamp(f"Processed {segment_count} segments", segment_start)
            
            confidence_score = info.language_probability if hasattr(info, 'language_probability') else 0.95
            
            transcription_info = {
                "detected_language": info.language,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None,
                "processing_time": time.time() - overall_start,
                "segments_count": segment_count
            }
            
            self._log_timestamp(
                f"Transcription completed - Language: {transcription_info['detected_language']}, "
                f"Probability: {transcription_info['language_probability']}, "
                f"Segments: {segment_count}",
                overall_start
            )
            
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float]:
        process_start = time.time()
        self._log_timestamp(f"===== Processing audio file: {file.filename} =====")
        
        temp_file_path = None
        
        try:
            validation_start = time.time()
            if not self.validate_audio_file(file):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid file format. Only {', '.join(self.ALLOWED_AUDIO_EXTENSIONS)} files are supported."
                )
            
            file_size = self.validate_file_size(file)
            self._log_timestamp(f"Validation completed - File size: {file_size // 1024}KB", validation_start)
            
            temp_file_path = self.save_to_temp_file(file)
            
            transcribed_text, confidence_score, transcription_info = self.transcribe_with_whisper(
                temp_file_path, 
                language
            )
            
            self._log_timestamp(
                f"===== Transcription completed successfully - "
                f"Text length: {len(transcribed_text)} characters, "
                f"Confidence score: {confidence_score} =====",
                process_start
            )
            
            return transcribed_text, confidence_score, transcription_info
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"STT processing error: {str(e)}")
            raise HTTPException(status_code=500, detail="Internal server error during STT processing")
        
        finally:
            if temp_file_path:
                self.cleanup_temp_file(temp_file_path)