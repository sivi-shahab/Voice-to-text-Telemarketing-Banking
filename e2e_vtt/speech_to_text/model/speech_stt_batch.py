import os
import tempfile
import shutil
import logging
import time
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, UploadFile
from typing import Optional, Tuple
from faster_whisper import WhisperModel, BatchedInferencePipeline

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
        self.pipeline = None
        self.batch_size = 8  # Batch size for transcription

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
        self._log_timestamp(f"Starting model initialization: {self.model_name}")
        
        try:
            model_load_start = time.time()
            self.model = WhisperModel(
                self.model_name,
                device="cuda",
                compute_type="float16"
            )
            self._log_timestamp("Whisper model loaded on GPU", model_load_start)
            
            pipeline_start = time.time()
            # BatchedInferencePipeline hanya butuh model parameter
            self.pipeline = BatchedInferencePipeline(model=self.model)
            self._log_timestamp("Batching pipeline initialized", pipeline_start)
            self._log_timestamp("Model initialization completed successfully (GPU)", start_time)
            
        except Exception as e:
            logger.error(f"Failed to initialize Whisper model on GPU: {str(e)}")
            try:
                self._log_timestamp("Attempting CPU fallback...")
                cpu_start = time.time()
                
                self.model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8"
                )
                self._log_timestamp("CPU model loaded", cpu_start)
                
                pipeline_start = time.time()
                self.pipeline = BatchedInferencePipeline(model=self.model)
                self._log_timestamp("CPU pipeline initialized", pipeline_start)
                self._log_timestamp("Model initialization completed (CPU)", start_time)
                
            except Exception as cpu_error:
                logger.error(f"Failed to initialize CPU model: {str(cpu_error)}")
                self.model = None
                self.pipeline = None
    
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
            
            self._log_timestamp(f"File saved to: {temp_file.name}", start_time)
            return temp_file.name
            
        except Exception as e:
            logger.error(f"Error saving file to temp location: {str(e)}")
            raise HTTPException(status_code=500, detail="Error processing uploaded file")
    
    def cleanup_temp_file(self, file_path: str):
        start_time = time.time()
        self._log_timestamp(f"Cleaning up temp file: {file_path}")
        
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                self._log_timestamp("Temp file deleted", start_time)
        except Exception as e:
            logger.warning(f"Could not clean up temporary file {file_path}: {str(e)}")
    
    def format_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02}:{minutes:02}:{secs:05.2f}"

    def transcribe_with_whisper(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        overall_start = time.time()
        self._log_timestamp(f"Starting transcription process (language: {language})")
        
        if not self.pipeline:
            raise HTTPException(status_code=500, detail="Whisper pipeline not initialized")
        
        try:
            # Transcription start
            transcribe_start = time.time()
            self._log_timestamp("Calling Whisper transcribe...")
            
            segments, info = self.pipeline.transcribe(
                audio_file_path,
                batch_size=self.batch_size,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=200),
                language=language
            )
            
            self._log_timestamp("Whisper transcribe completed", transcribe_start)
            
            # OPTIMIZED: Segment processing
            segment_start = time.time()
            self._log_timestamp("Processing segments...")
            
            # Convert generator to list once for better performance
            segments_list = list(segments)
            segment_count = len(segments_list)
            
            # Use list comprehension + join (much faster than string concatenation)
            formatted_segments = [
                f"[{self.format_time(seg.start)} -> {self.format_time(seg.end)}] {seg.text}"
                for seg in segments_list
            ]
            transcribed_text = "\n".join(formatted_segments)
            
            self._log_timestamp(f"Processed {segment_count} segments", segment_start)
            
            confidence_score = info.language_probability if hasattr(info, 'language_probability') else 0.95
            
            transcription_info = {
                "detected_language": info.language,
                "language_probability": getattr(info, 'language_probability', None),
                "processing_time": time.time() - overall_start,
                "segments_count": segment_count
            }
            
            # FIXED: Handle the None case properly for logging
            lang_prob = transcription_info['language_probability']
            confidence_display = f"{lang_prob:.3f}" if lang_prob is not None else "N/A"
            
            self._log_timestamp(
                f"Transcription completed - Language: {transcription_info['detected_language']}, "
                f"Confidence: {confidence_display}, "
                f"Segments: {segment_count}",
                overall_start
            )
            
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float, dict]:
        process_start = time.time()
        self._log_timestamp(f"===== Starting audio processing: {file.filename} =====")
        
        temp_file_path = None
        
        try:
            # Validation
            validation_start = time.time()
            if not self.validate_audio_file(file):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid file format. Only {', '.join(self.ALLOWED_AUDIO_EXTENSIONS)} files are supported."
                )
            
            file_size = self.validate_file_size(file)
            self._log_timestamp(f"Validation completed - Size: {file_size // 1024}KB", validation_start)
            
            # Save temp file
            temp_file_path = self.save_to_temp_file(file)
            
            # Transcribe
            transcribed_text, confidence_score, transcription_info = self.transcribe_with_whisper(
                temp_file_path, 
                language
            )
            
            self._log_timestamp(
                f"===== Processing completed - Text length: {len(transcribed_text)} chars, "
                f"Confidence: {confidence_score:.3f} =====",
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