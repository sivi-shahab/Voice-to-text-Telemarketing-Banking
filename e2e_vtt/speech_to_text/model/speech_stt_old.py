import os
import tempfile
import shutil
import logging
import time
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

    def load_model(self):
        """Load Whisper model once per worker process."""
        try:
            logger.info(f"Initializing Whisper model: {self.model_name}")
            self.model = WhisperModel(
                self.model_name,
                device="cuda",
                compute_type="float16"
            )
            logger.info("Whisper model initialized successfully (GPU).")
        except Exception as e:
            logger.error(f"Failed to initialize Whisper model on GPU: {str(e)}")
            try:
                logger.info("Falling back to CPU model...")
                self.model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8"
                )
                logger.info("CPU Whisper model initialized successfully.")
            except Exception as cpu_error:
                logger.error(f"Failed to initialize CPU model: {str(cpu_error)}")
                self.model = None
    
    def validate_audio_file(self, file: UploadFile) -> bool:
        file_extension = Path(file.filename).suffix.lower() if file.filename else ""
        if file_extension not in self.ALLOWED_AUDIO_EXTENSIONS:
            return False
        
        if file.content_type and file.content_type.lower() not in self.ALLOWED_MIME_TYPES:
            return False
        
        return True
    
    def validate_file_size(self, file: UploadFile) -> int:
        file_size = 0
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
        
        if file_size > self.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400, 
                detail=f"File size too large. Maximum size is {self.MAX_FILE_SIZE // (1024*1024)}MB."
            )
        
        return file_size
    
    def save_to_temp_file(self, file: UploadFile) -> str:
        try:
            file_extension = Path(file.filename).suffix.lower() if file.filename else ".wav"
            temp_file = tempfile.NamedTemporaryFile(
                delete=False, 
                suffix=file_extension,
                prefix="speech_"
            )
            
            with temp_file:
                shutil.copyfileobj(file.file, temp_file)
            
            logger.info(f"Audio file saved to temporary location: {temp_file.name}")
            return temp_file.name
            
        except Exception as e:
            logger.error(f"Error saving file to temp location: {str(e)}")
            raise HTTPException(status_code=500, detail="Error processing uploaded file")
    
    def cleanup_temp_file(self, file_path: str):
        try:
            if os.path.exists(file_path):
                os.unlink(file_path)
                logger.info(f"Temporary file cleaned up: {file_path}")
        except Exception as e:
            logger.warning(f"Could not clean up temporary file {file_path}: {str(e)}")
    
    def format_time(self, seconds: float) -> str:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02}:{minutes:02}:{secs:05.2f}"

    
    def transcribe_with_whisper(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            start_time = time.time()
            logger.info(f"Starting transcription with language: {language}")
            
            segments, info = self.model.transcribe(
                audio_file_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=200),
                language=language
            )
            
            transcribed_text = ""
            for segment in segments:
                start_formatted = self.format_time(segment.start)
                end_formatted = self.format_time(segment.end)
                transcribed_text += f"[{start_formatted} -> {end_formatted}] {segment.text} \n"
            
            transcribed_text = transcribed_text.strip()
            
            confidence_score = info.language_probability if hasattr(info, 'language_probability') else 0.95
            
            transcription_info = {
                "detected_language": info.language,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None,
                "processing_time": time.time() - start_time,
                "segments_count": len(list(segments)) if segments else 0
            }
            
            logger.info(f"Transcription completed in {transcription_info['processing_time']:.2f} seconds")
            logger.info(f"Detected language: {transcription_info['detected_language']} with probability: {transcription_info['language_probability']}")
            
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")
    
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float]:
        temp_file_path = None
        
        try:
            logger.info(f"Processing audio file: {file.filename}")
            
            if not self.validate_audio_file(file):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid file format. Only {', '.join(self.ALLOWED_AUDIO_EXTENSIONS)} files are supported."
                )
            
            file_size = self.validate_file_size(file)
            logger.info(f"File size: {file_size // 1024}KB")
            
            temp_file_path = self.save_to_temp_file(file)
            
            transcribed_text, confidence_score, transcription_info = self.transcribe_with_whisper(
                temp_file_path, 
                language
            )
            
            logger.info(f"Transcription completed successfully. Text length: {len(transcribed_text)} characters")
            logger.info(f"Confidence score: {confidence_score}")
            logger.info(f"Transcription info: {transcription_info}")
            
            return transcribed_text, confidence_score, transcription_info
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"STT processing error: {str(e)}")
            raise HTTPException(status_code=500, detail="Internal server error during STT processing")
        
        finally:
            if temp_file_path:
                self.cleanup_temp_file(temp_file_path)
