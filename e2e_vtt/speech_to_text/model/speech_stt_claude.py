import os
import tempfile
import shutil
import logging
import time
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, UploadFile
from typing import Optional, Tuple, List
from concurrent.futures import ThreadPoolExecutor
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
        self.chunk_size = 100
        self.max_workers = 8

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
    
    def _format_segment_inline(self, segment) -> str:
        """Ultra-fast inline segment formatting"""
        h_s = int(segment.start // 3600)
        m_s = int((segment.start % 3600) // 60)
        s_s = segment.start % 60
        h_e = int(segment.end // 3600)
        m_e = int((segment.end % 3600) // 60)
        s_e = segment.end % 60
        return f"[{h_s:02}:{m_s:02}:{s_s:05.2f} -> {h_e:02}:{m_e:02}:{s_e:05.2f}] {segment.text}"

    def _process_chunk_batch(self, chunk_buffer: List) -> List[str]:
        """Process chunk - DIRECT tanpa ThreadPool overhead"""
        return [self._format_segment_inline(seg) for seg in chunk_buffer]

    def transcribe_streaming_hyper_optimized(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        🚀 OPTIMIZED - Accept that segment generation is the bottleneck
        """
        overall_start = time.time()
        self._log_timestamp(f"Starting OPTIMIZED transcription")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            # Phase 1: Audio encoding + Full transcription (this is the slow part)
            transcribe_start = time.time()
            self._log_timestamp("⏳ Whisper: Transcribing audio (model inference)...")
            
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=200),
                language=language
            )
            
            # Convert generator to list (this consumes the slow generator once)
            self._log_timestamp("📥 Loading all segments from model...")
            segments_list = list(segments_generator)
            segment_count = len(segments_list)
            
            transcribe_time = time.time() - transcribe_start
            self._log_timestamp(
                f"✅ Whisper transcription complete: {segment_count} segments generated",
                transcribe_start
            )
            
            # Phase 2: FAST formatting with parallel processing
            format_start = time.time()
            self._log_timestamp(f"⚡ Formatting {segment_count} segments in parallel...")
            
            # Parallel formatting for large segment counts
            if segment_count > 200:
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    segment_texts = list(executor.map(self._format_segment_inline, segments_list))
            else:
                # Direct for smaller counts
                segment_texts = [self._format_segment_inline(seg) for seg in segments_list]
            
            transcribed_text = "\n".join(segment_texts)
            format_time = time.time() - format_start
            
            self._log_timestamp(
                f"✅ Formatting complete in {format_time:.2f}s ({segment_count/format_time:.1f} segments/sec)",
                format_start
            )
            
            confidence_score = info.language_probability if hasattr(info, 'language_probability') else 0.95
            
            transcription_info = {
                "detected_language": info.language,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None,
                "processing_time": time.time() - overall_start,
                "segments_count": segment_count,
                "whisper_inference_time": transcribe_time,
                "formatting_time": format_time,
                "formatting_rate": segment_count / format_time if format_time > 0 else 0,
                "method": "optimized_batch"
            }
            
            total_time = time.time() - overall_start
            self._log_timestamp(
                f"🎉 COMPLETED - Total: {total_time:.2f}s, "
                f"Inference: {transcribe_time:.2f}s ({transcribe_time/total_time*100:.1f}%), "
                f"Formatting: {format_time:.2f}s ({format_time/total_time*100:.1f}%)",
                overall_start
            )
            
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Optimized transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    def transcribe_simple_fast(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        ⚡ SIMPLE FAST - Single-threaded untuk file kecil (<10MB)
        """
        overall_start = time.time()
        self._log_timestamp(f"Starting SIMPLE FAST transcription")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            transcribe_start = time.time()
            
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=200),
                language=language
            )
            
            self._log_timestamp("Whisper transcribe completed", transcribe_start)
            
            # Simple sequential processing
            processing_start = time.time()
            segment_texts = []
            segment_count = 0
            last_log_time = time.time()
            
            for segment in segments_generator:
                segment_texts.append(self._format_segment_inline(segment))
                segment_count += 1
                
                # Time-based logging
                current_time = time.time()
                if current_time - last_log_time >= 2.0:
                    elapsed = current_time - processing_start
                    rate = segment_count / elapsed if elapsed > 0 else 0
                    self._log_timestamp(f"⚡ SIMPLE: {segment_count} segments ({rate:.1f}/sec)")
                    last_log_time = current_time
            
            transcribed_text = "\n".join(segment_texts)
            processing_time = time.time() - processing_start
            
            confidence_score = info.language_probability if hasattr(info, 'language_probability') else 0.95
            
            transcription_info = {
                "detected_language": info.language,
                "language_probability": info.language_probability if hasattr(info, 'language_probability') else None,
                "processing_time": time.time() - overall_start,
                "segments_count": segment_count,
                "audio_encoding_time": time.time() - transcribe_start,
                "segment_processing_time": processing_time,
                "processing_rate": segment_count / processing_time if processing_time > 0 else 0,
                "method": "simple_fast"
            }
            
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Simple fast transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    def transcribe_with_whisper(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        Main transcription method dengan strategi adaptif
        """
        file_size = os.path.getsize(audio_file_path)
        file_size_mb = file_size / (1024 * 1024)
        
        self._log_timestamp(f"📊 File: {file_size_mb:.1f}MB - Selecting optimal method...")
        
        # Strategi adaptif berdasarkan ukuran file
        if file_size_mb > 10:
            self._log_timestamp("🚀 Using OPTIMIZED batch processing (file >10MB)")
            return self.transcribe_streaming_hyper_optimized(audio_file_path, language)
        else:
            self._log_timestamp("⚡ Using SIMPLE FAST (file <=10MB)")
            return self.transcribe_simple_fast(audio_file_path, language)
    
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float, dict]:
        process_start = time.time()
        self._log_timestamp(f"===== Processing audio file: {file.filename} =====")
        
        temp_file_path = None
        
        try:
            # Validasi file
            if not self.validate_audio_file(file):
                raise HTTPException(
                    status_code=400, 
                    detail=f"Invalid file format. Only {', '.join(self.ALLOWED_AUDIO_EXTENSIONS)} files are supported."
                )
            
            file_size = self.validate_file_size(file)
            temp_file_path = self.save_to_temp_file(file)
            
            # Transcribe dengan method terpilih
            transcribed_text, confidence_score, transcription_info = self.transcribe_with_whisper(
                temp_file_path, 
                language
            )
            
            total_time = time.time() - process_start
            
            self._log_timestamp(
                f"===== ✅ COMPLETED - "
                f"Text: {len(transcribed_text)} chars, "
                f"Segments: {transcription_info['segments_count']}, "
                f"Total: {total_time:.2f}s, "
                f"Inference: {transcription_info.get('whisper_inference_time', 0):.2f}s, "
                f"Formatting: {transcription_info.get('formatting_time', 0):.2f}s, "
                f"Rate: {transcription_info.get('formatting_rate', 0):.1f} segments/sec, "
                f"Method: {transcription_info.get('method', 'unknown')} =====",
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