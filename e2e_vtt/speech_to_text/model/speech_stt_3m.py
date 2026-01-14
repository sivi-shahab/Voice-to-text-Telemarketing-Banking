import os
import tempfile
import shutil
import logging
import time
import asyncio
from datetime import datetime
from pathlib import Path
from fastapi import HTTPException, UploadFile
from typing import Optional, Tuple, List, Dict
from concurrent.futures import ThreadPoolExecutor
from faster_whisper import WhisperModel
import threading

# Configure logging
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
        self.max_workers = 8
        self.max_concurrent = max_concurrent
        self._warmup_done = False
        self._model_lock = threading.Lock()
        self._processing_semaphore = threading.Semaphore(max_concurrent)

    def _log_timestamp(self, message: str, start_time: float = None):
        """Helper untuk log dengan timestamp dan durasi"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        if start_time:
            duration = time.time() - start_time
            logger.info(f"[{timestamp}] {message} (Duration: {duration:.3f}s)")
        else:
            logger.info(f"[{timestamp}] {message}")

    def load_model(self):
        """Load Whisper model dengan warm-up"""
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
            
            # Model warm-up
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
                
                # Warm-up untuk CPU juga
                self._warmup_model()
                
            except Exception as cpu_error:
                logger.error(f"Failed to initialize CPU model: {str(cpu_error)}")
                self.model = None

    def _warmup_model(self):
        """Pre-warm model dengan audio sample kecil"""
        if self.model and not self._warmup_done:
            try:
                warmup_start = time.time()
                # Create dummy silent audio
                with tempfile.NamedTemporaryFile(suffix='.wav', delete=True) as dummy_audio:
                    # Generate 2-second silent WAV
                    import wave
                    import struct
                    
                    with wave.open(dummy_audio.name, 'w') as wav_file:
                        wav_file.setnchannels(1)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(16000)
                        # Generate silent frames (2 seconds)
                        silent_frames = b''.join([struct.pack('<h', 0) for _ in range(32000)])
                        wav_file.writeframes(silent_frames)
                    
                    # Warm-up inference
                    segments, _ = self.model.transcribe(
                        dummy_audio.name,
                        beam_size=1,
                        vad_filter=False  # Disable VAD untuk warm-up
                    )
                    list(segments)  # Consume generator
                
                self._warmup_done = True
                self._log_timestamp("Model warm-up completed", warmup_start)
            except Exception as e:
                logger.warning(f"Model warm-up failed: {e}")

    def _get_adaptive_vad_parameters(self, file_size_mb: float = None, duration: float = None):
        """Adapt VAD parameters berdasarkan ukuran file dan durasi - LESS AGGRESSIVE"""
        # Default parameters yang kurang agresif - OPTIMAL
        base_params = {
            'min_silence_duration_ms': 500,  # Increased from 200 - LESS AGGRESSIVE
            'speech_pad_ms': 200,
            'threshold': 0.3  # Lower threshold = less aggressive
        }
        
        if file_size_mb and file_size_mb > 50:
            # Untuk file besar, sedikit lebih agresif tapi tetap reasonable
            base_params['min_silence_duration_ms'] = 800
            base_params['threshold'] = 0.4
        elif duration and duration > 1800:  # >30 menit
            base_params['min_silence_duration_ms'] = 1000
            base_params['threshold'] = 0.35
        
        self._log_timestamp(f"VAD Parameters: {base_params}")
        return base_params

    def _calculate_optimal_batch_size(self, file_size_mb: float) -> int:
        """Calculate optimal batch size based on file size"""
        if file_size_mb > 100:
            return 200
        elif file_size_mb > 50:
            return 100
        elif file_size_mb > 20:
            return 50
        else:
            return 25

    def _select_optimal_strategy(self, file_size_mb: float, duration: float = None) -> str:
        """Select strategy based on both size AND duration"""
        if file_size_mb > 50 or (duration and duration > 600):  # >50MB atau >10 menit
            return "optimized_batch"
        elif file_size_mb > 10 or (duration and duration > 300):  # >10MB atau >5 menit  
            return "balanced"
        else:
            return "simple_fast"

    def analyze_audio_duration(self, audio_file_path: str) -> Optional[float]:
        """Quick audio duration check tanpa load full file"""
        try:
            import wave
            with wave.open(audio_file_path, 'rb') as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                duration = frames / float(rate)
                self._log_timestamp(f"Audio duration detected: {duration:.2f}s")
                return duration
        except Exception as e:
            logger.warning(f"Could not analyze audio duration: {e}")
            return None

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

    def transcribe_simple_fast(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        ⚡ SIMPLE FAST - Single-threaded untuk file kecil (<10MB)
        """
        overall_start = time.time()
        self._log_timestamp(f"Starting SIMPLE FAST transcription")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            file_size_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
            duration = self.analyze_audio_duration(audio_file_path)
            
            transcribe_start = time.time()
            
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                beam_size=3,  # Reduced untuk speed - OPTIMAL
                best_of=2,    # Reduced dari default - OPTIMAL
                vad_filter=True,
                vad_parameters=self._get_adaptive_vad_parameters(file_size_mb, duration),  # OPTIMAL
                language=language,
                temperature=0.0,  # OPTIMAL
                compression_ratio_threshold=2.0,
                log_prob_threshold=-0.8
            )
            
            self._log_timestamp("Whisper transcribe completed", transcribe_start)
            
            # Simple sequential processing
            processing_start = time.time()
            segment_texts = []
            segment_count = 0
            
            for segment in segments_generator:
                segment_texts.append(self._format_segment_inline(segment))
                segment_count += 1
            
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

    def transcribe_balanced(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        ⚖️ BALANCED - Optimal trade-off untuk file medium (10-50MB)
        """
        overall_start = time.time()
        self._log_timestamp(f"Starting BALANCED transcription")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            file_size_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
            duration = self.analyze_audio_duration(audio_file_path)
            
            transcribe_start = time.time()
            
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                beam_size=3,  # Faster inference - OPTIMAL
                best_of=2,    # Reduced dari default - OPTIMAL
                vad_filter=True,
                vad_parameters=self._get_adaptive_vad_parameters(file_size_mb, duration),  # OPTIMAL
                language=language,
                temperature=0.0,  # Deterministic output - OPTIMAL
                compression_ratio_threshold=2.0,
                log_prob_threshold=-0.8
            )
            
            self._log_timestamp("Whisper transcribe completed", transcribe_start)
            
            # Streaming processing dengan batch yang optimal
            processing_start = time.time()
            segment_texts = []
            batch_size = self._calculate_optimal_batch_size(file_size_mb)
            batch = []
            segment_count = 0
            
            for segment in segments_generator:
                batch.append(segment)
                segment_count += 1
                
                if len(batch) >= batch_size:
                    # Process batch in parallel
                    with ThreadPoolExecutor(max_workers=4) as executor:
                        formatted = list(executor.map(self._format_segment_inline, batch))
                    segment_texts.extend(formatted)
                    batch = []
            
            # Process remaining segments
            if batch:
                segment_texts.extend([self._format_segment_inline(seg) for seg in batch])
            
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
                "method": "balanced"
            }
            
            self._log_timestamp(f"Balanced transcription completed: {segment_count} segments", overall_start)
            return transcribed_text, confidence_score, transcription_info
            
        except Exception as e:
            logger.error(f"Balanced transcription error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    def transcribe_streaming_hyper_optimized(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        🚀 OPTIMIZED - Untuk file besar (>50MB)
        """
        overall_start = time.time()
        self._log_timestamp(f"Starting OPTIMIZED transcription")
        
        if not self.model:
            raise HTTPException(status_code=500, detail="Whisper model not initialized")
        
        try:
            file_size_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
            duration = self.analyze_audio_duration(audio_file_path)
            
            # Phase 1: Audio encoding + Full transcription
            transcribe_start = time.time()
            self._log_timestamp("⏳ Whisper: Transcribing audio (model inference)...")
            
            segments_generator, info = self.model.transcribe(
                audio_file_path,
                beam_size=3,  # Reduced untuk speed - OPTIMAL
                best_of=2,    # OPTIMAL
                vad_filter=True,
                vad_parameters=self._get_adaptive_vad_parameters(file_size_mb, duration),  # OPTIMAL
                language=language,
                temperature=0.0,  # OPTIMAL
                compression_ratio_threshold=2.0,
                no_speech_threshold=0.6,
                condition_on_previous_text=False,  # Speed boost - OPTIMAL
                patience=1.0  # Faster decoding - OPTIMAL
            )
            
            # Convert generator to list (consume once)
            self._log_timestamp("📥 Loading all segments from model...")
            segments_list = list(segments_generator)
            segment_count = len(segments_list)
            
            transcribe_time = time.time() - transcribe_start
            self._log_timestamp(
                f"✅ Whisper transcription complete: {segment_count} segments generated",
                transcribe_start
            )
            
            # Phase 2: FAST formatting dengan parallel processing
            format_start = time.time()
            self._log_timestamp(f"⚡ Formatting {segment_count} segments in parallel...")
            
            # Parallel formatting untuk large segment counts
            if segment_count > 200:
                with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                    segment_texts = list(executor.map(self._format_segment_inline, segments_list))
            else:
                # Direct untuk smaller counts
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

    def transcribe_with_whisper(self, audio_file_path: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        Main transcription method dengan strategi adaptif
        """
        file_size_mb = os.path.getsize(audio_file_path) / (1024 * 1024)
        duration = self.analyze_audio_duration(audio_file_path)
        
        self._log_timestamp(f"📊 File: {file_size_mb:.1f}MB, Duration: {duration:.1f}s - Selecting optimal method...")
        
        strategy = self._select_optimal_strategy(file_size_mb, duration)
        
        if strategy == "optimized_batch":
            self._log_timestamp("🚀 Using OPTIMIZED batch processing (file >50MB atau >10 menit)")
            return self.transcribe_streaming_hyper_optimized(audio_file_path, language)
        elif strategy == "balanced":
            self._log_timestamp("⚖️ Using BALANCED processing (file 10-50MB atau 5-10 menit)")
            return self.transcribe_balanced(audio_file_path, language)
        else:
            self._log_timestamp("⚡ Using SIMPLE FAST (file <10MB dan <5 menit)")
            return self.transcribe_simple_fast(audio_file_path, language)
    
    def process_audio_file(self, file: UploadFile, language: str = "id") -> Tuple[str, float, dict]:
        """
        Process audio file dari UploadFile - OPTIMIZED VERSION
        """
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
                f"Inference: {transcription_info.get('whisper_inference_time', transcription_info.get('audio_encoding_time', 0)):.2f}s, "
                f"Processing: {transcription_info.get('segment_processing_time', transcription_info.get('formatting_time', 0)):.2f}s, "
                f"Rate: {transcription_info.get('processing_rate', transcription_info.get('formatting_rate', 0)):.1f} segments/sec, "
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

    def process_audio_file_direct(self, file_path: str, original_filename: str, language: str = "id") -> Tuple[str, float, dict]:
        """
        ⚡ DIRECT PROCESSING - Untuk kasus file sudah ada di disk 
        MENGHINDARI DOUBLE TEMPORARY FILE CREATION
        """
        process_start = time.time()
        self._log_timestamp(f"===== DIRECT Processing audio file: {original_filename} =====")
        
        try:
            # Validasi file size langsung
            file_size = os.path.getsize(file_path)
            file_size_mb = file_size / (1024 * 1024)
            
            if file_size > self.MAX_FILE_SIZE:
                raise HTTPException(
                    status_code=400, 
                    detail=f"File size too large. Maximum size is {self.MAX_FILE_SIZE // (1024*1024)}MB."
                )
            
            self._log_timestamp(f"✅ File validated: {file_size_mb:.1f}MB")
            
            # Transcribe langsung dari file path - TIDAK BUAT TEMP FILE LAGI
            transcribed_text, confidence_score, transcription_info = self.transcribe_with_whisper(
                file_path, 
                language
            )
            
            total_time = time.time() - process_start
            
            self._log_timestamp(
                f"===== ✅ DIRECT COMPLETED - "
                f"Text: {len(transcribed_text)} chars, "
                f"Segments: {transcription_info['segments_count']}, "
                f"Total: {total_time:.2f}s, "
                f"Method: {transcription_info.get('method', 'unknown')} =====",
                process_start
            )
            
            return transcribed_text, confidence_score, transcription_info
            
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"DIRECT STT processing error: {str(e)}")
            raise HTTPException(status_code=500, detail="Internal server error during STT processing")

    def process_multiple_files_parallel(self, file_paths: List[Tuple[str, str]], language: str = "id") -> List[Tuple[str, float, dict]]:
        """
        🚀 PARALLEL PROCESSING - Process multiple files concurrently
        IMPLEMENTASI PARALLEL PROCESSING UNTUK 3x SPEEDUP
        """
        overall_start = time.time()
        self._log_timestamp(f"🚀 Starting PARALLEL processing for {len(file_paths)} files")
        
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(self.process_audio_file_direct, path, filename, language): (path, filename)
                for path, filename in file_paths
            }
            
            # Collect results as they complete
            for future in future_to_file:
                path, filename = future_to_file[future]
                try:
                    result = future.result()
                    results.append(result)
                    self._log_timestamp(f"✅ Completed: {filename}")
                except Exception as e:
                    logger.error(f"Failed to process {filename}: {e}")
                    results.append(("", 0.0, {"error": str(e)}))
        
        total_time = time.time() - overall_start
        self._log_timestamp(f"🎉 PARALLEL COMPLETED - {len(file_paths)} files in {total_time:.2f}s", overall_start)
        
        return results