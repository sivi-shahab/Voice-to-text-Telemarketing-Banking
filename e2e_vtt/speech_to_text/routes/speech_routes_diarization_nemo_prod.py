import os
import io
import tempfile
import requests
import time
from datetime import datetime
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks, Request, Form
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import uuid
import logging
from utils.vars import URL_SAVE_DB
from utils.pdf_builder import create_transcription_pdf
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Job tracking storage (in production, use Redis or database)
job_storage = {}

def _log_timestamp(message: str, start_time: float = None, job_id: str = None):
    """Helper untuk log dengan timestamp dan durasi"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    prefix = f"[Job: {job_id}]" if job_id else ""
    
    if start_time:
        duration = time.time() - start_time
        logger.info(f"[{timestamp}] {prefix} {message} (Duration: {duration:.3f}s)")
    else:
        logger.info(f"[{timestamp}] {prefix} {message}")

# def safe_validate_file(stt, audio_file: UploadFile) -> tuple[bool, int]:
#     """
#     Safely validate file format and size without breaking file pointer
#     Returns: (is_valid, file_size)
#     """
#     try:
#         # Check extension
#         file_extension = Path(audio_file.filename).suffix.lower() if audio_file.filename else ""
#         if file_extension not in stt.ALLOWED_AUDIO_EXTENSIONS:
#             _log_timestamp(f"Invalid extension: {file_extension}, expected: {stt.ALLOWED_AUDIO_EXTENSIONS}")
#             return False, 0
        
#         # Check MIME type - accept common WAV variations
#         if audio_file.content_type:
#             mime_lower = audio_file.content_type.lower()
            
#             # Allow common WAV MIME type variations
#             if file_extension == '.wav':
#                 accepted_wav_types = {'audio/wav', 'audio/wave', 'audio/x-wav', 'audio/x-pcm-wav'}
#                 if mime_lower in accepted_wav_types:
#                     # Log but accept it
#                     if mime_lower not in stt.ALLOWED_MIME_TYPES:
#                         _log_timestamp(f"Accepting alternative WAV MIME type: {mime_lower}")
#                 elif mime_lower not in stt.ALLOWED_MIME_TYPES:
#                     _log_timestamp(f"Invalid MIME: {mime_lower}, expected: {stt.ALLOWED_MIME_TYPES}")
#                     return False, 0
#             elif mime_lower not in stt.ALLOWED_MIME_TYPES:
#                 _log_timestamp(f"Invalid MIME: {mime_lower}, expected: {stt.ALLOWED_MIME_TYPES}")
#                 return False, 0
        
#         # Check file size
#         audio_file.file.seek(0, 2)  # Seek to end
#         file_size = audio_file.file.tell()
#         audio_file.file.seek(0)  # Reset to start
        
#         if file_size > stt.MAX_FILE_SIZE:
#             _log_timestamp(f"File too large: {file_size} bytes > {stt.MAX_FILE_SIZE} bytes")
#             return False, file_size
        
#         if file_size == 0:
#             _log_timestamp("File is empty")
#             return False, 0
        
#         return True, file_size
        
#     except Exception as e:
#         logger.error(f"Validation error: {str(e)}", exc_info=True)
#         return False, 0

def safe_validate_file(stt, audio_file: UploadFile) -> tuple[bool, int]:
    """
    Safely validate file format and size without breaking file pointer
    Returns: (is_valid, file_size)
    """
    try:
        # Debug: Print file info
        _log_timestamp(f"DEBUG - Filename: {audio_file.filename}")
        _log_timestamp(f"DEBUG - Content-type: {audio_file.content_type}")
        
        # Check extension
        file_extension = Path(audio_file.filename).suffix.lower() if audio_file.filename else ""
        _log_timestamp(f"DEBUG - File extension: {file_extension}")
        
        if file_extension not in stt.ALLOWED_AUDIO_EXTENSIONS:
            _log_timestamp(f"Invalid extension: {file_extension}, expected: {stt.ALLOWED_AUDIO_EXTENSIONS}")
            return False, 0
        
        # Check MIME type
        if audio_file.content_type:
            mime_lower = audio_file.content_type.lower()
            _log_timestamp(f"DEBUG - MIME type: {mime_lower}")
            
            # Allow common WAV MIME type variations
            if file_extension == '.wav':
                accepted_wav_types = {'audio/wav', 'audio/wave', 'audio/x-wav', 'audio/x-pcm-wav'}
                if mime_lower in accepted_wav_types:
                    # Log but accept it
                    if mime_lower not in stt.ALLOWED_MIME_TYPES:
                        _log_timestamp(f"Accepting alternative WAV MIME type: {mime_lower}")
                elif mime_lower not in stt.ALLOWED_MIME_TYPES:
                    _log_timestamp(f"Invalid MIME: {mime_lower}, expected: {stt.ALLOWED_MIME_TYPES}")
                    return False, 0
            elif mime_lower not in stt.ALLOWED_MIME_TYPES:
                _log_timestamp(f"Invalid MIME: {mime_lower}, expected: {stt.ALLOWED_MIME_TYPES}")
                return False, 0
        
        # Check file size
        # First, check current position
        current_pos = audio_file.file.tell()
        _log_timestamp(f"DEBUG - Current file pointer position: {current_pos}")
        
        # Save file content to check
        audio_file.file.seek(0)  # Go to start
        file_content = audio_file.file.read()
        file_size = len(file_content)
        
        # Reset file pointer
        audio_file.file.seek(0)
        
        _log_timestamp(f"DEBUG - Actual file size from content: {file_size} bytes")
        
        if file_size == 0:
            _log_timestamp("File is empty (0 bytes)")
            return False, 0
        
        if file_size > stt.MAX_FILE_SIZE:
            _log_timestamp(f"File too large: {file_size} bytes > {stt.MAX_FILE_SIZE} bytes")
            return False, file_size
        
        _log_timestamp(f"Validation passed - Size: {file_size} bytes")
        return True, file_size
        
    except Exception as e:
        logger.error(f"Validation error: {str(e)}", exc_info=True)
        return False, 0

class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    webhook_url: Optional[str] = None
    original_path: Optional[str] = None
    marker_path: Optional[str] = None
    speaker_count: Optional[int] = None
    processing_time: Optional[float] = None
    audio_duration: Optional[float] = None

class TranscriptionResponse(BaseModel):
    success: bool
    text: str
    metadata: Optional[dict] = None

class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str

@router.post("/speech/stt", response_model=TranscriptionResponse)
async def speech_to_text(
    request: Request,
    audio_file: UploadFile = File(...),
    webhook_url: Optional[str] = Form(None),
    original_path: Optional[str] = Form(None),
    enable_diarization: Optional[bool] = Form(False),
    language: Optional[str] = Form("id"),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT request received for file: {audio_file.filename} =====")
    _log_timestamp(f"Diarization enabled: {enable_diarization}, Language: {language}")
    
    try:
        stt = request.app.state.stt
        
        # Validate file
        is_valid, file_size = safe_validate_file(stt, audio_file)
        if not is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file. Format: {Path(audio_file.filename).suffix}, "
                        f"Size: {file_size}, Supported: {', '.join(stt.ALLOWED_AUDIO_EXTENSIONS)}"
            )
        
        _log_timestamp(f"Validation passed - Size: {file_size} bytes")
        
        process_start = time.time()
        _log_timestamp("Starting STT processing...")
        
        transcribed_text, confidence, metadata = stt.process_audio_file(
            file=audio_file,
            language=language,
            enable_diarization=enable_diarization  # Teruskan parameter diarization
        )
        
        _log_timestamp(
            f"STT processing completed - Text length: {len(transcribed_text)} chars, "
            f"Confidence: {confidence:.3f}, Speakers: {metadata.get('speaker_count', 1)}",
            process_start
        )
        _log_timestamp(f"===== Request completed successfully =====", start_time)
        
        return TranscriptionResponse(
            success=True,
            text=transcribed_text,
            metadata=metadata
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"STT processing error: {str(e)}")

@router.post("/speech/stt/download")
async def speech_to_text_download(
    request: Request,
    audio_file: UploadFile = File(...),
    enable_diarization: Optional[bool] = Form(False),
    language: Optional[str] = Form("id"),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT download request received for file: {audio_file.filename} =====")
    _log_timestamp(f"Diarization: {enable_diarization}, Language: {language}")
    
    temp_path = None
    
    try:
        stt = request.app.state.stt
        
        # Validate file
        is_valid, file_size = safe_validate_file(stt, audio_file)
        if not is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file. Format: {Path(audio_file.filename).suffix}, "
                       f"Size: {file_size}, Supported: {', '.join(stt.ALLOWED_AUDIO_EXTENSIONS)}"
            )
        
        _log_timestamp(f"Validation passed - Size: {file_size} bytes")
        
        # Transcription
        transcribe_start = time.time()
        _log_timestamp("Starting STT processing...")
        
        transcribed_text, confidence, metadata = stt.process_audio_file(
            file=audio_file,
            language=language,
            enable_diarization=enable_diarization  # Teruskan parameter diarization
        )
        
        _log_timestamp(
            f"STT completed - Length: {len(transcribed_text)}, "
            f"Confidence: {confidence:.3f}, Speakers: {metadata.get('speaker_count', 1)}",
            transcribe_start
        )

        # Create temp file
        file_create_start = time.time()
        _log_timestamp("Creating temporary text file...")
        
        fd, temp_path = tempfile.mkstemp(suffix=".txt", prefix="transcription_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp:
                # Header dengan metadata
                tmp.write(f"# Transcription for: {audio_file.filename}\n")
                tmp.write(f"# Language: {metadata.get('detected_language', language)}\n")
                tmp.write(f"# Confidence: {confidence:.3f}\n")
                tmp.write(f"# Speakers: {metadata.get('speaker_count', 1)}\n")
                tmp.write(f"# Audio Duration: {metadata.get('audio_duration_sec', 0):.2f}s\n")
                tmp.write(f"# Processing Time: {metadata.get('processing_time_sec', 0):.2f}s\n")
                tmp.write(f"# Diarization: {'Enabled' if enable_diarization else 'Disabled'}\n")
                tmp.write("\n" + "="*80 + "\n\n")
                tmp.write(transcribed_text)
        except Exception as e:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
            raise
            
        _log_timestamp(f"Text file created: {temp_path}", file_create_start)

        original_name = audio_file.filename or "audio"
        base_name, _ = os.path.splitext(original_name)
        download_name = f"{base_name}_transcription.txt"

        def cleanup():
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except:
                pass
        
        background_tasks.add_task(cleanup)
        
        _log_timestamp(f"===== Download file prepared: {download_name} =====", start_time)

        return FileResponse(
            temp_path,
            media_type="text/plain; charset=utf-8",
            filename=download_name,
            background=background_tasks,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT download error: {str(e)}", exc_info=True)
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass
        raise HTTPException(status_code=500, detail=f"STT file generation error: {str(e)}")

def send_webhook_notification(job_id: str, status: str, result: dict = None, error: str = None):
    """Send webhook notification about job completion"""
    start_time = time.time()
    _log_timestamp("Preparing webhook notification...", job_id=job_id)
    
    if job_id not in job_storage:
        logger.error(f"Job {job_id} not found in storage")
        return
    
    job = job_storage[job_id]
    if not job.webhook_url:
        _log_timestamp("No webhook URL configured, skipping notification", job_id=job_id)
        return
    
    try:
        payload = {
            "job_id": job_id,
            "status": status,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "result": result,
            "error": error,
            "original_path": job.original_path,
            "marker_path": job.marker_path,
            "speaker_count": job.speaker_count,
            "processing_time": job.processing_time,
            "audio_duration": job.audio_duration,
        }
        
        _log_timestamp(f"Sending webhook to: {job.webhook_url}", job_id=job_id)
        
        # Retry logic
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                webhook_start = time.time()
                response = requests.post(
                    job.webhook_url,
                    json=payload,
                    timeout=30,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    _log_timestamp(f"Webhook sent successfully", webhook_start, job_id)
                    return
                else:
                    logger.warning(f"Webhook failed - Status: {response.status_code}, Attempt {attempt + 1}/{max_retries}")
                    if attempt < max_retries - 1:
                        time.sleep(retry_delay)
                        
            except (requests.Timeout, requests.ConnectionError) as e:
                logger.warning(f"Webhook error (Attempt {attempt + 1}/{max_retries}): {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)
                    
    except Exception as e:
        logger.error(f"Webhook error for job {job_id}: {str(e)}", exc_info=True)

def process_and_upload_with_webhook(
    job_id: str,
    temp_audio_path: str,
    original_filename: str,
    stt,
    api_url: str,
    enable_diarization: bool = False,
    language: str = "id"
):
    """Background task: transcribe, create PDF, upload"""
    overall_start = time.time()
    _log_timestamp(f"===== Background processing started =====", job_id=job_id)
    _log_timestamp(f"File: {original_filename}, Diarization: {enable_diarization}, Language: {language}", job_id=job_id)
    
    temp_pdf_path = None
    
    try:
        # Update to processing
        job_storage[job_id].status = "processing"
        job_storage[job_id].created_at = datetime.now()
        
        # Validate audio file exists
        if not os.path.exists(temp_audio_path):
            raise FileNotFoundError(f"Audio file not found: {temp_audio_path}")

        # Load audio
        load_start = time.time()
        _log_timestamp("Loading audio file...", job_id=job_id)
        
        with open(temp_audio_path, "rb") as f:
            file_content = f.read()
            
        if len(file_content) == 0:
            raise ValueError("Audio file is empty")
            
        upload = UploadFile(
            filename=original_filename,
            file=io.BytesIO(file_content)
        )
        _log_timestamp(f"Audio loaded - Size: {len(file_content)} bytes", load_start, job_id)
        
        # Transcribe
        transcribe_start = time.time()
        _log_timestamp("Starting transcription...", job_id=job_id)
        
        transcribed_text, confidence, metadata = stt.process_audio_file(
            file=upload,
            language=language,
            enable_diarization=enable_diarization  # Teruskan parameter diarization
        )
        
        # Save metadata to job
        job_storage[job_id].speaker_count = metadata.get('speaker_count', 1)
        job_storage[job_id].processing_time = metadata.get('processing_time_sec')
        job_storage[job_id].audio_duration = metadata.get('audio_duration_sec')
        
        _log_timestamp(
            f"Transcription done - Length: {len(transcribed_text)}, "
            f"Speakers: {metadata.get('speaker_count', 1)}, "
            f"Diarization: {'Enabled' if metadata.get('diarization_enabled') else 'Disabled'}",
            transcribe_start,
            job_id
        )

        # Create PDF
        pdf_start = time.time()
        _log_timestamp("Creating PDF...", job_id=job_id)
        
        # Pass metadata jika pdf_builder support
        try:
            pdf_buffer = create_transcription_pdf(
                transcribed_text,
                original_filename,
                metadata=metadata
            )
        except TypeError:
            # Fallback jika pdf_builder belum support metadata
            pdf_buffer = create_transcription_pdf(
                transcribed_text,
                original_filename
            )
        
        _log_timestamp(f"PDF created - Size: {len(pdf_buffer.getvalue())} bytes", pdf_start, job_id)
        
        # Save PDF
        save_pdf_start = time.time()
        fd, temp_pdf_path = tempfile.mkstemp(suffix=".pdf", prefix="transcription_")
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(pdf_buffer.getvalue())
        except Exception as e:
            if temp_pdf_path and os.path.exists(temp_pdf_path):
                os.remove(temp_pdf_path)
            raise
            
        _log_timestamp(f"PDF saved to: {temp_pdf_path}", save_pdf_start, job_id)

        # Upload to API
        api_start = time.time()
        _log_timestamp(f"Uploading to API: {api_url}", job_id=job_id)
        
        json_req = {
            "file_path": temp_pdf_path,
            "metadata": {
                "speaker_count": metadata.get('speaker_count', 1),
                "confidence": confidence,
                "language": metadata.get('detected_language', language),
                "audio_duration": metadata.get('audio_duration_sec'),
                "diarization_enabled": enable_diarization,
                "processing_time": metadata.get('processing_time_sec')
            }
        }
        
        # Retry logic
        max_retries = 3
        retry_delay = 2
        response = None
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    api_url,
                    json=json_req,
                    headers={"accept": "application/json", "Content-Type": "application/json"},
                    timeout=60
                )
                
                if response.status_code == 200:
                    _log_timestamp(f"API upload success", api_start, job_id)
                    break
                elif attempt < max_retries - 1:
                    logger.warning(f"API failed, retrying... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    raise Exception(f"API returned {response.status_code}: {response.text}")
                    
            except requests.Timeout:
                if attempt < max_retries - 1:
                    logger.warning(f"API timeout, retrying... (Attempt {attempt + 1}/{max_retries})")
                    time.sleep(retry_delay)
                else:
                    raise Exception("API timeout after retries")
        
        if response and response.status_code == 200:
            # Success
            job_storage[job_id].status = "completed"
            job_storage[job_id].completed_at = datetime.now()
            
            send_webhook_notification(
                job_id=job_id,
                status="completed",
                result={
                    "message": f"PDF uploaded successfully for {original_filename}",
                    "confidence": confidence,
                    "speaker_count": metadata.get('speaker_count', 1),
                    "audio_duration": metadata.get('audio_duration_sec'),
                    "diarization_enabled": metadata.get('diarization_enabled', False),
                    "processing_time": metadata.get('processing_time_sec')
                }
            )
            
            _log_timestamp(f"===== Job completed =====", overall_start, job_id)
        else:
            # Failed
            error_msg = f"API returned {response.status_code if response else 'no response'}"
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = error_msg
            job_storage[job_id].completed_at = datetime.now()
            
            send_webhook_notification(job_id=job_id, status="failed", error=error_msg)
            _log_timestamp(f"===== Job failed =====", overall_start, job_id)

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Background processing error: {error_msg}", exc_info=True)
        
        if job_id in job_storage:
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = error_msg
            job_storage[job_id].completed_at = datetime.now()
            send_webhook_notification(job_id=job_id, status="failed", error=error_msg)
        
        _log_timestamp(f"===== Job failed =====", overall_start, job_id)
        
    finally:
        # Cleanup
        cleanup_start = time.time()
        _log_timestamp("Cleaning up...", job_id=job_id)
        
        for file_path, file_type in [(temp_audio_path, "audio"), (temp_pdf_path, "PDF")]:
            if file_path:
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        logger.info(f"Removed {file_type}: {file_path}")
                except Exception as e:
                    logger.error(f"Failed to remove {file_type}: {e}")
        
        _log_timestamp("Cleanup done", cleanup_start, job_id)

@router.post("/speech/stt/save", response_model=JobResponse)
async def speech_to_text_save(
    request: Request,
    audio_file: UploadFile = File(...),
    webhook_url: Optional[str] = Form(None),
    original_path: Optional[str] = Form(None),
    enable_diarization: Optional[bool] = Form(False),
    language: Optional[str] = Form("id"),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT save request received for file: {audio_file.filename} =====")
    
    temp_audio_path = None
    
    try:
        _log_timestamp(f"Webhook URL: {webhook_url}")
        _log_timestamp(f"Original path: {original_path}")
        _log_timestamp(f"Diarization: {enable_diarization}, Language: {language}")

        stt = request.app.state.stt
        
        # Validate file
        is_valid, file_size = safe_validate_file(stt, audio_file)
        if not is_valid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file. Format: {Path(audio_file.filename).suffix}, "
                    f"Size: {file_size}, Supported: {', '.join(stt.ALLOWED_AUDIO_EXTENSIONS)}"
            )
        
        _log_timestamp(f"Validation passed - Size: {file_size} bytes")

        # Generate job ID
        job_id = str(uuid.uuid4())
        _log_timestamp(f"Generated job ID: {job_id}")
        
        # Create job entry
        job_storage[job_id] = JobStatus(
            job_id=job_id,
            status="pending",
            created_at=datetime.now(),
            webhook_url=webhook_url,
            original_path=original_path,
        )

        # Save uploaded file
        save_start = time.time()
        _log_timestamp("Saving uploaded file...", job_id=job_id)
        
        fd, temp_audio_path = tempfile.mkstemp(
            suffix=Path(audio_file.filename).suffix,
            prefix="upload_"
        )
        try:
            with os.fdopen(fd, "wb") as tmp:
                audio_file.file.seek(0)  # Ensure at start
                shutil.copyfileobj(audio_file.file, tmp)
                
            # Validate saved file
            if not os.path.exists(temp_audio_path):
                raise IOError("Failed to save audio file")
                
            saved_size = os.path.getsize(temp_audio_path)
            if saved_size == 0:
                raise ValueError("Saved audio file is empty")
                
            _log_timestamp(f"Audio saved: {temp_audio_path} ({saved_size} bytes)", save_start, job_id)
        except Exception as e:
            if temp_audio_path and os.path.exists(temp_audio_path):
                os.remove(temp_audio_path)
            raise

        name_without_ext = Path(audio_file.filename).stem
        api_url = f"{URL_SAVE_DB}{name_without_ext}"
        _log_timestamp(f"Target API: {api_url}", job_id=job_id)

        # Schedule background task dengan parameter diarization
        background_tasks.add_task(
            process_and_upload_with_webhook,
            job_id,
            temp_audio_path,
            audio_file.filename,
            stt,
            api_url,
            enable_diarization,  # Teruskan parameter diarization
            language
        )
        
        _log_timestamp(f"===== Request accepted - Job queued =====", start_time, job_id)

        return JobResponse(
            job_id=job_id,
            status="accepted",
            message=f"Processing started for {audio_file.filename}"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT save error: {str(e)}", exc_info=True)
        
        if temp_audio_path and os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except:
                pass
                
        raise HTTPException(status_code=500, detail=f"Failed to schedule task: {str(e)}")

@router.get("/speech/stt/status/{job_id}")
async def get_job_status(job_id: str):
    """Get job status"""
    _log_timestamp(f"Status check for job: {job_id}")
    
    if job_id not in job_storage:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = job_storage[job_id]
    
    return {
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
        "error_message": job.error_message,
        "webhook_url": job.webhook_url,
        "speaker_count": job.speaker_count,
        "processing_time": job.processing_time,
        "audio_duration": job.audio_duration,
    }

@router.get("/speech/stt/status")
async def get_all_jobs():
    """Get all jobs status"""
    _log_timestamp(f"All jobs status request - Total: {len(job_storage)}")
    return [job.dict() for job in job_storage.values()]