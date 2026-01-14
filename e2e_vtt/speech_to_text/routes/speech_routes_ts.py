# speech_routes.py
import os, io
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

class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    created_at: datetime
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    webhook_url: Optional[str] = None  # Store webhook URL for this job
    original_path: Optional[str] = None
    marker_path: Optional[str] = None

class TranscriptionResponse(BaseModel):
    success: bool
    text: str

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
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT request received for file: {audio_file.filename} =====")
    
    try:
        stt = request.app.state.stt
        
        process_start = time.time()
        _log_timestamp("Starting STT processing...")
        
        transcribed_text, _, _ = stt.process_audio_file(file=audio_file)
        
        _log_timestamp(f"STT processing completed - Text length: {len(transcribed_text)} chars", process_start)
        _log_timestamp(f"===== Request completed successfully =====", start_time)
        
        return TranscriptionResponse(
            success=True,
            text=transcribed_text,
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during STT processing")

@router.post("/speech/stt/download")
async def speech_to_text_download(
    request: Request,
    audio_file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT download request received for file: {audio_file.filename} =====")
    
    try:
        stt = request.app.state.stt
        
        # Transcription
        transcribe_start = time.time()
        _log_timestamp("Starting STT processing...")
        transcribed_text, _, _ = stt.process_audio_file(file=audio_file)
        _log_timestamp(f"STT processing completed - Text length: {len(transcribed_text)} chars", transcribe_start)

        # Create temp file
        file_create_start = time.time()
        _log_timestamp("Creating temporary text file...")
        fd, temp_path = tempfile.mkstemp(suffix=".txt", prefix="transcription_")
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(transcribed_text)
        _log_timestamp(f"Text file created: {temp_path}", file_create_start)

        original_name = audio_file.filename or "audio"
        base_name, _ = os.path.splitext(original_name)
        download_name = f"{base_name}_transcription.txt"

        background_tasks.add_task(os.remove, temp_path)
        
        _log_timestamp(f"===== Download file prepared: {download_name} =====", start_time)

        return FileResponse(
            temp_path,
            media_type="text/plain",
            filename=download_name,
            background=background_tasks,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"STT download error: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during STT file generation")

def send_webhook_notification(job_id: str, status: str, result: dict = None, error: str = None):
    """
    Send webhook notification about job completion
    """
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
        }
        
        _log_timestamp(f"Sending webhook to: {job.webhook_url}", job_id=job_id)
        webhook_start = time.time()
        
        response = requests.post(
            job.webhook_url,
            json=payload,
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            _log_timestamp(f"Webhook sent successfully - Status: {response.status_code}", webhook_start, job_id)
        else:
            _log_timestamp(f"Webhook failed - Status: {response.status_code}", webhook_start, job_id)
            logger.error(f"Webhook response: {response.text}")
            
    except Exception as e:
        logger.error(f"Webhook error for job {job_id}: {str(e)}")

def process_and_upload_with_webhook(job_id: str, temp_audio_path: str, original_filename: str, stt, api_url: str):
    """
    Runs in the background: transcribe audio, make PDF, send to external API with webhook notifications.
    """
    overall_start = time.time()
    _log_timestamp(f"===== Background processing started for file: {original_filename} =====", job_id=job_id)
    
    try:
        # Update status to processing
        job_storage[job_id].status = "processing"
        job_storage[job_id].created_at = datetime.now()
        _log_timestamp("Job status updated to PROCESSING", job_id=job_id)

        # Load audio file
        load_start = time.time()
        _log_timestamp("Loading audio file from temp storage...", job_id=job_id)
        with open(temp_audio_path, "rb") as f:
            upload = UploadFile(
                filename=original_filename,
                file=io.BytesIO(f.read())
            )
        _log_timestamp("Audio file loaded", load_start, job_id)
        
        # Run transcription
        transcribe_start = time.time()
        _log_timestamp("Starting STT transcription...", job_id=job_id)
        transcribed_text, _, _ = stt.process_audio_file(file=upload)
        _log_timestamp(f"Transcription completed - Text length: {len(transcribed_text)} chars", transcribe_start, job_id)

        # Create PDF
        pdf_start = time.time()
        _log_timestamp("Creating PDF document...", job_id=job_id)
        pdf_buffer = create_transcription_pdf(transcribed_text, original_filename)
        _log_timestamp(f"PDF created - Size: {len(pdf_buffer.getvalue())} bytes", pdf_start, job_id)
        
        # Save PDF to temp file
        save_pdf_start = time.time()
        _log_timestamp("Saving PDF to temporary file...", job_id=job_id)
        fd, temp_pdf_path = tempfile.mkstemp(suffix=".pdf", prefix="transcription_")
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(pdf_buffer.getvalue())
        _log_timestamp(f"PDF saved to: {temp_pdf_path}", save_pdf_start, job_id)

        # Send to external API
        api_start = time.time()
        _log_timestamp(f"Sending PDF to external API: {api_url}", job_id=job_id)
        json_req = {"file_path": temp_pdf_path}
        headers = {"accept": "application/json"}
        response = requests.post(api_url, json=json_req, headers=headers)
        _log_timestamp(f"API response received - Status: {response.status_code}", api_start, job_id)
        logger.info(f"API response body: {response.text}")
        
        if response.status_code == 200:
            # Update status to completed
            job_storage[job_id].status = "completed"
            job_storage[job_id].completed_at = datetime.now()
            _log_timestamp("Job status updated to COMPLETED", job_id=job_id)
            
            # Send webhook notification for success
            webhook_start = time.time()
            send_webhook_notification(
                job_id=job_id,
                status="completed",
                result={"message": f"PDF uploaded successfully for {original_filename}"}
            )
            _log_timestamp("Success webhook notification sent", webhook_start, job_id)
            
            _log_timestamp(f"===== Job completed successfully =====", overall_start, job_id)
        else:
            # Update status to failed
            error_msg = f"API returned {response.status_code}: {response.text}"
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = error_msg
            job_storage[job_id].completed_at = datetime.now()
            _log_timestamp(f"Job status updated to FAILED - {error_msg}", job_id=job_id)
            
            # Send webhook notification for failure
            send_webhook_notification(
                job_id=job_id,
                status="failed",
                error=error_msg
            )
            
            _log_timestamp(f"===== Job failed =====", overall_start, job_id)

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Background processing error for job {job_id}: {error_msg}")
        
        # Update status to failed
        if job_id in job_storage:
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = error_msg
            job_storage[job_id].completed_at = datetime.now()
            
            # Send webhook notification for failure
            send_webhook_notification(
                job_id=job_id,
                status="failed",
                error=error_msg
            )
        
        _log_timestamp(f"===== Job failed with exception =====", overall_start, job_id)
        
    finally:
        # Clean up both audio + pdf temp files
        cleanup_start = time.time()
        _log_timestamp("Cleaning up temporary files...", job_id=job_id)
        try:
            os.remove(temp_audio_path)
            logger.info(f"Removed audio temp file: {temp_audio_path}")
        except FileNotFoundError:
            logger.warning(f"Audio temp file not found: {temp_audio_path}")
        except Exception as e:
            logger.error(f"Failed to remove audio temp file: {e}")
            
        try:
            os.remove(temp_pdf_path)
            logger.info(f"Removed PDF temp file: {temp_pdf_path}")
        except Exception as e:
            logger.warning(f"Failed to remove PDF temp file: {e}")
        
        _log_timestamp("Cleanup completed", cleanup_start, job_id)

@router.post("/speech/stt/save", response_model=JobResponse)
async def speech_to_text_save(
    request: Request,
    audio_file: UploadFile = File(...),
    webhook_url: Optional[str] = Form(None),
    original_path: Optional[str] = Form(None),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    _log_timestamp(f"===== STT save request received for file: {audio_file.filename} =====")
    
    try:
        _log_timestamp(f"Webhook URL: {webhook_url}")
        _log_timestamp(f"Original path: {original_path}")

        # Generate unique job ID
        job_create_start = time.time()
        job_id = str(uuid.uuid4())
        _log_timestamp(f"Generated job ID: {job_id}", job_create_start)
        
        # Create job tracking entry
        job_storage[job_id] = JobStatus(
            job_id=job_id,
            status="pending",
            created_at=datetime.now(),
            completed_at=None,
            error_message=None,
            webhook_url=webhook_url,
            original_path=original_path,
        )
        _log_timestamp("Job tracking entry created", job_id=job_id)

        # Save uploaded file to safe temp path
        save_start = time.time()
        _log_timestamp("Saving uploaded file to temporary location...", job_id=job_id)
        fd, temp_audio_path = tempfile.mkstemp(suffix=Path(audio_file.filename).suffix, prefix="upload_")
        with os.fdopen(fd, "wb") as tmp:
            shutil.copyfileobj(audio_file.file, tmp)
        _log_timestamp(f"Audio file saved to: {temp_audio_path}", save_start, job_id)

        stt = request.app.state.stt
        name_without_ext = Path(audio_file.filename).stem
        api_url = f"{URL_SAVE_DB}{name_without_ext}"
        _log_timestamp(f"Target API URL: {api_url}", job_id=job_id)

        # Schedule background task
        schedule_start = time.time()
        _log_timestamp("Scheduling background task...", job_id=job_id)
        background_tasks.add_task(
            process_and_upload_with_webhook, job_id, temp_audio_path, audio_file.filename, stt, api_url
        )
        _log_timestamp("Background task scheduled successfully", schedule_start, job_id)
        
        _log_timestamp(f"===== Request accepted - Job queued =====", start_time, job_id)

        return JobResponse(
            job_id=job_id,
            status="accepted",
            message=f"Processing started for {audio_file.filename} with job ID {job_id}"
        )

    except Exception as e:
        logger.error(f"STT save_db error: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to schedule background task")

@router.get("/speech/stt/status/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the status of a transcription job (fallback method)
    """
    _log_timestamp(f"Status check request for job: {job_id}")
    
    if job_id not in job_storage:
        _log_timestamp(f"Job not found: {job_id}")
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = job_storage[job_id]
    _log_timestamp(f"Job status retrieved: {job.status}", job_id=job_id)
    
    return {
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
        "error_message": job.error_message,
        "webhook_url": job.webhook_url
    }

@router.get("/speech/stt/status")
async def get_all_jobs():
    """
    Get all job statuses
    """
    _log_timestamp(f"All jobs status request - Total jobs: {len(job_storage)}")
    return [job.dict() for job in job_storage.values()]