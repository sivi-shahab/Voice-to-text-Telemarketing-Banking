import os, io
import tempfile
import requests
from fastapi import APIRouter, HTTPException, UploadFile, File, BackgroundTasks, Request, Form
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict
from pathlib import Path
import uuid
import logging
from utils.vars import URL_SAVE_DB
from utils.pdf_builder import create_transcription_pdf
import shutil
from datetime import datetime
import time
import asyncio
import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Job tracking storage (in production, use Redis or database)
job_storage = {}

class TimingInfo(BaseModel):
    """Track timing for each processing step"""
    upload_time: Optional[float] = None
    transcription_time: Optional[float] = None
    pdf_creation_time: Optional[float] = None
    api_upload_time: Optional[float] = None
    webhook_time: Optional[float] = None
    total_time: Optional[float] = None

class JobStatus(BaseModel):
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    error_message: Optional[str] = None
    webhook_url: Optional[str] = None
    original_path: Optional[str] = None
    marker_path: Optional[str] = None
    timing: Optional[TimingInfo] = None

class TranscriptionResponse(BaseModel):
    success: bool
    text: str
    processing_time: Optional[float] = None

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
    try:
        stt = request.app.state.stt
        logger.info(f"[STT] Started processing file: {audio_file.filename}")
        
        transcription_start = time.time()
        transcribed_text, _, _ = stt.process_audio_file(file=audio_file)
        transcription_time = time.time() - transcription_start
        
        total_time = time.time() - start_time
        logger.info(f"[STT] Completed in {total_time:.2f}s (transcription: {transcription_time:.2f}s)")
        
        return TranscriptionResponse(
            success=True,
            text=transcribed_text,
            processing_time=total_time
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[STT] Error after {time.time() - start_time:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during STT processing")

@router.post("/speech/stt/download")
async def speech_to_text_download(
    request: Request,
    audio_file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    start_time = time.time()
    try:
        stt = request.app.state.stt
        logger.info(f"[STT-Download] Started processing: {audio_file.filename}")

        transcription_start = time.time()
        transcribed_text, _, _ = stt.process_audio_file(file=audio_file)
        transcription_time = time.time() - transcription_start
        logger.info(f"[STT-Download] Transcription completed in {transcription_time:.2f}s")

        file_creation_start = time.time()
        fd, temp_path = tempfile.mkstemp(suffix=".txt", prefix="transcription_")
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            tmp.write(transcribed_text)
        file_creation_time = time.time() - file_creation_start
        
        logger.info(f"[STT-Download] File created in {file_creation_time:.2f}s")

        original_name = audio_file.filename or "audio"
        base_name, _ = os.path.splitext(original_name)
        download_name = f"{base_name}_transcription.txt"

        background_tasks.add_task(os.remove, temp_path)
        
        total_time = time.time() - start_time
        logger.info(f"[STT-Download] Total processing time: {total_time:.2f}s")

        return FileResponse(
            temp_path,
            media_type="text/plain",
            filename=download_name,
            background=background_tasks,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[STT-Download] Error after {time.time() - start_time:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error during STT file generation")

async def send_webhook_notification_async(job_id: str, status: str, result: dict = None, error: str = None):
    """
    Send webhook notification asynchronously (non-blocking)
    """
    webhook_start = time.time()
    
    if job_id not in job_storage:
        logger.error(f"[Webhook] Job {job_id} not found in storage")
        return
    
    job = job_storage[job_id]
    if not job.webhook_url:
        logger.info(f"[Webhook] No webhook URL for job {job_id}, skipping")
        return
    
    try:
        payload = {
            "job_id": job_id,
            "status": status,
            "created_at": job.created_at.isoformat() if job.created_at else None,
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "result": result,
            "error": error,
            "original_path": job.original_path,
            "marker_path": job.marker_path,
            "timing": job.timing.dict() if job.timing else None,
        }
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                job.webhook_url,
                json=payload,
                timeout=10.0,  # Reduced timeout from 30s to 10s
                headers={"Content-Type": "application/json"}
            )
        
        webhook_time = time.time() - webhook_start
        
        if response.status_code == 200:
            logger.info(f"[Webhook] Sent successfully for job {job_id} in {webhook_time:.2f}s")
        else:
            logger.error(f"[Webhook] Failed for job {job_id}: {response.status_code} (took {webhook_time:.2f}s)")
            
    except asyncio.TimeoutError:
        logger.error(f"[Webhook] Timeout for job {job_id} after {time.time() - webhook_start:.2f}s")
    except Exception as e:
        logger.error(f"[Webhook] Error for job {job_id} after {time.time() - webhook_start:.2f}s: {str(e)}")

def send_webhook_notification(job_id: str, status: str, result: dict = None, error: str = None):
    """
    Synchronous wrapper for webhook notification
    """
    try:
        asyncio.create_task(send_webhook_notification_async(job_id, status, result, error))
    except RuntimeError:
        # Fallback to sync version if no event loop
        webhook_start = time.time()
        
        if job_id not in job_storage:
            logger.error(f"[Webhook] Job {job_id} not found")
            return
        
        job = job_storage[job_id]
        if not job.webhook_url:
            return
        
        try:
            payload = {
                "job_id": job_id,
                "status": status,
                "created_at": job.created_at.isoformat() if job.created_at else None,
                "started_at": job.started_at.isoformat() if job.started_at else None,
                "completed_at": job.completed_at.isoformat() if job.completed_at else None,
                "result": result,
                "error": error,
                "original_path": job.original_path,
                "marker_path": job.marker_path,
                "timing": job.timing.dict() if job.timing else None,
            }
            
            response = requests.post(
                job.webhook_url,
                json=payload,
                timeout=10,  # Reduced timeout
                headers={"Content-Type": "application/json"}
            )
            
            webhook_time = time.time() - webhook_start
            
            if response.status_code == 200:
                logger.info(f"[Webhook] Sent successfully in {webhook_time:.2f}s")
            else:
                logger.error(f"[Webhook] Failed: {response.status_code} (took {webhook_time:.2f}s)")
                
        except Exception as e:
            logger.error(f"[Webhook] Error after {time.time() - webhook_start:.2f}s: {str(e)}")

def process_and_upload_with_webhook(job_id: str, temp_audio_path: str, original_filename: str, stt, api_url: str):
    """
    Runs in the background with detailed timing information
    """
    job_start_time = time.time()
    timing = TimingInfo()
    
    try:
        logger.info(f"[BG-{job_id}] Started processing: {original_filename}")
        
        # Update status to processing
        job_storage[job_id].status = "processing"
        job_storage[job_id].started_at = datetime.now()

        # Step 1: Load file
        upload_start = time.time()
        with open(temp_audio_path, "rb") as f:
            file_content = f.read()
            upload = UploadFile(
                filename=original_filename,
                file=io.BytesIO(file_content)
            )
        timing.upload_time = time.time() - upload_start
        logger.info(f"[BG-{job_id}] File loaded in {timing.upload_time:.2f}s")
        
        # Step 2: Transcription
        transcription_start = time.time()
        transcribed_text, _, _ = stt.process_audio_file(file=upload)
        timing.transcription_time = time.time() - transcription_start
        logger.info(f"[BG-{job_id}] Transcription completed in {timing.transcription_time:.2f}s")

        # Step 3: PDF Creation
        pdf_start = time.time()
        pdf_buffer = create_transcription_pdf(transcribed_text, original_filename)
        
        fd, temp_pdf_path = tempfile.mkstemp(suffix=".pdf", prefix="transcription_")
        with os.fdopen(fd, "wb") as tmp:
            tmp.write(pdf_buffer.getvalue())
        timing.pdf_creation_time = time.time() - pdf_start
        logger.info(f"[BG-{job_id}] PDF created in {timing.pdf_creation_time:.2f}s")

        # Step 4: Upload to external API
        api_start = time.time()
        json_req = {"file_path": temp_pdf_path}
        headers = {"accept": "application/json"}
        response = requests.post(api_url, json=json_req, headers=headers, timeout=60)
        timing.api_upload_time = time.time() - api_start
        logger.info(f"[BG-{job_id}] API upload completed in {timing.api_upload_time:.2f}s - Status: {response.status_code}")
        
        if response.status_code == 200:
            # Calculate total time
            timing.total_time = time.time() - job_start_time
            
            # Update status to completed
            job_storage[job_id].status = "completed"
            job_storage[job_id].completed_at = datetime.now()
            job_storage[job_id].timing = timing
            
            # Send webhook notification
            webhook_start = time.time()
            send_webhook_notification(
                job_id=job_id,
                status="completed",
                result={
                    "message": f"PDF uploaded successfully for {original_filename}",
                    "timing": timing.dict()
                }
            )
            timing.webhook_time = time.time() - webhook_start
            
            logger.info(f"[BG-{job_id}] ✅ Completed successfully in {timing.total_time:.2f}s")
            logger.info(f"[BG-{job_id}] Breakdown - Upload: {timing.upload_time:.2f}s, "
                       f"Transcription: {timing.transcription_time:.2f}s, "
                       f"PDF: {timing.pdf_creation_time:.2f}s, "
                       f"API: {timing.api_upload_time:.2f}s, "
                       f"Webhook: {timing.webhook_time:.2f}s")
        else:
            timing.total_time = time.time() - job_start_time
            
            # Update status to failed
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = f"API returned {response.status_code}: {response.text}"
            job_storage[job_id].completed_at = datetime.now()
            job_storage[job_id].timing = timing
            
            # Send webhook notification
            send_webhook_notification(
                job_id=job_id,
                status="failed",
                error=f"API returned {response.status_code}: {response.text}"
            )
            
            logger.error(f"[BG-{job_id}] ❌ Failed after {timing.total_time:.2f}s: {response.status_code}")

    except Exception as e:
        timing.total_time = time.time() - job_start_time
        logger.error(f"[BG-{job_id}] ❌ Exception after {timing.total_time:.2f}s: {str(e)}")
        
        if job_id in job_storage:
            job_storage[job_id].status = "failed"
            job_storage[job_id].error_message = str(e)
            job_storage[job_id].completed_at = datetime.now()
            job_storage[job_id].timing = timing
            
            send_webhook_notification(
                job_id=job_id,
                status="failed",
                error=str(e)
            )
    finally:
        # Clean up temp files
        for path in [temp_audio_path, temp_pdf_path if 'temp_pdf_path' in locals() else None]:
            if path:
                try:
                    os.remove(path)
                    logger.info(f"[BG-{job_id}] Cleaned up: {path}")
                except Exception as e:
                    logger.warning(f"[BG-{job_id}] Failed to clean up {path}: {e}")

@router.post("/speech/stt/save", response_model=JobResponse)
async def speech_to_text_save(
    request: Request,
    audio_file: UploadFile = File(...),
    webhook_url: Optional[str] = Form(None),
    original_path: Optional[str] = Form(None),
    background_tasks: BackgroundTasks = None,
):
    request_start = time.time()
    try:
        logger.info(f"[STT-Save] Request received for: {audio_file.filename}")
        if webhook_url:
            logger.info(f"[STT-Save] Webhook URL: {webhook_url}")
        if original_path:
            logger.info(f"[STT-Save] Original path: {original_path}")

        # Generate unique job ID
        job_id = str(uuid.uuid4())
        
        # Create job tracking entry
        job_storage[job_id] = JobStatus(
            job_id=job_id,
            status="pending",
            created_at=datetime.now(),
            webhook_url=webhook_url,
            original_path=original_path,
        )

        # Save uploaded file
        save_start = time.time()
        fd, temp_audio_path = tempfile.mkstemp(suffix=Path(audio_file.filename).suffix, prefix="upload_")
        with os.fdopen(fd, "wb") as tmp:
            shutil.copyfileobj(audio_file.file, tmp)
        save_time = time.time() - save_start
        logger.info(f"[STT-Save] File saved in {save_time:.2f}s")

        stt = request.app.state.stt
        name_without_ext = Path(audio_file.filename).stem
        api_url = f"{URL_SAVE_DB}{name_without_ext}"

        # Schedule background task
        background_tasks.add_task(
            process_and_upload_with_webhook, job_id, temp_audio_path, audio_file.filename, stt, api_url
        )
        
        request_time = time.time() - request_start
        logger.info(f"[STT-Save] Job {job_id} scheduled in {request_time:.2f}s")

        return JobResponse(
            job_id=job_id,
            status="accepted",
            message=f"Processing started for {audio_file.filename} with job ID {job_id}"
        )

    except Exception as e:
        logger.error(f"[STT-Save] Failed after {time.time() - request_start:.2f}s: {str(e)}")
        raise HTTPException(status_code=500, detail="Failed to schedule background task")

@router.get("/speech/stt/status/{job_id}")
async def get_job_status(job_id: str):
    """
    Get the status of a transcription job with timing information
    """
    if job_id not in job_storage:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = job_storage[job_id]
    
    response_data = {
        "job_id": job.job_id,
        "status": job.status,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "error_message": job.error_message,
        "webhook_url": job.webhook_url,
        "original_path": job.original_path,
        "timing": job.timing.dict() if job.timing else None
    }
    
    # Calculate duration if completed
    if job.started_at and job.completed_at:
        duration = (job.completed_at - job.started_at).total_seconds()
        response_data["duration_seconds"] = duration
    
    return response_data

@router.get("/speech/stt/status")
async def get_all_jobs():
    """
    Get all job statuses with timing information
    """
    jobs_list = []
    for job in job_storage.values():
        job_dict = job.dict()
        
        # Add duration calculation
        if job.started_at and job.completed_at:
            duration = (job.completed_at - job.started_at).total_seconds()
            job_dict["duration_seconds"] = duration
        
        jobs_list.append(job_dict)
    
    return jobs_list