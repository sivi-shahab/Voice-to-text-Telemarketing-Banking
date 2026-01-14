from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from routes import speech_routes
from contextlib import asynccontextmanager
from model.speech_stt import SpeechSTT
from utils.vars import PORT,MAX_FILE_SIZE, MODEL_WHISPER
from pathlib import Path
import os
import logging

logger = logging.getLogger("webhook")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    stt = SpeechSTT(MODEL_WHISPER, MAX_FILE_SIZE)
    stt.load_model()
    app.state.stt = stt
    yield
    # Shutdown
    stt = None
    app.state.stt = None

app = FastAPI(
    title="Speech Project API",
    description="A FastAPI server for speech processing",
    version="1.0.0",
    lifespan=lifespan
)

# @app.on_event("startup")
# def startup_event():
#     stt = SpeechSTT(MODEL_WHISPER, MAX_FILE_SIZE)
#     stt.load_model()
#     app.state.stt = stt  # store in app.state so routers can access

def _is_success_status(v) -> bool:
    # Terima boolean True atau string umum sukses
    if isinstance(v, bool):
        return v is True
    if isinstance(v, str):
        return v.lower() in {"completed", "succeeded", "success", "ok", "done"}
    return False

# Webhook callback endpoint
# @app.post("/speech/webhook/callback")
# async def webhook_callback(request: Request):
#     """
#     Webhook callback endpoint - called by STT API when upload PDF completes
#     Only delete the original recording file when PDF upload is successful
#     """
#     try:
#         payload = await request.json()
#         job_id = payload.get("job_id")
#         status = payload.get("status")
#         result = payload.get("result")
#         error = payload.get("error")
        
#         # Get original_path from query params
#         # original_path = request.query_params.get("original_path")
#         # Ambil original_path terutama dari body; fallback dari query param
#         original_path = (
#             payload.get("original_path")
#             or payload.get("file_path")
#             or request.query_params.get("original_path")
#     )
        
#         logger.info(f"Webhook received for job {job_id}, status: {status}, original_path: {original_path}")

        
#     if _is_success_status(status):
#         # Hapus sumber rekaman jika ada
#         if original_path:
#             src = Path(original_path)
#             try:
#                 if src.exists():
#                     os.remove(src)
#                     logger.info(f"[WEBHOOK] Deleted source: {src}")
#                 else:
#                     logger.warning(f"[WEBHOOK] Source not found: {src}")
#             except Exception as e:
#                 logger.exception(f"[WEBHOOK] Delete source failed: {src}: {e}")

#             # Hapus marker anti-duplikasi (*.queued) bila ada
#             try:
#                 marker = Path(f"{src}.queued")
#                 if not marker.exists():
#                     # alternatif pola nama
#                     marker = src.with_suffix(src.suffix + ".queued")
#                 if marker.exists():
#                     os.remove(marker)
#                     logger.info(f"[WEBHOOK] Deleted marker: {marker}")
#             except Exception as e:
#                 logger.exception(f"[WEBHOOK] Delete marker failed: {marker}: {e}")
#         else:
#             logger.warning("[WEBHOOK] Missing original_path; nothing to delete")

#     else:
#         # Gagal: simpan untuk investigasi / retry
#         logger.error(f"[WEBHOOK] Job failed. job_id={job_id} status={status} error={error}")
#         if original_path:
#             logger.info(f"[WEBHOOK] Keeping original: {original_path}")

#     # Selalu balas 200 agar sender menganggap diterima
#     return {"status": "received", "job_id": job_id}


    #     if status == "completed":
    #         logger.info(f"Job {job_id} completed successfully")
            
    #         # Hanya hapus file recording jika original_path disediakan dan file ada
    #         if original_path:
    #             recording_path = Path(original_path)
    #             if recording_path.exists():
    #                 try:
    #                     os.remove(recording_path)
    #                     logger.info(f"Successfully deleted original recording: {recording_path}")
    #                 except Exception as e:
    #                     logger.error(f"Failed to delete recording {recording_path}: {str(e)}")
    #             else:
    #                 logger.warning(f"Original recording file not found: {original_path}")
            
    #     elif status == "failed":
    #         logger.error(f"Job {job_id} failed: {error}")
    #         # Jika gagal, file recording tetap disimpan untuk retry manual jika perlu
    #         logger.info(f"Original recording kept at: {original_path}")
        
    #     return {"status": "received", "job_id": job_id}
    
    # except Exception as e:
    #     logger.error(f"Webhook callback error: {str(e)}")
    #     return {"status": "error", "message": str(e)}
@app.post("/speech/webhook/callback")
async def webhook_callback(
    request: Request,
    # x_webhook_secret: str | None = Header(default=None),   # kirimkan dari sender: X-Webhook-Secret
):
    # (Opsional) validasi secret
    # if WEBHOOK_SECRET and x_webhook_secret != WEBHOOK_SECRET:
    #     raise HTTPException(status_code=401, detail="Invalid webhook secret")

    try:
        payload = await request.json()
    except Exception as e:
        logger.error(f"[WEBHOOK] Invalid JSON: {e}")
        # Tetap kembalikan 200 supaya sender tak retry agresif
        return {"status": "error", "message": "invalid json"}

    job_id = payload.get("job_id")
    status = payload.get("status")
    error  = payload.get("error")

    # Ambil original_path terutama dari body; fallback dari query param
    original_path = (
        payload.get("original_path")
        or payload.get("file_path")
        or request.query_params.get("original_path")
    )

    logger.info(f"[WEBHOOK] job={job_id} status={status} original_path={original_path}")

    if _is_success_status(status):
        # Hapus sumber rekaman jika ada
        if original_path:
            src = Path(original_path)
            try:
                if src.exists():
                    os.remove(src)
                    logger.info(f"[WEBHOOK] Deleted source: {src}")
                else:
                    logger.warning(f"[WEBHOOK] Source not found: {src}")
            except Exception as e:
                logger.exception(f"[WEBHOOK] Delete source failed: {src}: {e}")

            # Hapus marker anti-duplikasi (*.queued) bila ada
            try:
                marker = Path(f"{src}.queued")
                if not marker.exists():
                    # alternatif pola nama
                    marker = src.with_suffix(src.suffix + ".queued")
                if marker.exists():
                    os.remove(marker)
                    logger.info(f"[WEBHOOK] Deleted marker: {marker}")
            except Exception as e:
                logger.exception(f"[WEBHOOK] Delete marker failed: {marker}: {e}")
        else:
            logger.warning("[WEBHOOK] Missing original_path; nothing to delete")

    else:
        # Gagal: simpan untuk investigasi / retry
        logger.error(f"[WEBHOOK] Job failed. job_id={job_id} status={status} error={error}")
        if original_path:
            logger.info(f"[WEBHOOK] Keeping original: {original_path}")

    # Selalu balas 200 agar sender menganggap diterima
    return {"status": "received", "job_id": job_id}
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(speech_routes.router, prefix="/api/v1", tags=["speech"])

if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=PORT,
        reload=False,
        log_level="info",
        workers=3
    )
