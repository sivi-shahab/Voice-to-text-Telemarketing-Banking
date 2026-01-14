# backend/main.py
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import RedirectResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from botocore.exceptions import ClientError
from typing import Optional
from pydantic import BaseModel
import os
from datetime import datetime
import tempfile
import logging
import pytz  # NEW

# --- NEW: SQLAlchemy untuk koneksi Postgres (untuk upsert processed_at)
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from s3_service import save_text_to_s3, read_text_from_s3, save_pdf_to_s3
from config import get_s3_client, BUCKET_NAME

# -------------------- Logging --------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------- Konfigurasi --------------------
S3_PREFIX: str = os.getenv("S3_PREFIX", "")  # contoh: "tickets/"
MAX_PDF_BYTES = 10 * 1024 * 1024  # 10MB
PDF_TEMP_DIR = tempfile.gettempdir()  # /tmp/

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg2://datamgmt:D%40t44mgmt%21123@10.155.32.17:5432/da"
)

_engine = None
def _db():
    global _engine
    if _engine is None:
        _engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            pool_recycle=1800,
            future=True,
        )
    return _engine

app = FastAPI(title="S3 Voice to Text TMS API", version="1.1.0")

# -------------------- CORS --------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # set ke FE domain di produksi
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== MODELS ====================
class FilePathRequest(BaseModel):
    file_path: str

class VoiceText(BaseModel):
    text: str

# ==================== HELPERS ====================
def format_file_size(size_bytes: int) -> str:
    if size_bytes == 0:
        return "0 B"
    size_names = ["B", "KB", "MB", "GB", "TB"]
    import math
    i = int(math.floor(math.log(size_bytes, 1024)))
    p = math.pow(1024, i)
    s = round(size_bytes / p, 2)
    return f"{s} {size_names[i]}"

def _s3_key(ticket_id: str) -> str:
    return f"{S3_PREFIX}{ticket_id}.pdf"

def _head_or_404(s3, key: str):
    try:
        s3.head_object(Bucket=BUCKET_NAME, Key=key)
    except ClientError:
        raise HTTPException(status_code=404, detail="PDF not found in S3")

def _gen_presigned(s3, key: str, *, inline: bool, expires: int = 300) -> str:
    disp = "inline" if inline else "attachment"
    return s3.generate_presigned_url(
        ClientMethod="get_object",
        Params={
            "Bucket": BUCKET_NAME,
            "Key": key,
            "ResponseContentType": "application/pdf",
            "ResponseContentDisposition": f'{disp}; filename="{os.path.basename(key)}"',
        },
        ExpiresIn=expires,
    )

# ==================== DB HELPERS ====================
def _upsert_processing_at(ticket_id: str) -> tuple[bool, str]:
    try:
        eng = _db()
        with eng.begin() as conn:
            upd = conn.execute(
                text("""
                    UPDATE dashboard.recording_tms_api
                       SET processing_at = NOW()
                     WHERE tiket_id = :tiket_id
                """),
                {"tiket_id": ticket_id},
            )
            if upd.rowcount and upd.rowcount > 0:
                return True, "processing_at updated"
            conn.execute(
                text("""
                    INSERT INTO dashboard.recording_tms_api (tiket_id, processing_at)
                    VALUES (:tiket_id, NOW())
                """),
                {"tiket_id": ticket_id},
            )
            return True, "processing_at inserted"
    except SQLAlchemyError as e:
        logger.error(f"DB upsert processing_at failed: {e}", exc_info=True)
        return False, f"DB error: {e}"

def _update_processed_at(ticket_id: str, processed_at: Optional[datetime] = None) -> tuple[bool, str]:
    try:
        eng = _db()
        with eng.begin() as conn:
            if processed_at is None:
                res = conn.execute(
                    text("""
                        UPDATE dashboard.recording_tms_api
                           SET processed_at = NOW()
                         WHERE tiket_id = :tiket_id
                    """),
                    {"tiket_id": ticket_id},
                )
            else:
                res = conn.execute(
                    text("""
                        UPDATE dashboard.recording_tms_api
                           SET processed_at = :processed_at
                         WHERE tiket_id = :tiket_id
                    """),
                    {"tiket_id": ticket_id, "processed_at": processed_at},
                )
            if res.rowcount and res.rowcount > 0:
                return True, "processed_at updated"
            return False, "ticket_id not found for processed_at update"
    except SQLAlchemyError as e:
        logger.error(f"DB update processed_at failed: {e}", exc_info=True)
        return False, f"DB error: {e}"

# ==================== LIST & SEARCH ====================
@app.get("/tickets")
async def get_all_tickets(
    page_token: Optional[str] = Query(None),
    max_keys: int = Query(100, ge=1, le=1000),
):
    try:
        s3 = get_s3_client()
        params = {"Bucket": BUCKET_NAME, "MaxKeys": max_keys}
        if page_token:
            params["ContinuationToken"] = page_token
        response = s3.list_objects_v2(**params)

        tickets = []
        if "Contents" in response:
            for obj in response["Contents"]:
                if obj["Key"].endswith(".pdf"):
                    ticket_id = obj["Key"].replace(S3_PREFIX, "")[:-4]
                    tickets.append({
                        "ticket_id": ticket_id,
                        "filename": obj["Key"],
                        "size": obj["Size"],
                        "size_formatted": format_file_size(obj["Size"]),
                        "last_modified": obj["LastModified"].isoformat(),
                        "last_modified_formatted": obj["LastModified"].strftime("%Y-%m-%d %H:%M:%S"),
                        "etag": obj["ETag"].strip('"'),
                        "download_url": f"/api/download/{ticket_id}",
                        "view_url": f"/api/view/{ticket_id}",
                        "presigned_url": f"/api/presigned-url/{ticket_id}",
                    })
        tickets.sort(key=lambda x: x["last_modified"], reverse=True)

        return {
            "total_tickets": len(tickets),
            "tickets": tickets,
            "bucket_name": BUCKET_NAME,
            "next_page_token": response.get("NextContinuationToken"),
        }
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "Unknown")
        if code == "NoSuchBucket":
            raise HTTPException(status_code=404, detail=f"Bucket '{BUCKET_NAME}' tidak ditemukan")
        raise HTTPException(status_code=500, detail=f"Error saat mengakses S3: {str(e)}")
    except Exception as e:
        logger.error(f"Error in get_all_tickets: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error internal: {str(e)}")

@app.get("/tickets/search")
async def search_tickets(
    q: str = Query(..., min_length=1),
    contains: bool = Query(True),
    page_token: Optional[str] = Query(None),
    max_keys: int = Query(100, ge=1, le=1000),
):
    try:
        s3 = get_s3_client()
        params = {"Bucket": BUCKET_NAME, "MaxKeys": max_keys}
        if not contains:
            params["Prefix"] = f"{S3_PREFIX}{q}"
        if page_token:
            params["ContinuationToken"] = page_token

        resp = s3.list_objects_v2(**params)
        results = []
        if "Contents" in resp:
            for obj in resp["Contents"]:
                key = obj["Key"]
                if not key.endswith(".pdf"):
                    continue
                ticket_id = key.replace(S3_PREFIX, "")[:-4]
                if contains and q.lower() not in ticket_id.lower():
                    continue
                results.append({
                    "ticket_id": ticket_id,
                    "filename": key,
                    "size": obj["Size"],
                    "size_formatted": format_file_size(obj["Size"]),
                    "last_modified": obj["LastModified"].isoformat(),
                    "last_modified_formatted": obj["LastModified"].strftime("%Y-%m-%d %H:%M:%S"),
                    "etag": obj["ETag"].strip('"'),
                    "download_url": f"/api/download/{ticket_id}",
                    "view_url": f"/api/view/{ticket_id}",
                    "presigned_url": f"/api/presigned-url/{ticket_id}",
                })
        results.sort(key=lambda x: x["last_modified"], reverse=True)

        return {
            "query": q,
            "contains": contains,
            "count": len(results),
            "tickets": results,
            "bucket_name": BUCKET_NAME,
            "next_page_token": resp.get("NextContinuationToken"),
        }
    except ClientError as e:
        logger.error(f"Error in search_tickets: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error saat mencari di S3: {str(e)}")
    except Exception as e:
        logger.error(f"Error in search_tickets: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error internal: {str(e)}")

@app.get("/tickets/{ticket_id}")
async def get_ticket_by_id(ticket_id: str):
    filename = _s3_key(ticket_id)
    try:
        s3 = get_s3_client()
        resp = s3.head_object(Bucket=BUCKET_NAME, Key=filename)
        return {
            "ticket_id": ticket_id,
            "filename": filename,
            "size": resp["ContentLength"],
            "size_formatted": format_file_size(resp["ContentLength"]),
            "last_modified": resp["LastModified"].isoformat(),
            "last_modified_formatted": resp["LastModified"].strftime("%Y-%m-%d %H:%M:%S"),
            "etag": resp["ETag"].strip('"'),
            "content_type": resp.get("ContentType", "application/pdf"),
            "download_url": f"/api/download/{ticket_id}",
            "view_url": f"/api/view/{ticket_id}",
            "presigned_url": f"/api/presigned-url/{ticket_id}",
            "metadata": resp.get("Metadata", {}),
        }
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "Unknown")
        if code in ("NoSuchKey", "404"):
            raise HTTPException(status_code=404, detail=f"Tiket '{ticket_id}' tidak ditemukan")
        if code == "NoSuchBucket":
            raise HTTPException(status_code=404, detail=f"Bucket '{BUCKET_NAME}' tidak ditemukan")
        raise HTTPException(status_code=500, detail=f"Error saat mengakses S3: {str(e)}")
    except Exception as e:
        logger.error(f"Error in get_ticket_by_id: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error internal: {str(e)}")

# ==================== VIEW & DOWNLOAD ====================
@app.get("/api/view/{ticket_id}")
async def view_pdf_redirect(ticket_id: str, expires: int = Query(300, ge=60, le=3600)):
    s3 = get_s3_client()
    key = _s3_key(ticket_id)
    _head_or_404(s3, key)
    url = _gen_presigned(s3, key, inline=True, expires=int(expires))
    return RedirectResponse(url=url, status_code=307)

@app.get("/api/view-stream/{ticket_id}")
async def view_pdf_stream(ticket_id: str):
    s3 = get_s3_client()
    key = _s3_key(ticket_id)  # konsisten
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
    except ClientError:
        raise HTTPException(status_code=404, detail="PDF not found")

    headers = {
        "Content-Disposition": f'inline; filename="{os.path.basename(key)}"',
        "Content-Type": "application/pdf",
        "Content-Security-Policy": (
            "frame-ancestors 'self' http://10.158.32.26:3000 http://localhost:3000"
            
        ),
        "Cross-Origin-Resource-Policy": "cross-origin",
        "Accept-Ranges": "bytes",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "no-store",
    }
    return StreamingResponse(obj["Body"].iter_chunks(), media_type="application/pdf", headers=headers)

@app.get("/api/download/{ticket_id}")
async def download_pdf(ticket_id: str):
    key = _s3_key(ticket_id)
    try:
        s3 = get_s3_client()
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=key)
        return StreamingResponse(
            obj["Body"],
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{ticket_id}.pdf"'},
        )
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "Unknown")
        if code in ("NoSuchKey", "404"):
            raise HTTPException(status_code=404, detail=f"File '{key}' tidak ditemukan")
        logger.error(f"Error downloading PDF: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error saat mengakses file: {str(e)}")

@app.get("/api/presigned-url/{ticket_id}")
async def get_presigned_url(
    ticket_id: str, 
    mode: str = Query("inline", regex="^(inline|download)$"),
    expires: int = Query(3600, ge=60, le=86400)
):
    s3 = get_s3_client()
    key = _s3_key(ticket_id)
    _head_or_404(s3, key)
    inline = (mode.lower() == "inline")
    url = _gen_presigned(s3, key, inline=inline, expires=int(expires))
    return JSONResponse({"ticket_id": ticket_id, "mode": mode, "url": url, "expires_in": expires})

# ==================== UPLOAD ====================
@app.post("/upload_file/{ticket_id}")
async def upload_pdf_multipart(ticket_id: str, file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="File harus berformat PDF")
    try:
        content = await file.read()
        if len(content) > MAX_PDF_BYTES:
            raise HTTPException(status_code=400, detail=f"Ukuran file terlalu besar. Maksimal {format_file_size(MAX_PDF_BYTES)}")
        success = save_pdf_to_s3(ticket_id, content)
        if not success:
            raise HTTPException(status_code=500, detail="Gagal upload ke S3")
        return {
            "status": True, "message": "File PDF berhasil diupload",
            "ticket_id": ticket_id, "filename": f"{ticket_id}.pdf",
            "size": len(content), "size_formatted": format_file_size(len(content)),
            "download_url": f"/api/download/{ticket_id}",
            "view_url": f"/api/view/{ticket_id}",
            "presigned_url": f"/api/presigned-url/{ticket_id}",
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading PDF: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error upload: {str(e)}")
    finally:
        await file.close()

@app.post("/upload-pdf/{ticket_id}")
async def upload_pdf_from_path(ticket_id: str, req: FilePathRequest):
    """
    Upload PDF dari file path ke S3, lalu update processed_at.
    File PDF yang ada di /tmp akan DIHAPUS setelah sukses upload.
    """
    file_path = req.file_path

    # Resolve ke /tmp bila path asli belum ada (STT menaruh di /tmp)
    if not os.path.exists(file_path):
        temp_file_path = os.path.join(PDF_TEMP_DIR, os.path.basename(file_path))
        if os.path.exists(temp_file_path):
            file_path = temp_file_path
        else:
            raise HTTPException(status_code=404, detail=f"File {file_path} tidak ditemukan")

    if not file_path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File harus berformat PDF")

    # Read file
    try:
        with open(file_path, "rb") as f:
            content = f.read()
        logger.info(f"Successfully read PDF from: {file_path} ({len(content)} bytes)")
    except Exception as e:
        logger.error(f"Failed to read file: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gagal membaca file: {str(e)}")

    if len(content) > MAX_PDF_BYTES:
        raise HTTPException(status_code=400, detail=f"Ukuran file terlalu besar. Maksimal {format_file_size(MAX_PDF_BYTES)}")

    # Upload ke S3
    try:
        success = save_pdf_to_s3(ticket_id, content)
        if not success:
            raise HTTPException(status_code=500, detail="Gagal upload ke S3")
        logger.info(f"Successfully uploaded PDF to S3: {ticket_id}.pdf")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading to S3: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error upload S3: {str(e)}")

    # Update processed_at di database
    processed_at = None
    try:
        tz = pytz.timezone('Asia/Jakarta')
        processed_at = datetime.now(tz)
        ok, msg = _update_processed_at(ticket_id, processed_at)
        if not ok:
            logger.warning(f"processed_at update warning for {ticket_id}: {msg}")
    except Exception as e:
        logger.error(f"Error updating processed_at in database: {str(e)}", exc_info=True)
        # tidak memblokir respon sukses upload

    # CLEANUP: Hapus file temporary setelah berhasil upload ke S3
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Cleaned up temporary PDF: {file_path}")
    except Exception as e:
        logger.warning(f"Failed to cleanup temp file {file_path}: {str(e)}")

    return {
        "status": True,
        "message": "File PDF berhasil diupload ke S3",
        "ticket_id": ticket_id,
        "filename": f"{ticket_id}.pdf",
        "size": len(content),
        "size_formatted": format_file_size(len(content)),
        "source_path": file_path,
        "download_url": f"/api/download/{ticket_id}",
        "view_url": f"/api/view/{ticket_id}",
        "presigned_url": f"/api/presigned-url/{ticket_id}",
        "processed_at": processed_at.isoformat() if processed_at else None
    }

# ==================== TEXT ====================
@app.post("/text-from-voice/{ticket_id}")
async def save_voice_text(ticket_id: str, payload: VoiceText):
    try:
        success = save_text_to_s3(ticket_id, payload.text)
        if not success:
            raise HTTPException(status_code=500, detail="Gagal menyimpan teks")
        return {"status": True, "message": "Text file berhasil disimpan", "ticket_id": ticket_id, "text_length": len(payload.text)}
    except HTTPException:
        raise
    except ClientError as e:
        logger.error(f"Error saving text: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gagal menyimpan teks: {str(e)}")

@app.get("/text-from-voice/{ticket_id}")
async def get_voice_text(ticket_id: str):
    try:
        text_content = read_text_from_s3(ticket_id)
        if text_content is None:
            raise HTTPException(status_code=404, detail="File teks tidak ditemukan")
        return {"status": True, "ticket_id": ticket_id, "content": text_content, "text_length": len(text_content)}
    except HTTPException:
        raise
    except ClientError as e:
        logger.error(f"Error reading text: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gagal membaca teks: {str(e)}")

# ==================== DELETE ====================
@app.delete("/tickets/{ticket_id}")
async def delete_ticket(ticket_id: str):
    s3 = get_s3_client()
    pdf_key = _s3_key(ticket_id)
    txt_key = f"{S3_PREFIX}{ticket_id}.txt"
    try:
        s3.head_object(Bucket=BUCKET_NAME, Key=pdf_key)
    except ClientError:
        raise HTTPException(status_code=404, detail=f"Tiket '{ticket_id}' tidak ditemukan")

    try:
        s3.delete_object(Bucket=BUCKET_NAME, Key=pdf_key)
        logger.info(f"Deleted PDF: {pdf_key}")
        text_deleted = False
        try:
            s3.delete_object(Bucket=BUCKET_NAME, Key=txt_key)
            text_deleted = True
            logger.info(f"Deleted text file: {txt_key}")
        except ClientError:
            pass
        return {"status": True, "message": f"Tiket {ticket_id} berhasil dihapus", "ticket_id": ticket_id, "pdf_deleted": True, "text_deleted": text_deleted}
    except ClientError as e:
        logger.error(f"Error deleting ticket: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Gagal menghapus: {str(e)}")

# ==================== DEBUG & HEALTH ====================
@app.get("/debug/temp-files")
async def list_temp_pdf_files():
    temp_dir = PDF_TEMP_DIR
    pdf_files = []
    try:
        for file in os.listdir(temp_dir):
            if file.startswith("transcription_") and file.endswith(".pdf"):
                file_path = os.path.join(temp_dir, file)
                try:
                    st = os.stat(file_path)
                    pdf_files.append({
                        "filename": file, "path": file_path,
                        "size": st.st_size, "size_formatted": format_file_size(st.st_size),
                        "created": st.st_ctime
                    })
                except Exception:
                    continue
    except Exception as e:
        logger.error(f"Error listing temp files: {str(e)}", exc_info=True)
    return {"temp_directory": temp_dir, "pdf_count": len(pdf_files), "files": pdf_files}

@app.get("/health")
async def health_check():
    try:
        s3 = get_s3_client()
        s3.head_bucket(Bucket=BUCKET_NAME)
        return {"status": "healthy", "bucket": BUCKET_NAME, "message": "API & S3 OK"}
    except ClientError as e:
        logger.error(f"Health check failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Koneksi ke S3 bermasalah: {str(e)}")

@app.get("/")
async def root():
    return {"name": "S3 Voice to Text TMS API", "version": "1.1.0", "docs": "/docs", "health": "/health"}

# ==================== RUN ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8010, reload=True)
