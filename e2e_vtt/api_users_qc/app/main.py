from fastapi import FastAPI, HTTPException, Depends, Response, Header,  Path, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from uuid import uuid4
from datetime import datetime
from pydantic import BaseModel
from .settings import settings
from .database import Base, engine, SessionLocal
from .models import User
from .schemas import LoginRequest, TokenResponse, MeResponse, Ticket, TicketList
from .security import verify_password, create_access_token
from .deps import get_db, get_current_user, oauth2_scheme, revoke
from typing import Optional
from sqlalchemy import text
import os


from jose import jwt, JWTError, ExpiredSignatureError


app = FastAPI(title="Auth API (NIP/Password)")

# DB init
Base.metadata.create_all(bind=engine)

# CORS
print("masuk cors")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000/","http://10.158.32.26:3000", "https://dashboard-vctx.bankmega.local/"],               # <— ini kuncinya
    #allow_origins=["*"],
    allow_credentials=True,                            # true jika pakai cookie/session
    allow_methods=["*"],
    allow_headers=["*"],
    # expose_headers=["content-disposition"],            # opsional
    max_age=600,
)
print(app)
print("after cors")

# Seed
from .seed import ensure_seed

class LogoutRequest(BaseModel):
    token: Optional[str] = None  # token opsional via body

def _extract_bearer(authorization: Optional[str]) -> Optional[str]:
    if not authorization:
        return None
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1]
    return None

# @app.on_event("startup")
# def on_startup():
#     db = next(get_db())
#     ensure_seed(db)

@app.on_event("startup")
def on_startup():
    print("[startup] DATABASE_URL:", os.getenv("DATABASE_URL"))
    with SessionLocal() as db:
        ensure_seed(db)

@app.post("/admin/reseed")  # lindungi di prod (auth/IP allowlist)
def admin_reseed():
    with SessionLocal() as db:
        info = ensure_seed(db)
    return {"ok": True, **info}

@app.post("/auth/login", response_model=TokenResponse)
def login(req: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.nip == req.nip).first()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="NIP atau password salah")
    jti = str(uuid4())
    token = create_access_token(sub=user.nip, jti=jti)
    # expires_in yang sama dengan expiry token
    return TokenResponse(access_token=token, expires_in=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60)

# @app.post("/auth/logout")
# def logout(token: str = Depends(oauth2_scheme)):
#     # optional revoke
#     try:
#         payload = jwt.decode(token, settings.JWT_SECRET, algorithms=["HS256"])
#         jti = payload.get("jti")
#         exp = datetime.fromtimestamp(payload["exp"])
#         if jti:
#             revoke(jti, exp)
#     except JWTError:
#         pass
#     return {"message": "Logged out"}

@app.post("/auth/logout")
def logout(
    req: Optional[LogoutRequest] = None,
    authorization: Optional[str] = Header(default=None),
):
    token = _extract_bearer(authorization) or (req.token if req else None)
    if not token:
        raise HTTPException(400, detail="Token tidak ditemukan (kirim via Authorization Bearer atau body.token)")
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=[settings.JWT_ALG])
        jti = payload.get("jti"); exp_ts = payload.get("exp"); sub = payload.get("sub")
        if not jti or not exp_ts:
            raise HTTPException(400, detail="Token tidak valid (tanpa jti/exp)")
        from .deps import revoke  # atau impor di atas
        revoke(jti, datetime.fromtimestamp(exp_ts))
        return {"message": "Logged out", "revoked_jti": jti, "sub": sub, "exp": exp_ts}
    except ExpiredSignatureError:
        return {"message": "Token sudah kedaluwarsa (dianggap logged out)"}
    except JWTError:
        raise HTTPException(400, detail="Token tidak valid")

@app.get("/me", response_model=MeResponse)
def me(current: User = Depends(get_current_user)):
    return MeResponse(nip=current.nip, name=current.name)
    
# -------------------------------------------------
# TICKETS
# -------------------------------------------------
_BASE_SELECT = """
SELECT
  julian_mis_date,
  id,
  tiket_id,
  file_path,
  campaign,
  agent_id,
  status::text AS status,
  created_by,
  created_time,
  a_number,
  context
FROM dashboard.recording_tms_api
"""


@app.get("/tickets/{tiket_id}", response_model=Ticket)
def get_ticket_by_id(
    tiket_id: str = Path(..., description="Exact match kolom tiket_id"),
    db: Session = Depends(get_db),
    # current: User = Depends(get_current_user),
):
    sql = _BASE_SELECT + " WHERE tiket_id = :tiket_id LIMIT 1"
    row = db.execute(text(sql), {"tiket_id": tiket_id}).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Ticket dengan tiket_id '{tiket_id}' tidak ditemukan")
    return Ticket(**row)


@app.get("/tickets", response_model=TicketList)
def search_tickets_by_id(
    id: str = Query(..., description="Substring untuk cari kolom id (case-insensitive)"),
    limit: int = Query(10, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    # current: User = Depends(get_current_user),
):
    params = {"q": f"%{id}%", "limit": limit, "offset": offset}

    sql_items = _BASE_SELECT + """
    WHERE id ILIKE :q
    ORDER BY created_time DESC NULLS LAST
    LIMIT :limit OFFSET :offset
    """
    sql_count = "SELECT COUNT(1) AS cnt FROM dashboard.recording_tms_api WHERE id ILIKE :q"

    items = db.execute(text(sql_items), params).mappings().all()
    total = db.execute(text(sql_count), params).scalar_one()

    return TicketList(
        total=total,
        items=[Ticket(**m) for m in items]
    )
    
@app.get("/tickets/history")
def list_history_tickets(
    page: int = Query(1, ge=1, description="Nomor halaman (1-based)"),
    db: Session = Depends(get_db),
):
    """
    Endpoint untuk tab History Data.
    - Mengembalikan SEMUA data dengan processed_at IS NOT NULL
    - Hanya menggunakan pagination (50 data per halaman)
    - TANPA fitur pencarian
    """
    PAGE_SIZE = 50
    offset = (page - 1) * PAGE_SIZE

    # Hanya tampilkan data yang sudah diproses
    where_clause = "WHERE processed_at IS NOT NULL"
    params = {"limit": PAGE_SIZE, "offset": offset}

    # Query data
    sql_items = _BASE_SELECT + f"""
    {where_clause}
    ORDER BY created_time DESC NULLS LAST
    LIMIT :limit OFFSET :offset
    """

    # Query total
    sql_count = f"SELECT COUNT(1) FROM dashboard.recording_tms_api {where_clause}"

    items = db.execute(text(sql_items), params).mappings().all()
    total = db.execute(text(sql_count), params).scalar_one()
    total_pages = ceil(total / PAGE_SIZE) if total > 0 else 1

    return {
        "total": total,
        "total_pages": total_pages,
        "items": [dict(row) for row in items]
    }


@app.post("/api/refresh")
def trigger_refresh(db: Session = Depends(get_db)):
    """
    Endpoint ini hanya memastikan bahwa:
    - Tidak ada cache di lapisan aplikasi
    - Koneksi DB membaca data terbaru
    - Frontend bisa ambil data fresh setelah ini
    """
    # Opsional: lakukan query ringan untuk pastikan koneksi aktif
    db.execute(text("SELECT 1")).scalar_one()
    
    return {"message": "Refresh selesai. Data terbaru siap diambil."}
    
@app.get("/health")
def health():
    return {"ok": True}
