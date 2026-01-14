from fastapi import Depends, HTTPException
from fastapi.security import OAuth2PasswordBearer
from jose import jwt, JWTError
from sqlalchemy.orm import Session

from .database import SessionLocal
from .models import User
from .settings import settings

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

# in-memory revoke list (demo)
from datetime import datetime
REVOKED = {}  # jti -> exp(datetime)

def is_revoked(jti: str) -> bool:
    now = datetime.utcnow()
    for k, exp in list(REVOKED.items()):
        if exp <= now:
            REVOKED.pop(k, None)
    return jti in REVOKED

def revoke(jti: str, exp: datetime):
    REVOKED[jti] = exp

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def get_current_user(token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)) -> User:
    exc = HTTPException(status_code=401, detail="Invalid token")
    try:
        payload = jwt.decode(token, settings.JWT_SECRET, algorithms=["HS256"])
        nip = payload.get("sub")
        jti = payload.get("jti")
        exp_ts = payload.get("exp")
        if not nip or not jti or is_revoked(jti):
            raise exc
    except JWTError:
        raise exc
    user = db.query(User).filter(User.nip == nip).first()
    if not user:
        raise exc
    return user
