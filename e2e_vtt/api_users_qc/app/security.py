from datetime import datetime, timedelta
from jose import jwt
from .settings import settings

from passlib.context import CryptContext

pwd_context = CryptContext(
    schemes=["bcrypt"],   # hanya bcrypt
    deprecated="auto",
)


def hash_password(pw: str) -> str:
    return pwd_context.hash(pw)

def verify_password(plain: str, hashed: str) -> bool:
    return pwd_context.verify(plain, hashed)

def create_access_token(sub: str, jti: str) -> str:
    now = datetime.utcnow()
    payload = {
        "sub": sub,
        "jti": jti,
        "iat": now,
        "exp": now + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES),
    }
    return jwt.encode(payload, settings.JWT_SECRET, algorithm=settings.JWT_ALG)
