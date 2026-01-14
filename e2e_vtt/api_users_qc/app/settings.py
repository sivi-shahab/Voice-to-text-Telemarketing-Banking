from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, model_validator

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    JWT_SECRET: str = Field(..., description="HMAC secret for JWT")
    JWT_ALG: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # WAJIB: tidak ada default SQLite
    DATABASE_URL: str = Field(..., description="SQLAlchemy URL, e.g. postgresql+psycopg2://...")

    CORS_ORIGINS: str = ["*"]

    @property
    def cors_origins(self) -> List[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @model_validator(mode="after")
    def _check_db_url(self):
        if not (self.DATABASE_URL.startswith("postgresql://") or
                self.DATABASE_URL.startswith("postgresql+psycopg2://")):
            raise ValueError("DATABASE_URL harus skema postgresql atau postgresql+psycopg2")
        return self

settings = Settings()
