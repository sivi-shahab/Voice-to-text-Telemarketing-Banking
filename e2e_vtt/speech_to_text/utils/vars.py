from dotenv import load_dotenv
import os

if os.path.exists(".env"):
    load_dotenv(override=True)

PORT = int(os.getenv("PORT")) if os.getenv("PORT") else 8000
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE")) if os.getenv("MAX_FILE_SIZE") else 50
MODEL_WHISPER = os.getenv("MODEL_WHISPER") if os.getenv("MODEL_WHISPER") else "large-v3"
URL_SAVE_DB = os.getenv("URL_SAVE_DB") if os.getenv("URL_SAVE_DB") else "http://localhost:8010/upload-pdf/TKT123"
