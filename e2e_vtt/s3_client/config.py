import boto3
from botocore.client import Config
import urllib3

# Supress self-signed / internal CA warnings (karena verify=False)
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==== KONFIG BARU (tetap pakai nama variabel lama agar kompatibel) ====
S3_ENDPOINT   = "https://cdn.bankmega.local:9000"
AWS_ACCESS_KEY = "voicetotextdm"
AWS_SECRET_KEY = "rXzgmtI5qNG7JM6g7kgu0qzLcPRxqDUW3F3Zs1IF"
BUCKET_NAME    = "voice-to-text-dm"
# =====================================================================

def get_s3_client():
    """
    Drop-in replacement:
    - Endpoint pindah ke cdn.bankmega.local:9000 (MinIO/S3-compatible)
    - Creds baru
    - verify=False karena kemungkinan cert internal
    - Tetap return boto3 S3 client seperti sebelumnya
    """
    try:
        client = boto3.client(
            "s3",
            endpoint_url=S3_ENDPOINT,
            aws_access_key_id=AWS_ACCESS_KEY,
            aws_secret_access_key=AWS_SECRET_KEY,
            config=Config(
                signature_version="s3v4",
                s3={
                    "addressing_style": "path",
                    # MinIO tidak butuh payload signing untuk operasi standar
                    "payload_signing_enabled": False,
                },
            ),
            verify=False,  # pakai cert internal/self-signed di jaringan lokal
        )

        # Opsi sanity-check ringan: HEAD bucket (lebih aman daripada list_buckets)
        client.head_bucket(Bucket=BUCKET_NAME)
        print("✅ S3 client ready & bucket reachable")
        return client

    except Exception as e:
        print(f"❌ Error init S3 client: {e} ({type(e)})")
        return None
