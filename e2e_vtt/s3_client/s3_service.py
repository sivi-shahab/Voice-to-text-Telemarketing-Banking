# from fastapi import FastAPI, UploadFile, File, HTTPException
from botocore.exceptions import ClientError
from config import get_s3_client, BUCKET_NAME
import time
import io
import os

os.environ['AWS_S3_DISABLE_CONTENT_MD5_VALIDATION'] = 'true'
os.environ['AWS_S3_ADDRESSING_STYLE'] = 'path'


def save_text_to_s3(tiketid: str, text_content: str):
    """Menyimpan text ke S3"""
    try:
        s3 = get_s3_client()
        s3.put_object(
            Bucket=BUCKET_NAME,
            Key=f"{tiketid}.txt",
            Body=text_content.encode("utf-8"),
            ContentType="text/plain"
        )
        return True
    except Exception as e:
        print(f"✗ Error saving text to S3: {e}")
        return False


def read_text_from_s3(tiketid: str):
    """Membaca text dari S3"""
    s3 = get_s3_client()
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=f"{tiketid}.txt")
        return obj["Body"].read().decode("utf-8")
    except ClientError as e:
        if e.response['Error']['Code'] == "NoSuchKey":
            return None
        raise


def save_pdf_to_s3(ticket_id: str, file_content: bytes):
    """Menyimpan file PDF ke S3 dengan error handling yang robust"""
    try:
        s3 = get_s3_client()
        
        # Pastikan file_content dalam bentuk bytes
        if isinstance(file_content, str):
            file_content = file_content.encode('utf-8')
        
        response = s3.put_object(
            Bucket=BUCKET_NAME,
            Key=f"{ticket_id}.pdf",
            Body=file_content,
            ContentType="application/pdf",
            Metadata={
                'ticket-id': ticket_id,
                'upload-time': str(int(time.time()))
            }
        )
        
        print(f"✓ Successfully uploaded {ticket_id}.pdf (ETag: {response.get('ETag', 'N/A')})")
        return True
        
    except ClientError as e:
        error_code = e.response['Error']['Code']
        error_message = e.response['Error']['Message']
        
        print(f"✗ ClientError uploading {ticket_id}.pdf:")
        print(f"   Code: {error_code}")
        print(f"   Message: {error_message}")
        
        # Handle specific errors
        if error_code == 'XAmzContentSHA256Mismatch':
            print("   Trying alternative upload method...")
            return save_pdf_to_s3_alternative(ticket_id, file_content)
        elif error_code == 'NoSuchBucket':
            print("   Bucket doesn't exist, trying to create...")
            if create_bucket_if_not_exists(BUCKET_NAME):
                return save_pdf_to_s3(ticket_id, file_content)  # Retry
        
        return False
        
    except Exception as e:
        print(f"✗ Unexpected error uploading {ticket_id}.pdf: {e}")
        return False


def save_pdf_to_s3_alternative(ticket_id: str, file_content: bytes):
    """Alternative method menggunakan upload_fileobj"""
    try:
        s3 = get_s3_client()
        
        # Convert bytes ke file-like object
        file_obj = io.BytesIO(file_content)
        
        s3.upload_fileobj(
            file_obj,
            BUCKET_NAME,
            f"{ticket_id}.pdf",
            ExtraArgs={
                'ContentType': 'application/pdf',
                'Metadata': {
                    'ticket-id': ticket_id,
                    'upload-method': 'alternative'
                }
            }
        )
        
        print(f"✓ Successfully uploaded {ticket_id}.pdf using alternative method")
        return True
        
    except Exception as e:
        print(f"✗ Alternative upload failed for {ticket_id}.pdf: {e}")
        return False


def create_bucket_if_not_exists(bucket_name: str):
    """Membuat bucket jika belum ada"""
    try:
        s3 = get_s3_client()
        s3.create_bucket(Bucket=bucket_name)
        print(f"✓ Bucket {bucket_name} created successfully")
        return True
    except ClientError as e:
        error_code = e.response['Error']['Code']
        if error_code == 'BucketAlreadyOwnedByYou':
            print(f"✓ Bucket {bucket_name} already exists")
            return True
        print(f"✗ Failed to create bucket: {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error creating bucket: {e}")
        return False


def read_pdf_from_s3(ticket_id: str):
    """Membaca file PDF dari S3"""
    s3 = get_s3_client()
    try:
        obj = s3.get_object(Bucket=BUCKET_NAME, Key=f"{ticket_id}.pdf")
        return obj["Body"].read()
    except ClientError as e:
        if e.response['Error']['Code'] == "NoSuchKey":
            return None
        raise


def delete_pdf_from_s3(ticket_id: str):
    """Menghapus file PDF dari S3"""
    try:
        s3 = get_s3_client()
        s3.delete_object(Bucket=BUCKET_NAME, Key=f"{ticket_id}.pdf")
        print(f"✓ Successfully deleted {ticket_id}.pdf from S3")
        return True
    except Exception as e:
        print(f"✗ Failed to delete {ticket_id}.pdf: {e}")
        return False


def check_pdf_exists_in_s3(ticket_id: str):
    """Cek apakah PDF exists di S3"""
    try:
        s3 = get_s3_client()
        s3.head_object(Bucket=BUCKET_NAME, Key=f"{ticket_id}.pdf")
        return True
    except ClientError as e:
        if e.response['Error']['Code'] == '404':
            return False
        raise
