# consumer_worker.py
import json
import os
import time
import signal
import mimetypes
from pathlib import Path
import logging
import requests
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from urllib.parse import urlencode, quote_plus

from common import EXCHANGE_NAME, QUEUE_NAME, ROUTING_KEY, declare_topology, open_connection

load_dotenv(override=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("worker")

STT_URL = os.getenv("STT_URL", "http://localhost:8000/api/v1/speech/stt/save")
WEBHOOK_CALLBACK_URL = os.getenv("WEBHOOK_CALLBACK_URL", "http://localhost:8000/speech/webhook/callback")
POST_READ_TIMEOUT = int(os.getenv("POST_TIMEOUT_SECONDS", "120"))
POST_CONNECT_TIMEOUT = int(os.getenv("POST_CONNECT_TIMEOUT", "5"))
RETRY_MAX = int(os.getenv("RETRY_MAX_ATTEMPTS", "5"))
RETRY_BASE = int(os.getenv("RETRY_BASE_DELAY", "10"))
WAIT_STABLE = int(os.getenv("WAIT_FOR_STABLE_SECONDS", "10"))
PREFETCH = int(os.getenv("PREFETCH", "1"))
VERIFY_TLS = os.getenv("VERIFY_TLS", "true").lower() != "false"

NO_PROXY = {"http": None, "https": None}

class TransientError(Exception):
    pass

def _guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    if mime:
        return mime
    ext = path.suffix.lower()
    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".gsm": "audio/x-gsm",
    }.get(ext, "application/octet-stream")

# def _build_webhook_with_path(base_url: str, original_path: Path) -> str:
#     q = {"original_path": str(original_path)}
#     return f"{base_url}?{urlencode(q, quote_via=quote_plus)}"

@retry(
    reraise=True,
    stop=stop_after_attempt(RETRY_MAX),
    wait=wait_exponential(multiplier=RETRY_BASE, min=RETRY_BASE, max=60),
    retry=retry_if_exception_type((requests.RequestException, TransientError)),
)
def post_audio(path: Path, webhook_url: str | None = None) -> dict:
    # cek stabilitas file
    try:
        size1 = path.stat().st_size
        time.sleep(WAIT_STABLE)
        size2 = path.stat().st_size
    except FileNotFoundError:
        raise TransientError(f"File not found during stability check: {path}")
    if size1 != size2:
        raise TransientError(f"File size still changing for {path} ({size1} -> {size2})")

    mime = _guess_mime(path)
    # with path.open("rb") as f:
    #     files = {"audio_file": (path.name, f, mime)}
    #     data = {"webhook_url": webhook_url} if webhook_url else {}
    #     resp = requests.post(
    #         STT_URL,
    #         files=files,
    #         data=data,   # webhook_url sebagai form field
    #         timeout=(POST_CONNECT_TIMEOUT, POST_READ_TIMEOUT),
    #         proxies=NO_PROXY,
    #         verify=VERIFY_TLS,
    #         headers={"Accept": "application/json"},
    #     )
    with path.open("rb") as f:
        files = {"audio_file": (path.name, f, mime)}
        # ⬇️ tambahkan original_path; STT save endpoint membacanya via Form(...)
        # data = {}
        # if webhook_url:
        #     data["webhook_url"] = webhook_url
        # data["original_path"] = str(path)

        data = {
            "webhook_url": webhook_url,      # WAJIB ADA
            "original_path": str(path),      # WAJIB ADA
            }
        log.info("POST STT_URL=%s webhook_url=%s original_path=%s",
            STT_URL, webhook_url, str(path))

        resp = requests.post(
            STT_URL,
            files=files,
            data=data,
            timeout=(POST_CONNECT_TIMEOUT, POST_READ_TIMEOUT),
            proxies=NO_PROXY,
            verify=VERIFY_TLS,
            headers={"Accept": "application/json"},
        )

    if resp.status_code == 202:
        payload = resp.json()
        job_id = payload.get("job_id")
        if not job_id:
            raise TransientError(f"202 without job_id: {payload}")
        return {"accepted": True, "job_id": job_id, "payload": payload}

    if resp.status_code == 200:
        payload = {}
        try:
            payload = resp.json()
        except Exception:
            pass
        if payload.get("job_id"):
            return {"accepted": True, "job_id": payload["job_id"], "payload": payload}
        return {"done": True, "payload": payload}

    raise TransientError(f"HTTP {resp.status_code}: {resp.text[:400]}")

def ack_safe(ch, delivery_tag) -> bool:
    try:
        ch.basic_ack(delivery_tag=delivery_tag)
        return True
    except Exception as e:
        log.error("ACK failed (channel closed?): %s", e)
        return False

def nack_safe(ch, delivery_tag, requeue=True):
    try:
        ch.basic_nack(delivery_tag=delivery_tag, requeue=requeue)
        return True
    except Exception as e:
        log.error("NACK failed (channel closed?): %s", e)
        return False

_SHOULD_STOP = False
def _handle_stop(signum, frame):
    global _SHOULD_STOP
    log.info("Received signal %s, stopping gracefully...", signum)
    _SHOULD_STOP = True

def on_message(ch, method, properties, body: bytes):
    try:
        payload = json.loads(body.decode())
    except Exception:
        payload = body.decode(errors="ignore")

    try:
        path = Path(payload["path"]) if isinstance(payload, dict) else Path(payload)
        if not path.exists():
            log.error("Missing file: %s; ack & skip", path)
            ack_safe(ch, method.delivery_tag)
            return

        webhook_url = WEBHOOK_CALLBACK_URL

        try:
            result = post_audio(path, webhook_url)

            if result.get("done"):
                log.info("Sync processing completed for %s", path)
                ack_safe(ch, method.delivery_tag)
                return

            if result.get("accepted"):
                job_id = result.get("job_id")
                log.info("Async job %s started for %s, waiting for webhook...", job_id, path)
                if ack_safe(ch, method.delivery_tag):
                    log.info("Message acknowledged for job %s", job_id)
                return

            log.warning("Unknown response pattern: %s", result)
            ack_safe(ch, method.delivery_tag)

        except (requests.RequestException, TransientError) as e:
            log.error("HTTP/transient error: %s. Requeue.", e)
            nack_safe(ch, method.delivery_tag, requeue=True)

        except Exception as e:
            log.error("Unexpected error: %s. Requeue.", e)
            nack_safe(ch, method.delivery_tag, requeue=True)

    except Exception as e:
        log.error("Bad message; ack. Err: %s. Body: %s", e, str(payload)[:200])
        ack_safe(ch, method.delivery_tag)

def main():
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    conn = open_connection()
    ch = conn.channel()
    declare_topology(ch)

    ch.basic_qos(prefetch_count=PREFETCH)
    log.info("Waiting for messages on queue '%s'… (Ctrl+C to stop)", QUEUE_NAME)
    ch.basic_consume(queue=QUEUE_NAME, on_message_callback=on_message, auto_ack=False)

    try:
        while not _SHOULD_STOP:
            ch.connection.process_data_events(time_limit=1)
        log.info("Stop requested. Cancelling consumer…")
        ch.cancel()
    finally:
        try: ch.close()
        except Exception: pass
        try: conn.close()
        except Exception: pass
        log.info("Worker stopped.")

if __name__ == "__main__":
    main()
