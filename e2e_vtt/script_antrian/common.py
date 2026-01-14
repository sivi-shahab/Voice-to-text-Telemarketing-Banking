# common.py
import json
import os
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlparse

import pika
from pika.adapters.blocking_connection import BlockingChannel
from dotenv import load_dotenv

load_dotenv()

# === Konfigurasi AMQP ===
# Gunakan root vhost (/) -> encoded %2F
DEFAULT_AMQP_URL = "amqp://stt:sttpassword@127.0.0.1:5672/%2F"   # ganti ke /app bila pakai vhost 'app'
AMQP_URL = os.getenv("AMQP_URL", DEFAULT_AMQP_URL)

QUEUE_NAME = os.getenv("QUEUE_NAME", "stt.audio")
EXCHANGE_NAME = os.getenv("EXCHANGE_NAME", "stt")
ROUTING_KEY = os.getenv("ROUTING_KEY", QUEUE_NAME)

# Parameter koneksi yang tahan proses lama
AMQP_HEARTBEAT = int(os.getenv("AMQP_HEARTBEAT", "300"))                 # detik
AMQP_BLOCKED_TIMEOUT = int(os.getenv("AMQP_BLOCKED_TIMEOUT", "600"))
AMQP_CONN_ATTEMPTS = int(os.getenv("AMQP_CONN_ATTEMPTS", "10"))
AMQP_RETRY_DELAY = float(os.getenv("AMQP_RETRY_DELAY", "3.0"))
AMQP_SOCKET_TIMEOUT = int(os.getenv("AMQP_SOCKET_TIMEOUT", "30"))

@dataclass
class Job:
    path: str
    filename: Optional[str] = None
    webhook_url: Optional[str] = None
    original_path: Optional[str] = None

    def to_json(self) -> bytes:
        return json.dumps({
            "path": self.path,
            "filename": self.filename or os.path.basename(self.path),
        }).encode("utf-8")

def _normalize_amqp_url(url: str) -> str:
    """
    Kalau user menulis ...:5672/ (kosong), jadikan eksplisit root vhost '%2F'.
    """
    p = urlparse(url)
    if p.path in ("", "/"):
        # tambahkan '%2F' agar eksplisit root vhost
        return url.rstrip("/") + "/%2F"
    return url

def _params_from_url(url: str) -> pika.ConnectionParameters:
    url = _normalize_amqp_url(url)
    params = pika.URLParameters(url)
    params.heartbeat = AMQP_HEARTBEAT
    params.blocked_connection_timeout = AMQP_BLOCKED_TIMEOUT
    params.connection_attempts = AMQP_CONN_ATTEMPTS
    params.retry_delay = AMQP_RETRY_DELAY
    params.socket_timeout = AMQP_SOCKET_TIMEOUT
    return params

def open_connection() -> pika.BlockingConnection:
    params = _params_from_url(AMQP_URL)
    return pika.BlockingConnection(params)

def declare_topology(channel: BlockingChannel) -> None:
    # durable direct exchange
    channel.exchange_declare(exchange=EXCHANGE_NAME, exchange_type="direct", durable=True)
    # durable queue
    channel.queue_declare(queue=QUEUE_NAME, durable=True)
    # binding
    channel.queue_bind(queue=QUEUE_NAME, exchange=EXCHANGE_NAME, routing_key=ROUTING_KEY)
    # NOTE: prefetch/qos hanya relevan di CONSUMER; jangan set di producer.

def publish_job(job: Job) -> None:
    conn = open_connection()
    try:
        ch = conn.channel()
        declare_topology(ch)
        ch.basic_publish(
            exchange=EXCHANGE_NAME,
            routing_key=ROUTING_KEY,
            body=job.to_json(),
            properties=pika.BasicProperties(
                delivery_mode=2,            # persistent message
                content_type="application/json",
            ),
        )
        print(f"[producer] Published: {job.filename or job.path}")
    finally:
        try:
            conn.close()
        except Exception:
            pass
