#!/usr/bin/env python3
"""
producer_watch.py
- Memonitor folder WATCH_DIR untuk file .wav baru (watchdog events)
- Melakukan periodic rescan agar file yang terlewat tetap terangkut
- Mengantrekan job ke RabbitMQ (exchange/queue ditangani oleh common.py)
- Anti-duplikasi: membuat sidecar marker "<filename>.queued" saat publish
- Urutan publish: oldest-first jika OLDEST_FIRST=true
"""

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from common import Job, publish_job

# --- Konfigurasi dari .env ---
load_dotenv()
WEBHOOK_CALLBACK_URL = os.getenv(
    "WEBHOOK_CALLBACK_URL",
    "http://10.158.32.26:8000/speech/webhook/callback"  # sesuaikan
)

WATCH_DIR = os.getenv("WATCH_DIR", "/root/audio")

# Ekstensi audio yang dipantau
AUDIO_EXTS = {".wav", ".wave"}

# Periodic scan & ordering
SCAN_INTERVAL = int(os.getenv("SCAN_INTERVAL_SECONDS", "10"))     # detik
PUBLISH_BATCH = int(os.getenv("PUBLISH_BATCH_SIZE", "64"))        # jumlah max per siklus
OLDEST_FIRST = os.getenv("OLDEST_FIRST", "true").lower() == "true"
MARKER_EXT = os.getenv("MARKER_EXT", ".queued")                   # sidecar marker
MAX_INFLIGHT = int(os.getenv("MAX_INFLIGHT", "10"))

# -------------- Utilitas marker & filter --------------

def marker_path(p: Path) -> Path:
    """Path sidecar marker untuk file p."""
    return p.with_name(p.name + MARKER_EXT)

def is_audio(p: Path) -> bool:
    """Apakah file audio target?"""
    return p.is_file() and p.suffix.lower() in AUDIO_EXTS

def is_queued(p: Path) -> bool:
    """Sudah pernah dipublish? (ditandai sidecar)"""
    return marker_path(p).exists()

def mark_queued(p: Path) -> None:
    """Buat sidecar marker; abaikan jika sudah ada."""
    try:
        marker_path(p).touch(exist_ok=False)
    except Exception:
        # kalau gagal/udah ada, biarin aja
        pass

def count_inflight(folder: str) -> int:
    base = Path(folder)
    n = 0
    for root, _, files in os.walk(base):
        for f in files:
            if f.endswith(MARKER_EXT):
                n += 1
    return n

def available_slots(folder: str) -> int:
    # Slot yang tersisa untuk dipublish sekarang
    return max(0, MAX_INFLIGHT - count_inflight(folder))

# -------------- Pemilihan kandidat & batch --------------

def iter_candidates(folder: str):
    """Iterasi file audio yang belum punya marker."""
    base = Path(folder)
    for root, _, files in os.walk(base):
        for f in files:
            p = Path(root) / f
            if is_audio(p) and not is_queued(p):
                yield p

def pick_batch(folder: str, limit: int):
    """Ambil batch kandidat (urut mtime)."""
    files = list(iter_candidates(folder))
    if not files:
        return []
    files.sort(key=lambda x: x.stat().st_mtime, reverse=not OLDEST_FIRST)
    return files[:limit]

# -------------- Event handler --------------

# class AudioHandler(FileSystemEventHandler):
#     def _maybe_publish(self, path: Path):
#         if is_audio(path) and not is_queued(path):
#             print(f"[watcher] New file detected: {path}")
#             publish_job(Job(path=str(path), filename=path.name, webhook_url=WEBHOOK_CALLBACK_URL, original_path=str(path)))
#             mark_queued(path)

#     def on_created(self, event):
#         if event.is_directory:
#             return
#         self._maybe_publish(Path(event.src_path))

#     def on_moved(self, event):
#         if event.is_directory:
#             return
#         self._maybe_publish(Path(event.dest_path))


class AudioHandler(FileSystemEventHandler):
    def _maybe_publish(self, path: Path):
        if is_audio(path) and not is_queued(path):
            if available_slots(WATCH_DIR) <= 0:
                print(f"[watcher] Skip (full in-flight={MAX_INFLIGHT}): {path}")
                return
            print(f"[watcher] New file detected: {path}")
            publish_job(Job(
                path=str(path),
                filename=path.name,
                webhook_url=WEBHOOK_CALLBACK_URL,
                original_path=str(path)
            ))
            mark_queued(path)


# -------------- Bootstrap & periodic scan --------------

# def bootstrap_scan(folder: str):
#     """Publish semua file yang sudah ada saat start (urut mtime)."""
#     batch = pick_batch(folder, limit=10_000)
#     for p in batch:
#         print(f"[watcher] Boot publish: {p}")
#         publish_job(Job(path=str(p), filename=p.name, webhook_url=WEBHOOK_CALLBACK_URL, original_path=str(p)))
#         mark_queued(p)

def bootstrap_scan(folder: str):
    """Publish bertahap saat start, hormati MAX_INFLIGHT & PUBLISH_BATCH."""
    while True:
        slots = available_slots(folder)
        if slots <= 0:
            time.sleep(1)
            continue
        limit = min(PUBLISH_BATCH, slots)
        batch = pick_batch(folder, limit=limit)
        if not batch:
            break
        print(f"[watcher] Boot publish {len(batch)} files (slots={slots})")
        for p in batch:
            publish_job(Job(
                path=str(p),
                filename=p.name,
                webhook_url=WEBHOOK_CALLBACK_URL,
                original_path=str(p)
            ))
            mark_queued(p)
        time.sleep(1)



# def periodic_rescan(folder: str):
#     """Sapu ulang folder tiap SCAN_INTERVAL detik; publish batch."""
#     while True:
#         batch = pick_batch(folder, limit=PUBLISH_BATCH)
#         if batch:
#             print(f"[watcher] Periodic scan found {len(batch)} files → enqueueing")
#         for p in batch:
#             publish_job(Job(path=str(p), filename=p.name, original_path=str(p)))
#             mark_queued(p)
#         time.sleep(SCAN_INTERVAL)

def periodic_rescan(folder: str):
    """Sapu ulang folder tiap interval; publish tapi hormati MAX_INFLIGHT."""
    while True:
        slots = available_slots(folder)
        if slots > 0:
            limit = min(PUBLISH_BATCH, slots)
            batch = pick_batch(folder, limit=limit)
            if batch:
                print(f"[watcher] Periodic publish {len(batch)} files (slots={slots})")
                for p in batch:
                    publish_job(Job(
                        path=str(p),
                        filename=p.name,
                        webhook_url=WEBHOOK_CALLBACK_URL,
                        original_path=str(p)
                    ))
                    mark_queued(p)
        time.sleep(SCAN_INTERVAL)


# -------------- Main --------------

def main():
    # Pastikan folder watch ada
    Path(WATCH_DIR).mkdir(parents=True, exist_ok=True)

    # Publish file yang sudah ada
    bootstrap_scan(WATCH_DIR)

    # Start watchdog observer
    handler = AudioHandler()
    observer = Observer()
    observer.schedule(handler, WATCH_DIR, recursive=False)
    observer.start()

    print(f"[watcher] Watching {WATCH_DIR} for new .wav files… (Ctrl+C to stop)")
    try:
        # Periodic rescan loop (blocking); observer jalan di thread lain
        periodic_rescan(WATCH_DIR)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    main()
