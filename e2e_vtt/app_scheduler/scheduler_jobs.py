#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
APScheduler untuk:
- 20:20 WIB: Job 1 (conda env path /data/api_insert_table)
- 20:30 WIB: Job 2 (conda env process_recordings)
Aturan: Job 2 hanya dieksekusi bila Job 1 sukses di hari yang sama.
"""

import os
import sys
import shlex
import signal
import logging
import subprocess
from datetime import datetime, date, timedelta
from pathlib import Path

try:
    # Python 3.9+
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("Asia/Jakarta")
except Exception:
    import pytz
    TZ = pytz.timezone("Asia/Jakarta")

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from logging.handlers import RotatingFileHandler

# ====== Konfigurasi Utama ======
LOG_DIR = Path("/home/sys-adm/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "aps_jobs.log"

# File penanda sukses Job-1 per hari
STATE_FILE = Path("/home/sys-adm/.job1_success_date")

# Lock file sederhana agar tidak ada eksekusi ganda
LOCK_FILE = Path("/tmp/aps_jobs.lock")

# Command Job-1 (sesuai crontab kamu)
JOB1_CMD = (
    "cd /data/api_insert_table/app && "
    "/home/sys-adm/miniconda3/bin/conda run -p /data/api_insert_table "
    "--no-capture-output python refresh_recording_tms_api.py --source-api http://localhost:8888"
)

# Command Job-2 (sesuai crontab kamu)
JOB2_CMD = (
    "cd /home/sys-adm && "
    "/home/sys-adm/miniconda3/bin/conda run -n process_recordings "
    "--no-capture-output python /home/sys-adm/process_recordings.py"
)

# Retry
RETRIES = 2            # total percobaan = 1 + RETRIES
RETRY_DELAY_SEC = 30   # jeda antar percobaan

# APScheduler settings
MISFIRE_GRACE = 15 * 60  # 15 menit
COALESCE = True          # gabungkan misfire yang menumpuk


# ====== Logging ======
logger = logging.getLogger("aps_jobs")
logger.setLevel(logging.INFO)
handler = RotatingFileHandler(LOG_FILE, maxBytes=5_000_000, backupCount=5)
formatter = logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S%z"
)
handler.setFormatter(formatter)
logger.addHandler(handler)
# juga ke stdout agar terlihat saat manual run
console = logging.StreamHandler(sys.stdout)
console.setFormatter(formatter)
logger.addHandler(console)


# ====== Util ======
def _run_bash(cmd: str) -> int:
    """Jalankan perintah dalam bash -lc, returncode dikembalikan, stdout/stderr dilogkan."""
    logger.info(f"RUN: {cmd}")
    proc = subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        universal_newlines=True,
        env=os.environ.copy(),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        logger.info(line.rstrip("\n"))
    proc.wait()
    logger.info(f"EXIT CODE: {proc.returncode}")
    return proc.returncode


def _write_job1_state_succeeded(dt: date):
    STATE_FILE.write_text(dt.strftime("%Y-%m-%d"), encoding="utf-8")


def _is_job1_succeeded_today(now_dt: datetime) -> bool:
    if not STATE_FILE.exists():
        return False
    try:
        content = STATE_FILE.read_text(encoding="utf-8").strip()
        return content == now_dt.date().strftime("%Y-%m-%d")
    except Exception:
        return False


def _acquire_lock():
    if LOCK_FILE.exists():
        # Jika lock masih fresh (< 24 jam), anggap sedang jalan
        age = datetime.now(TZ).timestamp() - LOCK_FILE.stat().st_mtime
        if age < 24 * 3600:
            raise RuntimeError("Lock file exists, another instance may be running.")
        else:
            # lock basi, hapus
            try:
                LOCK_FILE.unlink()
            except Exception:
                pass
    LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")


def _release_lock():
    try:
        if LOCK_FILE.exists():
            LOCK_FILE.unlink()
    except Exception:
        pass


# ====== Jobs ======
def job1():
    now = datetime.now(TZ)
    logger.info("==== START JOB-1 (20:10) ====")
    # Retry loop
    attempts = 0
    while attempts <= RETRIES:
        rc = _run_bash(JOB1_CMD)
        if rc == 0:
            logger.info("JOB-1 SUCCESS")
            _write_job1_state_succeeded(now.date())
            logger.info("==== END JOB-1 ====")
            return True
        attempts += 1
        if attempts <= RETRIES:
            logger.warning(f"JOB-1 failed (rc={rc}). Retry {attempts}/{RETRIES} in {RETRY_DELAY_SEC}s ...")
            try:
                import time
                time.sleep(RETRY_DELAY_SEC)
            except KeyboardInterrupt:
                break
    logger.error("JOB-1 FAILED after retries.")
    logger.info("==== END JOB-1 ====")
    return False


def job2():
    now = datetime.now(TZ)
    logger.info("==== START JOB-2 (20:15) ====")

    # Pastikan job-1 sukses hari ini
    if not _is_job1_succeeded_today(now):
        logger.warning("SKIP JOB-2: Job-1 belum sukses hari ini. (aturan sequential)")
        logger.info("==== END JOB-2 ====")
        return False

    attempts = 0
    while attempts <= RETRIES:
        rc = _run_bash(JOB2_CMD)
        if rc == 0:
            logger.info("JOB-2 SUCCESS")
            logger.info("==== END JOB-2 ====")
            return True
        attempts += 1
        if attempts <= RETRIES:
            logger.warning(f"JOB-2 failed (rc={rc}). Retry {attempts}/{RETRIES} in {RETRY_DELAY_SEC}s ...")
            try:
                import time
                time.sleep(RETRY_DELAY_SEC)
            except KeyboardInterrupt:
                break
    logger.error("JOB-2 FAILED after retries.")
    logger.info("==== END JOB-2 ====")
    return False


def main():
    # single-instance guard
    try:
        _acquire_lock()
    except RuntimeError as e:
        logger.error(str(e))
        sys.exit(1)

    # Graceful shutdown
    def _graceful_shutdown(signum, frame):
        logger.info(f"Received signal {signum}, shutting down scheduler...")
        _release_lock()
        sys.exit(0)

    signal.signal(signal.SIGINT, _graceful_shutdown)
    signal.signal(signal.SIGTERM, _graceful_shutdown)

    logger.info("Starting APScheduler (timezone Asia/Jakarta) ...")

    sched = BlockingScheduler(timezone=TZ)

    # 20:20 WIB — Job-1
    sched.add_job(
        job1,
        trigger=CronTrigger(hour=21, minute=25),
        id="job1_daily_2010",
        coalesce=COALESCE,
        misfire_grace_time=MISFIRE_GRACE,
        max_instances=1,
        replace_existing=True,
    )

    # 20:30 WIB — Job-2 (akan cek state Job-1 sukses)
    sched.add_job(
        job2,
        trigger=CronTrigger(hour=21, minute=30),
        id="job2_daily_2015",
        coalesce=COALESCE,
        misfire_grace_time=MISFIRE_GRACE,
        max_instances=1,
        replace_existing=True,
    )

    # opsional: jalankan manual sekali untuk test
    # sched.add_job(job1, next_run_time=datetime.now(TZ) + timedelta(seconds=5))
    # sched.add_job(job2, next_run_time=datetime.now(TZ) + timedelta(seconds=15))

    try:
        sched.start()
    finally:
        _release_lock()


if __name__ == "__main__":
    main()
