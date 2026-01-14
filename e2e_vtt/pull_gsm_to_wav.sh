#!/usr/bin/env bash
# save as: pull_gsm_to_wav.sh
# usage:
#   ./pull_gsm_to_wav.sh \
#     -k tlmt_sshkey \
#     -h 10.155.32.15 \
#     -u root \
#     -r /home/ecentrix/recording/2025/10/08/20251008134107-201394-8d59405f3d.gsm \
#     -d ~/recording_gsm

set -euo pipefail

# --- defaults (bisa diubah) ---
KEY="tlmt_sshkey"
HOST="10.155.32.15"
USER="root"
REMOTE_PATH=""
DEST_DIR="$HOME/recording_gsm"

# --- parse args ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    -k|--key) KEY="$2"; shift 2 ;;
    -h|--host) HOST="$2"; shift 2 ;;
    -u|--user) USER="$2"; shift 2 ;;
    -r|--remote) REMOTE_PATH="$2"; shift 2 ;;
    -d|--dest) DEST_DIR="$2"; shift 2 ;;
    -y|--yes) YES=1; shift ;;
    *) echo "Argumen tidak dikenal: $1"; exit 1 ;;
  esac
done

if [[ -z "${REMOTE_PATH}" ]]; then
  echo "Error: wajib set -r/--remote ke path file .gsm di server."
  exit 1
fi

mkdir -p "${DEST_DIR}"

# --- nama file lokal hasil copy ---
FILENAME="$(basename "${REMOTE_PATH}")"
if [[ "${FILENAME}" != *.gsm ]]; then
  echo "Peringatan: ekstensi bukan .gsm, tetap diproses."
fi
LOCAL_GSM="${DEST_DIR}/${FILENAME}"

echo "-> Menyalin GSM dari ${USER}@${HOST}:${REMOTE_PATH}"
scp -i "${KEY}" "${USER}@${HOST}:${REMOTE_PATH}" "${LOCAL_GSM}"

# --- tentukan output wav ---
BASENAME_NOEXT="${FILENAME%.*}"
LOCAL_WAV="${DEST_DIR}/${BASENAME_NOEXT}.wav"

# --- pilih konverter: ffmpeg atau sox ---
convert_with_ffmpeg() {
  command -v ffmpeg >/dev/null 2>&1 || return 1
  # 8 kHz, mono: umum untuk telephony
  ffmpeg -y -hide_banner -loglevel error -i "${LOCAL_GSM}" -ar 8000 -ac 1 "${LOCAL_WAV}"
}

convert_with_sox() {
  command -v sox >/dev/null 2>&1 || return 1
  sox "${LOCAL_GSM}" -r 8000 -c 1 "${LOCAL_WAV}"
}

echo "-> Mengonversi ke WAV..."
if convert_with_ffmpeg; then
  echo "✓ Konversi via ffmpeg"
elif convert_with_sox; then
  echo "✓ Konversi via sox"
else
  echo "Error: ffmpeg maupun sox tidak ditemukan. Install salah satu:"
  echo "  sudo apt-get update && sudo apt-get install -y ffmpeg"
  echo "  # atau"
  echo "  sudo apt-get install -y sox libsox-fmt-all"
  exit 2
fi

# --- validasi hasil ---
if [[ -s "${LOCAL_WAV}" ]]; then
  echo "Selesai."
  echo "GSM: ${LOCAL_GSM}"
  echo "WAV: ${LOCAL_WAV}"
else
  echo "Error: file WAV tidak terbentuk atau kosong."
  exit 3
fi
