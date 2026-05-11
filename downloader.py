"""Instagram Reel → 16kHz mono WAV via yt-dlp + ffmpeg."""
from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from pathlib import Path
from typing import TypedDict

import yt_dlp

ROOT = Path(__file__).parent
DOWNLOADS = ROOT / "downloads"
TEMP = ROOT / "temp"
DOWNLOADS.mkdir(exist_ok=True)
TEMP.mkdir(exist_ok=True)

_URL_RE = re.compile(
    r"^https?://(www\.)?instagram\.com/(reel|reels|p|tv)/[A-Za-z0-9_\-]+/?",
    re.IGNORECASE,
)


class DownloadResult(TypedDict):
    audio_path: str
    title: str
    duration: float
    job_id: str


def validate_url(url: str) -> bool:
    return bool(_URL_RE.match(url.strip()))


def download_audio(url: str) -> DownloadResult:
    url = url.strip()
    if not validate_url(url):
        raise ValueError(
            f"Not a valid Instagram URL. Expected /reel/, /reels/, /p/, or /tv/. Got: {url}"
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = TEMP / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    raw_template = str(job_dir / "raw.%(ext)s")
    ydl_opts = {
        "outtmpl": raw_template,
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "extractor_args": {"instagram": {"comment_count": ["0"]}},
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)

    raw_files = list(job_dir.glob("raw.*"))
    if not raw_files:
        raise RuntimeError("yt-dlp finished but no media file was produced")
    raw_path = raw_files[0]

    wav_path = DOWNLOADS / f"{job_id}.wav"
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")

    try:
        raw_path.unlink()
    except OSError:
        pass

    title = info.get("title") or info.get("description") or "instagram_reel"
    title = re.sub(r"\s+", " ", title).strip()[:120]
    duration = float(info.get("duration") or 0.0)

    return {
        "audio_path": str(wav_path),
        "title": title,
        "duration": duration,
        "job_id": job_id,
    }


def cleanup(job_id: str) -> None:
    job_dir = TEMP / job_id
    wav_path = DOWNLOADS / f"{job_id}.wav"
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    if wav_path.exists():
        try:
            wav_path.unlink()
        except OSError:
            pass


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python downloader.py <instagram_url>")
        sys.exit(1)
    out = download_audio(sys.argv[1])
    print(out)
