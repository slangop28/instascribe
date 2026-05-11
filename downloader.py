"""Instagram Reel → 16kHz mono WAV via yt-dlp + ffmpeg."""
from __future__ import annotations

import os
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

DEFAULT_COOKIES_FILE = ROOT / "cookies.txt"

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


def _build_base_opts(out_template: str) -> dict:
    return {
        "outtmpl": out_template,
        "format": "bestaudio/best",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "extractor_args": {"instagram": {"comment_count": ["0"]}},
    }


def _build_strategies(
    browser_name: str | None,
    cookies_path: str | None,
) -> list[tuple[str, dict]]:
    """Ordered list of (label, extra_opts) auth strategies to try."""
    strategies: list[tuple[str, dict]] = []

    if cookies_path and os.path.exists(cookies_path):
        strategies.append((f"cookies file {cookies_path}", {"cookiefile": cookies_path}))
    elif DEFAULT_COOKIES_FILE.exists():
        strategies.append(
            (f"cookies file {DEFAULT_COOKIES_FILE}", {"cookiefile": str(DEFAULT_COOKIES_FILE)})
        )

    preferred = (browser_name or "").strip().lower()
    fallback_order = ["chrome", "edge", "firefox"]
    if preferred and preferred != "none":
        ordered = [preferred] + [b for b in fallback_order if b != preferred]
    else:
        ordered = []

    for b in ordered:
        strategies.append((f"cookies-from-browser {b}", {"cookiesfrombrowser": (b,)}))

    strategies.append(("no auth", {}))
    return strategies


def download_audio(
    url: str,
    browser_name: str = "chrome",
    cookies_path: str | None = None,
) -> DownloadResult:
    url = url.strip()
    if not validate_url(url):
        raise ValueError(
            f"Not a valid Instagram URL. Expected /reel/, /reels/, /p/, or /tv/. Got: {url}"
        )

    job_id = uuid.uuid4().hex[:12]
    job_dir = TEMP / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    raw_template = str(job_dir / "raw.%(ext)s")
    strategies = _build_strategies(browser_name, cookies_path)

    info: dict | None = None
    errors: list[str] = []

    for label, extra in strategies:
        ydl_opts = {**_build_base_opts(raw_template), **extra}
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
            print(f"[downloader] auth strategy succeeded: {label}", flush=True)
            break
        except Exception as e:
            msg = f"{label} → {type(e).__name__}: {str(e).splitlines()[0][:200]}"
            errors.append(msg)
            for f in job_dir.glob("raw.*"):
                try:
                    f.unlink()
                except OSError:
                    pass

    if info is None:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise RuntimeError(
            "All download strategies failed. Instagram requires authentication for this reel.\n"
            "Fixes (try in order):\n"
            "  1. Make sure you are logged in to Instagram in your browser, then re-run.\n"
            "  2. If you use Chrome, fully close it so yt-dlp can read the cookie DB.\n"
            "  3. Or export cookies to C:\\instascribe\\cookies.txt using the 'Get cookies.txt LOCALLY' "
            "browser extension while on instagram.com.\n\n"
            "Attempts:\n  - " + "\n  - ".join(errors)
        )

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
        print("Usage: python downloader.py <instagram_url> [browser_name]")
        sys.exit(1)
    browser = sys.argv[2] if len(sys.argv) > 2 else "chrome"
    out = download_audio(sys.argv[1], browser_name=browser)
    print(out)
