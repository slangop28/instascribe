"""Export transcript segments to TXT / SRT / JSON."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parent
OUTPUTS = ROOT / "outputs"
OUTPUTS.mkdir(exist_ok=True)


def _fmt_srt_time(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _seg_speaker(seg: dict[str, Any]) -> str | None:
    spk = seg.get("speaker")
    return spk if spk else None


def to_txt(segments: list[dict[str, Any]], include_speakers: bool = True) -> str:
    lines: list[str] = []
    prev_speaker: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        text = " ".join(buf).strip()
        text = re.sub(r"\s+", " ", text)
        if include_speakers and prev_speaker:
            lines.append(f"[{prev_speaker}] {text}")
        else:
            lines.append(text)

    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        spk = _seg_speaker(seg) if include_speakers else None
        if include_speakers and spk != prev_speaker:
            flush()
            buf = [text]
            prev_speaker = spk
        else:
            buf.append(text)
    flush()
    return "\n".join(lines)


def to_srt(segments: list[dict[str, Any]], include_speakers: bool = True) -> str:
    out: list[str] = []
    idx = 1
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start") or 0.0)
        end = float(seg.get("end") or start + 1.0)
        if end <= start:
            end = start + 0.1
        spk = _seg_speaker(seg) if include_speakers else None
        line = f"[{spk}] {text}" if spk else text
        out.append(f"{idx}\n{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}\n{line}\n")
        idx += 1
    return "\n".join(out)


def to_json(
    segments: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> str:
    cleaned_segments: list[dict[str, Any]] = []
    full_parts: list[str] = []
    for seg in segments:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        cleaned = {
            "start": float(seg.get("start") or 0.0),
            "end": float(seg.get("end") or 0.0),
            "text": text,
            "speaker": seg.get("speaker"),
            "words": [
                {
                    "word": w.get("word"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "score": w.get("score"),
                    "speaker": w.get("speaker"),
                }
                for w in (seg.get("words") or [])
                if w.get("word")
            ],
        }
        cleaned_segments.append(cleaned)
        full_parts.append(text)

    payload = {
        "metadata": metadata or {},
        "segments": cleaned_segments,
        "full_text": " ".join(full_parts),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _safe_stem(name: str) -> str:
    name = re.sub(r"[^\w\-\. ]+", "_", name).strip().replace(" ", "_")
    return name[:80] or "transcript"


def save_all(
    segments: list[dict[str, Any]],
    base_name: str,
    metadata: dict[str, Any] | None = None,
    include_speakers: bool = True,
) -> dict[str, str]:
    stem = _safe_stem(base_name)
    txt_path = OUTPUTS / f"{stem}.txt"
    srt_path = OUTPUTS / f"{stem}.srt"
    json_path = OUTPUTS / f"{stem}.json"

    txt_path.write_text(to_txt(segments, include_speakers), encoding="utf-8")
    srt_path.write_text(to_srt(segments, include_speakers), encoding="utf-8")
    json_path.write_text(to_json(segments, metadata), encoding="utf-8")

    return {"txt": str(txt_path), "srt": str(srt_path), "json": str(json_path)}
