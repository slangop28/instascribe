"""Speaker diarization via WhisperX (pyannote under the hood)."""
from __future__ import annotations

import gc
from typing import Any

import torch
import whisperx

_DIAR_PIPELINE: dict[str, Any] = {}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _get_pipeline(hf_token: str) -> Any:
    if "pipeline" not in _DIAR_PIPELINE:
        DiarizationPipeline = (
            getattr(whisperx, "DiarizationPipeline", None)
            or getattr(whisperx.diarize, "DiarizationPipeline", None)
        )
        if DiarizationPipeline is None:
            raise RuntimeError("whisperx.DiarizationPipeline not available")
        _DIAR_PIPELINE["pipeline"] = DiarizationPipeline(
            use_auth_token=hf_token, device=DEVICE
        )
    return _DIAR_PIPELINE["pipeline"]


def diarize(
    transcribe_result: dict[str, Any],
    hf_token: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict[str, Any]:
    if not hf_token:
        raise ValueError(
            "HuggingFace token required for diarization. "
            "Get one at https://huggingface.co/settings/tokens and accept the user agreement at "
            "https://huggingface.co/pyannote/speaker-diarization-3.1"
        )

    audio = transcribe_result.get("audio")
    if audio is None:
        raise ValueError("transcribe_result missing 'audio' field — re-run transcribe()")

    pipeline = _get_pipeline(hf_token)

    diar_kwargs: dict[str, Any] = {}
    if min_speakers is not None:
        diar_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diar_kwargs["max_speakers"] = max_speakers

    diarize_segments = pipeline(audio, **diar_kwargs)
    result = whisperx.assign_word_speakers(diarize_segments, transcribe_result)

    for seg in result.get("segments", []):
        if "speaker" not in seg or not seg["speaker"]:
            words = seg.get("words") or []
            speakers = [w.get("speaker") for w in words if w.get("speaker")]
            seg["speaker"] = speakers[0] if speakers else "SPEAKER_00"

    return result


def unload() -> None:
    _DIAR_PIPELINE.clear()
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
