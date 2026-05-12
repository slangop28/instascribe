"""Speaker diarization via WhisperX (pyannote 3.1 under the hood)."""
from __future__ import annotations

import gc
from typing import Any

import torch
import whisperx
import whisperx.diarize as _wxd

_DIAR_PIPELINE: dict[str, Any] = {}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEFAULT_MODEL = "pyannote/speaker-diarization-3.1"


def _get_pipeline(hf_token: str, model_name: str) -> Any:
    key = f"{model_name}:{DEVICE}"
    if key not in _DIAR_PIPELINE:
        try:
            _DIAR_PIPELINE[key] = _wxd.DiarizationPipeline(
                model_name=model_name, token=hf_token, device=DEVICE
            )
        except Exception as e:
            msg = str(e)
            if "401" in msg or "403" in msg or "Gated" in msg or "Forbidden" in msg or "restricted" in msg.lower():
                raise RuntimeError(
                    f"HuggingFace access denied for '{model_name}'. To fix:\n"
                    f"  1. Verify your HF token at https://huggingface.co/settings/tokens "
                    f"(it must have 'Read access to public gated repos' enabled).\n"
                    f"  2. Accept the license at https://huggingface.co/{model_name}\n"
                    f"  3. Also accept https://huggingface.co/pyannote/segmentation-3.0 "
                    f"(used internally).\n"
                    f"  4. Also accept https://huggingface.co/pyannote/speaker-diarization-community-1 "
                    f"(pyannote-audio 4.x pulls a PLDA component from here).\n"
                    f"Original error: {msg[:200]}"
                ) from e
            raise
    return _DIAR_PIPELINE[key]


class DiarizationSkipped(Warning):
    """Raised internally to signal diarization was skipped, with a reason."""


def diarize(
    transcribe_result: dict[str, Any],
    hf_token: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    model_name: str = DEFAULT_MODEL,
    strict: bool = False,
) -> tuple[dict[str, Any], str | None]:
    """Run speaker diarization. Returns (result, warning_or_None).

    On missing/invalid token or any pipeline-load failure, returns the
    transcribe_result unchanged plus a human-readable warning string,
    unless strict=True (then re-raises).
    """
    if not hf_token:
        msg = (
            "Diarization skipped: no HuggingFace token. Get one at "
            "https://huggingface.co/settings/tokens, accept the license at "
            f"https://huggingface.co/{model_name}, then paste it in Settings."
        )
        if strict:
            raise ValueError(msg)
        return transcribe_result, msg

    audio = transcribe_result.get("audio")
    if audio is None:
        msg = "Diarization skipped: transcribe_result missing 'audio'."
        if strict:
            raise ValueError(msg)
        return transcribe_result, msg

    try:
        pipeline = _get_pipeline(hf_token, model_name)
    except Exception as e:
        if strict:
            raise
        return transcribe_result, f"Diarization skipped: {e}"

    diar_kwargs: dict[str, Any] = {}
    if min_speakers is not None:
        diar_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diar_kwargs["max_speakers"] = max_speakers

    try:
        diarize_segments = pipeline(audio, **diar_kwargs)
        result = whisperx.assign_word_speakers(diarize_segments, transcribe_result)
    except Exception as e:
        if strict:
            raise
        return transcribe_result, f"Diarization skipped at runtime: {e}"

    for seg in result.get("segments", []):
        if not seg.get("speaker"):
            words = seg.get("words") or []
            speakers = [w.get("speaker") for w in words if w.get("speaker")]
            seg["speaker"] = speakers[0] if speakers else "SPEAKER_00"

    return result, None


def unload() -> None:
    _DIAR_PIPELINE.clear()
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
