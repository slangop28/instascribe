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
            if "401" in msg or "Gated" in msg or "restricted" in msg.lower():
                raise RuntimeError(
                    f"HuggingFace access denied for '{model_name}'. To fix:\n"
                    f"  1. Verify your HF token at https://huggingface.co/settings/tokens "
                    f"(it must have 'Read access to public gated repos' enabled).\n"
                    f"  2. Accept the license at https://huggingface.co/{model_name}\n"
                    f"  3. Also accept https://huggingface.co/pyannote/segmentation-3.0 "
                    f"(used internally).\n"
                    f"Original error: {msg[:200]}"
                ) from e
            raise
    return _DIAR_PIPELINE[key]


def diarize(
    transcribe_result: dict[str, Any],
    hf_token: str,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
    model_name: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    if not hf_token:
        raise ValueError(
            "HuggingFace token required for diarization. "
            f"Get one at https://huggingface.co/settings/tokens, then accept the license at "
            f"https://huggingface.co/{model_name}"
        )

    audio = transcribe_result.get("audio")
    if audio is None:
        raise ValueError("transcribe_result missing 'audio' field — re-run transcribe()")

    pipeline = _get_pipeline(hf_token, model_name)

    diar_kwargs: dict[str, Any] = {}
    if min_speakers is not None:
        diar_kwargs["min_speakers"] = min_speakers
    if max_speakers is not None:
        diar_kwargs["max_speakers"] = max_speakers

    diarize_segments = pipeline(audio, **diar_kwargs)
    result = whisperx.assign_word_speakers(diarize_segments, transcribe_result)

    for seg in result.get("segments", []):
        if not seg.get("speaker"):
            words = seg.get("words") or []
            speakers = [w.get("speaker") for w in words if w.get("speaker")]
            seg["speaker"] = speakers[0] if speakers else "SPEAKER_00"

    return result


def unload() -> None:
    _DIAR_PIPELINE.clear()
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
