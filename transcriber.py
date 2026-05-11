"""WhisperX transcription with word-level timestamps + alignment."""
from __future__ import annotations

import gc
from typing import Any

import torch
import whisperx

_MODEL_CACHE: dict[str, Any] = {}
_ALIGN_CACHE: dict[str, tuple[Any, Any]] = {}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_TYPE = "float16" if DEVICE == "cuda" else "int8"


def _auto_batch_size() -> int:
    if DEVICE != "cuda":
        return 4
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb >= 12:
        return 16
    if vram_gb >= 8:
        return 8
    return 4  # 6 GB cards (RTX 4050) — leaves headroom for alignment + diarization


BATCH_SIZE = _auto_batch_size()


def load_model(model_name: str = "large-v3") -> Any:
    key = f"{model_name}:{DEVICE}:{COMPUTE_TYPE}"
    if key not in _MODEL_CACHE:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        _MODEL_CACHE[key] = whisperx.load_model(
            model_name, DEVICE, compute_type=COMPUTE_TYPE
        )
    return _MODEL_CACHE[key]


def _load_align(language_code: str) -> tuple[Any, Any]:
    if language_code not in _ALIGN_CACHE:
        model_a, metadata = whisperx.load_align_model(
            language_code=language_code, device=DEVICE
        )
        _ALIGN_CACHE[language_code] = (model_a, metadata)
    return _ALIGN_CACHE[language_code]


def transcribe(
    audio_path: str,
    model_name: str = "large-v3",
    language: str | None = None,
    align_words: bool = True,
) -> dict[str, Any]:
    model = load_model(model_name)
    audio = whisperx.load_audio(audio_path)

    transcribe_kwargs: dict[str, Any] = {"batch_size": BATCH_SIZE}
    if language:
        transcribe_kwargs["language"] = language

    result = model.transcribe(audio, **transcribe_kwargs)
    detected_language = result.get("language", language or "en")

    if align_words and result.get("segments"):
        try:
            model_a, metadata = _load_align(detected_language)
            aligned = whisperx.align(
                result["segments"], model_a, metadata, audio, DEVICE,
                return_char_alignments=False,
            )
            result["segments"] = aligned["segments"]
            if "word_segments" in aligned:
                result["word_segments"] = aligned["word_segments"]
        except Exception as e:
            print(f"[transcriber] Word alignment skipped: {e}")

    result["language"] = detected_language
    result["audio"] = audio
    return result


def unload_models_only() -> None:
    """Free ASR + alignment model VRAM, but leave caches re-fillable."""
    for m in list(_MODEL_CACHE.values()):
        inner = getattr(m, "model", None)
        try:
            if inner is not None and hasattr(inner, "unload_model"):
                inner.unload_model()
        except Exception:
            pass
    _MODEL_CACHE.clear()
    _ALIGN_CACHE.clear()
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def unload_all() -> None:
    for m in list(_MODEL_CACHE.values()):
        inner = getattr(m, "model", None)
        try:
            if inner is not None and hasattr(inner, "unload_model"):
                inner.unload_model()
        except Exception:
            pass
    _MODEL_CACHE.clear()
    _ALIGN_CACHE.clear()
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python transcriber.py <wav_path> [model]")
        sys.exit(1)
    model = sys.argv[2] if len(sys.argv) > 2 else "base"
    out = transcribe(sys.argv[1], model_name=model)
    for seg in out["segments"][:5]:
        print(f"[{seg['start']:.2f}-{seg['end']:.2f}] {seg['text']}")
