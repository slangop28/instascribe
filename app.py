"""InstaScribe — Gradio UI for Instagram Reel transcription."""
from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env", override=True)
except ImportError:
    pass

import gradio as gr
import torch

from downloader import download_audio, cleanup
from transcriber import transcribe, unload_models_only, unload_all as unload_transcriber
from diarizer import diarize, unload as unload_diarizer
from exporter import save_all, to_txt, to_srt

MODEL_CHOICES = ["large-v3", "large-v2", "medium", "small", "base", "tiny"]
BROWSER_CHOICES = ["chrome", "edge", "firefox", "none"]
DEFAULT_HF_TOKEN = os.environ.get("HF_TOKEN", "")


def _gpu_status() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"CUDA: {name} ({vram:.1f} GB VRAM)"
    return "CUDA unavailable — running on CPU (will be slow)"


def process_single(
    url: str,
    model_name: str,
    language: str,
    do_diarize: bool,
    hf_token: str,
    max_speakers: int,
    browser_name: str,
    cookies_file: Any,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> tuple[str, str, str, str | None, str | None, str | None]:
    if not url or not url.strip():
        return "ERROR: No URL provided.", "", "", None, None, None

    cookies_path = None
    if cookies_file is not None:
        cookies_path = cookies_file if isinstance(cookies_file, str) else getattr(cookies_file, "name", None)

    job_id: str | None = None
    try:
        progress(0.05, desc="Downloading reel…")
        meta = download_audio(url, browser_name=browser_name, cookies_path=cookies_path)
        job_id = meta["job_id"]

        progress(0.30, desc=f"Transcribing with {model_name}…")
        lang = language.strip() or None
        result = transcribe(
            meta["audio_path"], model_name=model_name, language=lang, align_words=True
        )

        diarize_warning: str | None = None
        speakers_present = False
        if do_diarize:
            progress(0.65, desc="Freeing transcribe VRAM…")
            unload_models_only()
            progress(0.70, desc="Identifying speakers…")
            result, diarize_warning = diarize(
                result,
                hf_token=hf_token.strip() or DEFAULT_HF_TOKEN,
                max_speakers=int(max_speakers) if max_speakers else None,
            )
            speakers_present = diarize_warning is None
            unload_diarizer()

        progress(0.92, desc="Exporting files…")
        segments = result.get("segments", [])
        paths = save_all(
            segments,
            base_name=f"{meta['job_id']}_{meta['title']}",
            metadata={
                "url": url,
                "title": meta["title"],
                "duration": meta["duration"],
                "language": result.get("language"),
                "model": model_name,
                "diarized": speakers_present,
                "diarize_warning": diarize_warning,
            },
            include_speakers=speakers_present,
        )

        txt_text = to_txt(segments, include_speakers=speakers_present)
        srt_text = to_srt(segments, include_speakers=speakers_present)
        status_bits = [
            f"OK — {meta['title']} ({meta['duration']:.1f}s, "
            f"lang={result.get('language')}, {len(segments)} segments)"
        ]
        if diarize_warning:
            status_bits.append(f"WARN: {diarize_warning}")
        status = "\n\n".join(status_bits)
        progress(1.0, desc="Done")
        return status, txt_text, srt_text, paths["txt"], paths["srt"], paths["json"]  # type: ignore[return-value]

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[process_single] FAILED: {type(e).__name__}: {e}\n{tb}", flush=True)
        return f"ERROR: {e}\n\n{tb}", "", "", None, None, None  # type: ignore[return-value]
    finally:
        if job_id:
            try:
                cleanup(job_id)
            except Exception:
                pass


def process_batch(
    urls_text: str,
    model_name: str,
    language: str,
    do_diarize: bool,
    hf_token: str,
    max_speakers: int,
    browser_name: str,
    cookies_file: Any,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> tuple[str, str]:
    urls = [u.strip() for u in (urls_text or "").splitlines() if u.strip()]
    if not urls:
        return "ERROR: No URLs.", ""

    log_lines: list[str] = []
    combined: list[str] = []
    n = len(urls)
    for i, url in enumerate(urls, 1):
        progress((i - 1) / n, desc=f"[{i}/{n}] {url[:60]}")
        status, txt, _srt, *_ = process_single(
            url, model_name, language, do_diarize, hf_token, max_speakers, browser_name, cookies_file
        )
        log_lines.append(f"[{i}/{n}] {status}")
        combined.append(f"\n=== {url} ===\n{txt}\n")
    progress(1.0, desc="Batch done")
    return "\n".join(log_lines), "\n".join(combined)


def unload_models() -> str:
    unload_transcriber()
    unload_diarizer()
    return f"Models unloaded. {_gpu_status()}"


with gr.Blocks(title="InstaScribe") as app:
    gr.Markdown("# InstaScribe\nInstagram Reel → accurate transcript with speaker labels. 100% local, GPU-accelerated.")
    gr.Markdown(f"**Status:** {_gpu_status()}")

    with gr.Accordion("Settings", open=False):
        with gr.Row():
            model_dd = gr.Dropdown(MODEL_CHOICES, value="large-v3", label="Whisper model")
            lang_tb = gr.Textbox(value="", label="Language (blank = auto)", placeholder="en, hi, es, …")
        with gr.Row():
            diar_cb = gr.Checkbox(value=True, label="Speaker diarization")
            max_spk_num = gr.Number(value=4, label="Max speakers", precision=0)
            browser_dd = gr.Dropdown(
                BROWSER_CHOICES,
                value="chrome",
                label="Browser for cookies",
                info="yt-dlp reads Instagram login from this browser",
            )
        hf_tok_tb = gr.Textbox(
            value=DEFAULT_HF_TOKEN,
            label="HuggingFace token (optional — needed for diarization)",
            placeholder="hf_…",
            type="password",
            info="Or put HF_TOKEN=hf_… in a .env file in the project root.",
        )
        cookies_file_in = gr.File(
            label="Instagram cookies.txt (optional — needed for private reels)",
            file_count="single",
            file_types=[".txt"],
        )

    with gr.Tabs():
        with gr.Tab("Single URL"):
            url_tb = gr.Textbox(label="Instagram Reel URL", placeholder="https://www.instagram.com/reel/...")
            go_btn = gr.Button("Transcribe", variant="primary")
            status_md = gr.Markdown("Idle.")
            with gr.Row():
                txt_out = gr.Textbox(label="Transcript", lines=14)
                srt_out = gr.Textbox(label="SRT subtitles", lines=14)
            with gr.Row():
                txt_file = gr.File(label="Download .txt")
                srt_file = gr.File(label="Download .srt")
                json_file = gr.File(label="Download .json")

            go_btn.click(
                process_single,
                inputs=[url_tb, model_dd, lang_tb, diar_cb, hf_tok_tb, max_spk_num, browser_dd, cookies_file_in],
                outputs=[status_md, txt_out, srt_out, txt_file, srt_file, json_file],
            )

        with gr.Tab("Batch"):
            urls_tb = gr.Textbox(label="URLs (one per line)", lines=8)
            batch_btn = gr.Button("Process All", variant="primary")
            batch_log = gr.Textbox(label="Log", lines=8)
            batch_out = gr.Textbox(label="Combined transcripts", lines=16)
            batch_btn.click(
                process_batch,
                inputs=[urls_tb, model_dd, lang_tb, diar_cb, hf_tok_tb, max_spk_num, browser_dd, cookies_file_in],
                outputs=[batch_log, batch_out],
            )

    with gr.Row():
        unload_btn = gr.Button("Unload Models (free VRAM)")
        unload_status = gr.Markdown("")
        unload_btn.click(unload_models, outputs=unload_status)


if __name__ == "__main__":
    print(f"[STARTUP] HF token loaded: {bool(DEFAULT_HF_TOKEN)} ({len(DEFAULT_HF_TOKEN)} chars)", flush=True)
    app.queue().launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=False,
        theme=gr.themes.Soft(primary_hue="violet"),
    )
