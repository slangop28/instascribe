# InstaScribe

Instagram Reel → accurate transcript with speaker labels. 100% free, 100% local, GPU-accelerated.

## Features
- Paste a Reel URL → get TXT / SRT / JSON
- Word-level timestamps via WhisperX alignment
- Speaker diarization (pyannote 3.1)
- Single + batch modes
- Model selector: large-v3 (accuracy) → tiny (speed)

## Stack
- WhisperX (faster-whisper + alignment + diarization)
- yt-dlp + ffmpeg
- Gradio UI on localhost:7860

## Setup (already done if you're reading this on the original machine)
```bash
python -m venv venv
source venv/Scripts/activate     # Git Bash on Windows
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install whisperx yt-dlp "gradio>=4.0"
```

## Run
```bash
start.bat
# or
python app.py
```
Then open http://localhost:7860.

## Diarization
Requires a HuggingFace token + accepting the model license at
https://huggingface.co/pyannote/speaker-diarization-3.1.
Paste the token in Settings → HuggingFace token, or set `HF_TOKEN` env var.

## Files
- `app.py` — Gradio UI
- `downloader.py` — yt-dlp + ffmpeg → 16kHz mono WAV
- `transcriber.py` — WhisperX transcription + word alignment
- `diarizer.py` — pyannote speaker diarization
- `exporter.py` — TXT / SRT / JSON writers
- `outputs/` — generated transcripts
