# InstaScribe — Learnings

Hard-won lessons from building this project. Read this before touching anything — these are the gotchas that already cost time once.

## 1. Python 3.13 + CUDA wheels
cu121 wheels don't exist for Python 3.13. Use **cu124** or **cu126** when installing torch / torchaudio / torchvision. If a `pip install` is resolving cu121 wheels, the version pin is wrong.

## 2. WhisperX on Python 3.13
WhisperX installs cleanly on Python 3.13 via the integrated (PyPI) install path — no need to fall back to 3.11/3.12. Use the pinned versions in `requirements.txt`.

## 3. Instagram downloads & cookies
Public reels: yt-dlp works without auth.
Private / login-walled reels: needs browser cookies.
- **Chrome on this machine**: DPAPI cookie decryption fails (Windows credential store quirk). Don't fight it.
- **Edge**: works reliably. Prefer `--cookies-from-browser edge` over chrome.
- **No-auth path**: fine for any publicly viewable reel.

## 4. HuggingFace tokens — classic, not fine-grained
Fine-grained tokens **do not work** with gated models like `pyannote/speaker-diarization-3.1`, even with "Read access to public gated repos" checked. Use a **classic "Read" token**. Symptom of the wrong token type: 401/403 from `hf_hub_download` despite the token returning 200 on `whoami-v2`.

Related: pyannote-audio 4.x's `speaker-diarization-3.1` internally fetches a PLDA component from `pyannote/speaker-diarization-community-1`. **Three** gated repos must be accepted on huggingface.co with the token's account:
1. `pyannote/speaker-diarization-3.1`
2. `pyannote/segmentation-3.0`
3. `pyannote/speaker-diarization-community-1`

## 5. .env filename trap on Windows
Windows hides file extensions by default. The file must be named exactly `.env` — not `.env.txt`. If `load_dotenv` silently returns no values, check the actual filename in PowerShell with `Get-ChildItem -Force` or `ls -la` in git-bash.

## 6. Gradio 6 API changes
- `show_copy_button=` was removed from several components.
- Theme moved from `gr.Blocks(theme=...)` to `app.launch(theme=...)`.
- If migrating older snippets, expect deprecation surprises around component kwargs.

## 7. Port 7860 conflicts
Gradio defaults to port 7860 and Windows holds it after a non-clean exit. Always kill stray `python.exe` before restarting:
```
taskkill /F /IM python.exe
```
(Or be more surgical with `netstat -ano | findstr :7860` → `taskkill /F /PID <pid>`.)

## 8. load_dotenv ordering
`load_dotenv()` must be called **before** any `os.environ.get("HF_TOKEN", "")` reads. In `app.py` this means: load_dotenv at the top of the file, then `DEFAULT_HF_TOKEN = os.environ.get(...)` below it. Reversing the order silently yields an empty token.

## 9. PowerShell chaining
PowerShell does **not** support `&&` for command chaining (parser error). Use `;` for unconditional chaining, or `if ($?) { ... }` for conditional. `&` is the call operator in PowerShell, not a chainer.

## 10. RTX 4050 (6 GB VRAM) tuning
- Whisper `large-v3` fits comfortably in 6 GB with `float16` and `batch_size=8` max.
- Higher batch sizes OOM. If pushing batch up, drop to `int8_float16` first.
- Always call `unload_models_only()` before loading the diarizer — both models cannot coexist in 6 GB VRAM.
