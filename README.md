# Groova Studio

A local web GUI for running **Ant Group inclusionAI's GroovaMusic Producer** (48 kHz stereo text-to-music) on your own GPU.

> **Licensing Notice**
> - **Groova Studio** (the FastAPI server, web frontend, and launcher in this repository) is licensed under the **[MIT License](LICENSE)**.
> - **No model weights, tokenizer files, or upstream GroovaMusic inference code are included in this repository.**
> - **GroovaMusic** itself is downloaded separately from [`inclusionAI/GroovaMusic`](https://github.com/inclusionAI/GroovaMusic) and is governed by **Ant Group's GroovaMusic Academic Research License** (non-commercial academic research only; commercial use, production deployment, and public hosted services are prohibited). Groova Studio binds strictly to `127.0.0.1` (localhost only).

## Features

- **Master Audio Deck**
  - Procedural vinyl cover art generated deterministically from each track's seed, spinning cleanly inside a recessed turntable plinth
  - Instant server-side NumPy waveform peaks (`GET /api/audio/{filename}/peaks`)
  - Switchable **Waveform**, **64-band Spectrum Analyzer** (with peak-hold caps), and **Stereo Lissajous Phase Scope** via Web Audio API
  - Real L/R stereo VU meters, bass-reactive ambient glow, **A-B loop pins**, **0.75x to 2.0x playback speed**, loop toggle, and click/drag seeking
  - Expandable **Sheet** drawer for **Lyrics**, **ABC Score** (download `.abc`), **Synthesis Recipe**, and persistent per-track listening notes
- **Auto-Detected Hardware Acceleration (`studio/accel.py`)**
  - Automatically picks the fastest available backend with zero changes to upstream `repo/`: **SGLang + FA2** (Linux) → **`torch.compile`** (when Triton is available) → **native PyTorch `torch.cuda.CUDAGraph()`** on the FlowHead DiT (Windows/Linux, zero extra dependencies) → **eager SDPA** fallback
  - Restores `config.dtype` (`bfloat16`, keeping `msvae` in `float32`) if a `safe_open` / `assign=True` Windows patch accidentally left `F32` weights in VRAM — nearly halving VRAM (`~11.8 GB → ~6.2 GB`) and unlocking full Tensor Core speed
  - Enables cached `history_mask`, reused CFG scratch buffers, and TF32 fast math on Ampere+ GPUs (override anytime with `GROOVA_ACCEL=auto|sglang|compile|cudagraph|eager`)
  - Measured on an RTX 3090:
    - **Short 12s clip (~30 prompt tokens):** 40 steps `44.17s → 16.68s` (`2.65×`), 20 steps `31.05s → 9.82s` (`3.16×`, `0.82× RT`)
    - **Full ~5 min song (73 sung lines, long prompt, 40 steps):** `16m 05s` (`3.25× RT`) → `~1.85× RT` steady-state (`~1.7×` faster overall; longer KV cache slows Qwen LM steps relative to short clips)
- **Smart Auto Duration & Full Model Controls**
  - **Auto duration** toggle (on by default) lets GroovaMusic's native stop predictor decide when to finish, with automatic clamping inside the model's `9000` combined context budget (especially handy with ABC score planning enabled)
  - Full access to `seed`, `max_seconds`, `min_seconds`, `inference_timesteps`, `cfg_value`, `cot`, `abc_max_tokens`, `abc_temperature`, `abc_top_p`, `use_cfg_zero_star`, `apg_switch_ratio`, `apg_eta`, `apg_momentum`, and `apg_norm_threshold`
  - One-click **Draft**, **Studio**, **Master**, and **Score CoT** render profiles
- **Live Streaming Preview & Cancel**
  - Incoming 4-second chunks paint onto the waveform canvas in real time
  - **Preview live** audio mid-generation, **Stop and save** partial WAVs, or **Cancel** cleanly
  - Browser tab progress indicator and gentle Web Audio completion chime
- **Composition Tools**
  - Live **Song Arrangement Timeline** parsed from bracketed section tags (click any block to jump to that line)
  - **Prompt Doctor** with inline hints and one-click `Add [outro]` fix
  - Exact **Context Budget Meter** (`style + lyrics + ABC reserve + audio patches / 9000`) via the loaded model tokenizer
  - **Sound Architect** guided prompt builder with multi-select instrumentation, vocal/instrumental toggle, room tone, and **Tap Tempo**
  - Auto-saved drafts in `localStorage`
- **Tape Library**
  - Search and filter (**All**, **Favorites**, **Instrumental**, **ABC Score**)
  - Inline double-click rename, favorites, **A/B compare slots**, **Reuse** exact recipe, **Remix** with fresh seed, and `.wav` / `.txt` / `.abc` exports
- **Keyboard Shortcuts**
  - `Space` play/pause, `Arrow Left / Right` seek ±5s, `L` loop, `Ctrl/Cmd + Enter` generate, `1` / `2` / `3` switch views

## Setup

This UI expects a local copy of [`inclusionAI/GroovaMusic`](https://github.com/inclusionAI/GroovaMusic) and the model weights from [Hugging Face](https://huggingface.co/inclusionAI/GroovaMusic):

```text
groova-studio/
├── repo/        # Clone of https://github.com/inclusionAI/GroovaMusic
├── models/      # Downloaded GroovaMusic weights (groova/ + msvae/)
├── outputs/     # Created automatically for generated WAVs & history.json
├── studio/
├── requirements.txt
└── Start-GroovaStudio.bat
```

1. Clone this repository and place the upstream code and weights:
   ```bash
   git clone https://github.com/krakenunbound/groova-studio.git
   cd groova-studio
   git clone https://github.com/inclusionAI/GroovaMusic.git repo
   ```
   Download the model weights into `models/` following upstream instructions.

2. Create a Python virtual environment and install dependencies from **both** upstream `repo/requirements.txt` (PyTorch CUDA, `transformers`, etc.) and this repo's `requirements.txt`:
   ```bash
   python -m venv .venv
   # Activate .venv, then:
   pip install -r repo/requirements.txt
   pip install -r requirements.txt
   ```
   > **Windows note:** If you encounter an access violation (`0xC0000005`) while memory-mapping the checkpoint, pin `safetensors==0.5.3` and load with `safe_open` + `assign=True`.

3. Start the studio:
   - **Windows:** double-click `Start-GroovaStudio.bat`
   - **Linux/macOS/CLI:** `python studio/server.py`
   - Open `http://127.0.0.1:7860`

### Environment Variables (optional)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROOVA_PORT` | `7860` | Local HTTP port on `127.0.0.1` |
| `GROOVA_REPO_DIR` | `./repo` | Path to your `inclusionAI/GroovaMusic` clone |
| `GROOVA_MODEL_DIR` | `./models` | Path to your downloaded `groova/` + `msvae/` weights |
| `GROOVA_OUTPUTS_DIR` | `./outputs` | Folder where WAV files and `history.json` are stored |
| `HF_HOME` / `HF_HUB_CACHE` | `./.hf-cache` | Keep Hugging Face cache inside the project folder |

## Upstream Resources

- Model & official examples: [`inclusionAI/GroovaMusic`](https://github.com/inclusionAI/GroovaMusic)
- Weights: [`inclusionAI/GroovaMusic` on Hugging Face](https://huggingface.co/inclusionAI/GroovaMusic)
- Note: All preset prompts bundled inside `studio/server.py` are original MIT-licensed examples written for this UI. Check the upstream repo for Ant Group's official demo prompts.

## License

MIT — see [LICENSE](LICENSE).
