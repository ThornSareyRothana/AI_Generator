# Local AI Image Studio

A 100% free, local Python + Streamlit web app for **Apple Silicon** (`M1` / `M2` / `M3` / `M4`) using **`mflux` (Apple MLX)** and **`diffusers` (Apple Metal MPS)**.

- **No API keys, no subscriptions, no cloud billing.**
- Runs directly on your Mac's Unified Memory / 38-core Metal GPU.
- **Supported Models:**
  - `Z-Image Turbo 4-bit MLX` (`z-image-turbo-4bit`, default — `filipstrand/Z-Image-Turbo-mflux-4bit`, **5.5 GB** one-time download; best photorealism at 1024×1024 in 9 steps)
  - `DreamShaper 8 FP16` (`dreamshaper-8` — fast SD 1.5 with Negative Prompts & CFG, ready immediately if already cached)
  - `FLUX.1 Schnell 4-bit MLX` (`flux-schnell-4bit` — `dhairyashil/FLUX.1-schnell-mflux-4bit`, **9.0 GB** one-time download; 4-step generation)
- **Features:** Text-to-Image, Image-to-Image remixing, live step progress bar, batch generation (1–4 images), reproducible seeds, and a local gallery under `outputs/images/`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run the Web UI

```bash
.venv/bin/streamlit run app.py
```

## Run Tests

```bash
.venv/bin/pytest -v
```
