# Local AI Image Studio

A 100% free, local Python + Streamlit web app for **Windows (NVIDIA CUDA GPU / CPU)** and **macOS Apple Silicon (`M1` / `M2` / `M3` / `M4`)** using **PyTorch Diffusers (CUDA / MPS / CPU)** and **Apple MLX (`mflux` / `mlx-video`)**.

- **No API keys, no subscriptions, no cloud billing.**
- **Features:**
  - Text-to-Image, Image-to-Image remixing (with auto aspect-ratio matching), and Text/Image-to-Video (24fps Wan 2.2 with multi-clip chaining up to 15s & Photo-First keyframe mode).
  - Structured Image & Video Prompt Builders (2,198 curated options), **High Priority** section picker + real `(term:1.3)` CLIP weighting & auto negative prompts, Face Identity lock/diversity, and Body Type framing (`Auto` / `Full Body` / `Half Body`).
  - Live progress bars, Pause/Resume model downloads, batch generation (1–4 images), reproducible seeds, and local galleries under `outputs/images/` and `outputs/videos/`.

## Supported Models

| Platform | Image Models | Video Models |
|---|---|---|
| **Windows / Linux (CUDA GPU or CPU)** | `DreamShaper 8 FP16` (default, runs on 4–6 GB+ VRAM or CPU), `Z-Image Turbo (CUDA / CPU)`, `FLUX.1 Schnell (CUDA / CPU)` | `Wan 2.2 TI2V-5B (CUDA / CPU)` (`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, automatic CPU offload & VAE tiling) |
| **macOS Apple Silicon (MLX + MPS)** | `Z-Image Turbo 4-bit MLX` (default), `DreamShaper 8 FP16`, `FLUX.1 Schnell 4-bit MLX` | `Wan 2.2 TI2V-5B 8-bit MLX` (`Anes1032/Wan2.2-TI2V-5B-mlx-q8`) |

## Setup on Windows (10 / 11)

1. Install **Python 3.10–3.12** from [python.org](https://www.python.org/downloads/windows/) (check **Add Python to PATH**).
2. Double-click **`setup_windows.bat`** (auto-detects your NVIDIA GPU for CUDA PyTorch, or falls back to CPU PyTorch, and installs `requirements-windows.txt`).
3. Double-click **`run_windows.bat`** to open the web studio at `http://localhost:8501`.

Or run manually in PowerShell / Command Prompt:

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.venv\Scripts\python.exe -m streamlit run app.py --browser.gatherUsageStats false
```

## Setup on macOS (Apple Silicon)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --browser.gatherUsageStats false
```

## Run Tests

```bash
# macOS / Linux
.venv/bin/pytest -v

# Windows
.venv\Scripts\pytest.exe -v
```
