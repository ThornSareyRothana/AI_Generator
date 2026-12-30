"""Local cross-platform image generation powered by mflux (Apple MLX) and diffusers (CUDA / MPS / CPU)."""

from __future__ import annotations

import atexit
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
import gc
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import platform
import queue
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

from PIL import Image

from download_worker import get_repo_cached_bytes
from prompt_builder import (
    FACE_VARIETY_MODES,
    apply_face_diversity_to_prompt,
    derive_face_seed,
    has_prompt_weights,
    parse_prompt_weights,
    strip_prompt_weights,
)

# Ensure MPS fallback and disable artificial memory ceiling throttling on Apple Unified Memory
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

OUTPUT_IMAGES_DIR = Path("outputs/images")

ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "1:1 Square (1024x1024)": (1024, 1024),
    "1:1 HD (768x768)": (768, 768),
    "1:1 SD1.5 Native (512x512)": (512, 512),
    "3:4 Portrait (768x1024)": (768, 1024),
    "4:3 Landscape (1024x768)": (1024, 768),
    "16:9 Landscape (1280x720)": (1280, 720),
    "9:16 Portrait (720x1280)": (720, 1280),
}

DIFFUSERS_SCHEDULERS: dict[str, str] = {
    "dpmpp_karras": "DPM++ 2M Karras (Balanced, 16-20 steps)",
    "unipc": "UniPC Fast (Fastest, 12-15 steps)",
    "euler_a": "Euler Ancestral (Creative, 18-25 steps)",
}

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "z-image-turbo-4bit": {
        "backend": "mflux",
        "mflux_variant": "z_image_turbo",
        "repo_id": "filipstrand/Z-Image-Turbo-mflux-4bit",
        "prequantized": True,
        "quantize_bits": 4,
        "download_gb": 5.51,
        "label": "Z-Image Turbo 4-bit MLX",
        "description": (
            "Photorealistic 6B DiT model pre-quantized to 4-bit for Apple Silicon MLX "
            "(all 38 GPU cores, native FP16 compute). Crisp 1024x1024 in 9 steps."
        ),
        "default_steps": 9,
        "min_steps": 4,
        "max_steps": 15,
        "default_guidance": None,
        "default_preset": "1:1 Square (1024x1024)",
        "supports_img2img": True,
        "supports_negative_prompt": False,
    },
    "dreamshaper-8": {
        "backend": "diffusers",
        "diffusers_pipeline": "sd15",
        "repo_id": "Lykon/dreamshaper-8",
        "download_gb": 7.66,
        "label": "DreamShaper 8 FP16",
        "description": (
            "Fast SD 1.5 photorealistic & artistic model running FP16 on CUDA / Apple MPS GPUs "
            "(or CPU fallback). Supports Negative Prompts, CFG & weighted prompts."
        ),
        "default_steps": 18,
        "min_steps": 8,
        "max_steps": 50,
        "default_guidance": 7.5,
        "default_preset": "1:1 SD1.5 Native (512x512)",
        "supports_img2img": True,
        "supports_negative_prompt": True,
        "supports_scheduler_switch": True,
    },
    "flux-schnell-4bit": {
        "backend": "mflux",
        "mflux_variant": "flux_schnell",
        "repo_id": "dhairyashil/FLUX.1-schnell-mflux-4bit",
        "prequantized": True,
        "quantize_bits": 4,
        "download_gb": 8.96,
        "label": "FLUX.1 Schnell 4-bit MLX",
        "description": (
            "Black Forest Labs 12B FLUX.1 Schnell pre-quantized to 4-bit for Apple MLX. "
            "Fast 4-step generation."
        ),
        "default_steps": 4,
        "min_steps": 1,
        "max_steps": 8,
        "default_guidance": None,
        "default_preset": "1:1 Square (1024x1024)",
        "supports_img2img": True,
        "supports_negative_prompt": False,
    },
    "z-image-turbo-diffusers": {
        "backend": "diffusers",
        "diffusers_pipeline": "z_image",
        "repo_id": "Tongyi-MAI/Z-Image-Turbo",
        "download_gb": 12.3,
        "label": "Z-Image Turbo (CUDA / CPU)",
        "description": (
            "Photorealistic 6B DiT model via PyTorch Diffusers (BF16 on NVIDIA CUDA GPUs with "
            "automatic CPU offload, or CPU fallback). Crisp 1024x1024 in 9 steps."
        ),
        "default_steps": 9,
        "min_steps": 4,
        "max_steps": 15,
        "default_guidance": 0.0,
        "default_preset": "1:1 Square (1024x1024)",
        "supports_img2img": True,
        "supports_negative_prompt": False,
        "supports_scheduler_switch": False,
    },
    "flux-schnell-diffusers": {
        "backend": "diffusers",
        "diffusers_pipeline": "flux",
        "repo_id": "black-forest-labs/FLUX.1-schnell",
        "download_gb": 23.8,
        "label": "FLUX.1 Schnell (CUDA / CPU)",
        "description": (
            "Black Forest Labs 12B FLUX.1 Schnell via PyTorch Diffusers (BF16 on NVIDIA CUDA GPUs "
            "with automatic CPU offload). Fast 4-step generation."
        ),
        "default_steps": 4,
        "min_steps": 1,
        "max_steps": 8,
        "default_guidance": 0.0,
        "default_preset": "1:1 Square (1024x1024)",
        "supports_img2img": True,
        "supports_negative_prompt": False,
        "supports_scheduler_switch": False,
    },
}


def is_apple_silicon() -> bool:
    """Returns True on macOS Apple Silicon (arm64)."""
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def is_mlx_supported() -> bool:
    """Returns True when running on Apple Silicon with mlx & mflux installed."""
    return (
        is_apple_silicon()
        and importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mflux") is not None
    )


def is_mlx_video_supported() -> bool:
    """Returns True when running on Apple Silicon with mlx & mlx_video installed."""
    return (
        is_apple_silicon()
        and importlib.util.find_spec("mlx") is not None
        and importlib.util.find_spec("mlx_video") is not None
    )


def get_available_model_keys() -> list[str]:
    """Returns image model keys supported on the current OS / accelerator."""
    if is_mlx_supported():
        return ["z-image-turbo-4bit", "dreamshaper-8", "flux-schnell-4bit"]
    return ["dreamshaper-8", "z-image-turbo-diffusers", "flux-schnell-diffusers"]


def get_photo_first_keyframe_model_key() -> str:
    """Returns the best Stage-1 keyframe image model key for the current platform."""
    if is_mlx_supported():
        return "z-image-turbo-4bit"
    if is_model_cached("z-image-turbo-diffusers"):
        return "z-image-turbo-diffusers"
    if is_model_cached("dreamshaper-8"):
        return "dreamshaper-8"
    return "z-image-turbo-diffusers"


def detect_torch_device() -> str:
    """Detects the best available PyTorch device ('cuda', 'mps', or 'cpu')."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


_HARDWARE_PROFILE_CACHE: dict[str, Any] | None = None


def _detect_static_hardware() -> dict[str, Any]:
    global _HARDWARE_PROFILE_CACHE
    if _HARDWARE_PROFILE_CACHE is not None:
        return dict(_HARDWARE_PROFILE_CACHE)

    os_name = (
        "macos"
        if sys.platform == "darwin"
        else ("windows" if sys.platform.startswith("win") else "linux")
    )
    mlx_ok = is_mlx_supported()
    cuda_ok = False
    mps_ok = False
    gpu_name: str | None = None
    vram_total_gb: float | None = None

    try:
        import torch

        if torch.cuda.is_available():
            cuda_ok = True
            gpu_name = str(torch.cuda.get_device_name(0))
            props = torch.cuda.get_device_properties(0)
            vram_total_gb = round(float(props.total_memory) / (1024**3), 1)
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_ok = True
    except Exception:
        pass

    if os_name == "macos" and (mlx_ok or mps_ok):
        chip = "APPLE SILICON"
        try:
            proc = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                chip = proc.stdout.strip().upper()
        except Exception:
            pass
        device_label = f"{chip} · METAL GPU"
        accelerator = "mlx" if mlx_ok else "mps"
        memory_label = "Unified Memory"
    elif cuda_ok:
        vram_part = f" · {vram_total_gb:.0f} GB VRAM" if vram_total_gb else ""
        device_label = f"{(gpu_name or 'NVIDIA GPU').upper()}{vram_part}"
        accelerator = "cuda"
        memory_label = "System RAM"
    else:
        os_tag = {"windows": "WINDOWS", "linux": "LINUX", "macos": "MACOS"}[os_name]
        device_label = f"{os_tag} CPU · PYTORCH"
        accelerator = "cpu"
        memory_label = "System RAM"

    profile = {
        "os": os_name,
        "accelerator": accelerator,
        "device_label": device_label,
        "gpu_name": gpu_name,
        "vram_total_gb": vram_total_gb,
        "memory_label": memory_label,
        "mlx_available": mlx_ok,
        "cuda_available": cuda_ok,
        "mps_available": mps_ok,
    }
    _HARDWARE_PROFILE_CACHE = profile
    return dict(profile)


def get_hardware_profile() -> dict[str, Any]:
    """Returns detected OS, GPU/accelerator label, and capabilities."""
    return _detect_static_hardware()


def get_engine_label(model_key: str) -> str:
    """Returns a concise accelerator/precision label for UI badges and captions."""
    spec = MODEL_SPECS.get(model_key) or {}
    if spec.get("backend") == "mflux":
        bits = spec.get("quantize_bits")
        return f"{bits}-bit MLX (Native FP16)" if bits else "Apple MLX"

    hw = get_hardware_profile()
    pipe_kind = spec.get("diffusers_pipeline", "sd15")
    if hw["cuda_available"]:
        prec = "BF16" if pipe_kind in {"z_image", "flux"} else "FP16"
        return f"{prec} CUDA (Diffusers)"
    if hw["mps_available"]:
        return "FP16 MPS"
    return "FP32 CPU (Diffusers)"

QUANTIZE_OPTIONS: list[int] = [4, 8]
QUANTIZE_LABELS: dict[int, str] = {
    4: "4-bit (Faster, Less RAM)",
    8: "8-bit (Higher Quality)",
}

MIN_DIMENSION = 256
MAX_DIMENSION = 2048
MAX_BATCH_SIZE = 4

_MODEL_CACHE: dict[str, Any] = {
    "key": None,
    "model": None,
}

_MLX_EXECUTOR_LOCK = threading.Lock()
_MLX_EXECUTOR: ThreadPoolExecutor | None = None
_MLX_THREAD_ID: int | None = None


def _get_mlx_executor() -> ThreadPoolExecutor:
    """Returns the single persistent worker thread used for all MLX model ops."""
    global _MLX_EXECUTOR
    with _MLX_EXECUTOR_LOCK:
        if _MLX_EXECUTOR is None:
            _MLX_EXECUTOR = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="mlx-worker",
            )
        return _MLX_EXECUTOR


def _shutdown_mlx_executor() -> None:
    """Shuts down the persistent MLX worker thread at process exit."""
    global _MLX_EXECUTOR, _MLX_THREAD_ID
    with _MLX_EXECUTOR_LOCK:
        executor = _MLX_EXECUTOR
        _MLX_EXECUTOR = None
        _MLX_THREAD_ID = None
    if executor is not None:
        executor.shutdown(wait=False)


atexit.register(_shutdown_mlx_executor)


def _run_on_mlx_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Runs fn on the dedicated persistent MLX worker thread (re-entrant safe)."""
    if threading.get_ident() == _MLX_THREAD_ID:
        return fn(*args, **kwargs)

    def _wrapped() -> Any:
        global _MLX_THREAD_ID
        _MLX_THREAD_ID = threading.get_ident()
        return fn(*args, **kwargs)

    return _get_mlx_executor().submit(_wrapped).result()


def to_mflux_image_strength(transformation_strength: float) -> float:
    """Maps UI/diffusers transformation strength (higher=more change) to mflux init strength."""
    return max(0.0, min(0.99, round(1.0 - float(transformation_strength), 4)))


@dataclass(slots=True)
class DownloadProgress:
    """Snapshot of an ongoing or completed Hugging Face model download."""

    downloaded_bytes: int
    total_bytes: int
    percent: float
    speed_mb_s: float
    eta_seconds: float | None
    files_done: int
    files_total: int
    status: str


@dataclass(slots=True)
class DownloadJobStatus:
    """Persistent download state tracked across Streamlit reruns and tab switches."""

    model_key: str
    status: str  # "idle" | "downloading" | "paused" | "completed" | "error"
    progress: DownloadProgress
    error: str | None = None


@dataclass(slots=True)
class LocalImageResult:
    """Result returned by local image generation."""

    path: Path
    image_bytes: bytes
    seed: int
    width: int
    height: int
    steps: int
    model_key: str
    quantize: int | None
    elapsed_seconds: float
    images: list[tuple[Path, bytes]] = field(default_factory=list)
    face_seeds: list[int] = field(default_factory=list)
    prompts_used: list[str] = field(default_factory=list)


def slugify(text: str, max_len: int = 40) -> str:
    """Converts prompt text into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (cleaned[:max_len].strip("_")) or "image"


def resolve_seed(seed: int | None) -> int:
    """Returns a non-negative integer seed, generating a random 31-bit seed if None."""
    if seed is None:
        return random.randint(0, 2**31 - 1)
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer (got {seed}).")
    return seed


def derive_batch_seed(base_seed: int, batch_index: int) -> int:
    """Derives an uncorrelated deterministic 31-bit noise seed for batch item `batch_index`."""
    if batch_index <= 0:
        return int(base_seed)
    payload = f"batch-seed-v1:{int(base_seed)}:{int(batch_index)}".encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    val = int.from_bytes(digest, "big") % (2**31 - 1)
    return val if val > 0 else 1


def compute_aspect_matched_dimensions(
    image_bytes: bytes,
    target_pixels: int = 1_048_576,
) -> tuple[int, int]:
    """Computes 16px-snapped output dimensions matching an uploaded photo's aspect ratio."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        orig_w, orig_h = im.size
    if orig_w <= 0 or orig_h <= 0:
        return 1024, 1024

    target_area = max(MIN_DIMENSION * MIN_DIMENSION, int(target_pixels))
    scale = math.sqrt(target_area / float(orig_w * orig_h))
    raw_w = orig_w * scale
    raw_h = orig_h * scale

    max_side = max(raw_w, raw_h)
    if max_side > MAX_DIMENSION:
        shrink = MAX_DIMENSION / max_side
        raw_w *= shrink
        raw_h *= shrink

    min_side = min(raw_w, raw_h)
    if min_side < MIN_DIMENSION:
        grow = MIN_DIMENSION / min_side
        raw_w = min(MAX_DIMENSION, raw_w * grow)
        raw_h = min(MAX_DIMENSION, raw_h * grow)

    snapped_w = max(MIN_DIMENSION, min(MAX_DIMENSION, int(round(raw_w / 16.0) * 16)))
    snapped_h = max(MIN_DIMENSION, min(MAX_DIMENSION, int(round(raw_h / 16.0) * 16)))
    return snapped_w, snapped_h


def validate_dimensions(width: int, height: int) -> tuple[int, int]:
    """Validates and snaps width/height to multiples of 16 within [256, 2048]."""
    for name, value in (("Width", width), ("Height", height)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer (got {value}).")
        if value < MIN_DIMENSION or value > MAX_DIMENSION:
            raise ValueError(
                f"{name} must be between {MIN_DIMENSION} and {MAX_DIMENSION} (got {value})."
            )

    snapped_w = max(MIN_DIMENSION, min(MAX_DIMENSION, round(width / 16) * 16))
    snapped_h = max(MIN_DIMENSION, min(MAX_DIMENSION, round(height / 16) * 16))
    return int(snapped_w), int(snapped_h)


def is_model_cached(model_key: str, cache_dir: Path | None = None) -> bool:
    """Checks locally whether a Hugging Face snapshot for model_key is 100% complete."""
    spec = MODEL_SPECS.get(model_key)
    if not spec:
        return False

    repo_id = spec.get("repo_id")
    if not repo_id or "/" not in repo_id:
        return False

    if cache_dir is None:
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo_id, local_files_only=True)
            return True
        except Exception:
            return False

    model_dir = cache_dir / f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return False

    incomplete_files = (
        list((model_dir / "blobs").glob("*.incomplete"))
        if (model_dir / "blobs").is_dir()
        else []
    )
    if incomplete_files:
        return False

    for snap in snapshots_dir.iterdir():
        if not snap.is_dir():
            continue
        has_weights = any(snap.rglob("*.safetensors"))
        has_manifest = (snap / "model_index.json").exists() or (snap / "config.json").exists()
        if has_weights or has_manifest:
            return True
    return False


def _get_repo_total_bytes(repo_id: str, fallback_gb: float) -> int:
    """Fetches exact repository byte size from Hugging Face Hub with fallback."""
    fallback = max(1, int(fallback_gb * (1024**3)))
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, files_metadata=True)
        total = sum((getattr(s, "size", 0) or 0) for s in (info.siblings or []))
        return int(total) if total > 0 else fallback
    except Exception:
        return fallback


class _DownloadTracker:
    """Thread-safe aggregator for huggingface_hub / hf-xet progress bars."""

    def __init__(self, total_bytes: int) -> None:
        self._lock = threading.Lock()
        self._next_id = 0
        self._base_total = max(1, int(total_bytes))
        self._bars: dict[int, tuple[str, int, int]] = {}
        self._samples: deque[tuple[float, int]] = deque(maxlen=40)

    def next_bar_id(self) -> int:
        with self._lock:
            bar_id = self._next_id
            self._next_id += 1
            return bar_id

    @staticmethod
    def classify_bar(desc: str, unit: str | None, unit_scale: bool) -> str:
        lower = (desc or "").lower()
        if "fetching" in lower:
            return "files"
        if "reconstruct" in lower:
            return "reconstruct"
        if unit == "B" or unit_scale or "download" in lower or "bytes" in lower:
            return "download"
        return "other"

    def update_bar(self, bar_id: int, role: str, current: int, total: int) -> None:
        with self._lock:
            self._bars[bar_id] = (role, max(0, int(current)), max(0, int(total)))

    def snapshot(self, status: str = "Downloading") -> DownloadProgress:
        now = time.monotonic()
        with self._lock:
            download_cur = 0
            download_tot = 0
            reconstruct_cur = 0
            reconstruct_tot = 0
            files_done = 0
            files_total = 0

            for role, cur, tot in self._bars.values():
                if role == "download":
                    download_cur += cur
                    download_tot += tot
                elif role == "reconstruct":
                    reconstruct_cur += cur
                    reconstruct_tot += tot
                elif role == "files":
                    files_done += cur
                    files_total += tot

            total_bytes = max(self._base_total, download_tot, reconstruct_tot)
            downloaded = min(total_bytes, max(download_cur, reconstruct_cur))

            self._samples.append((now, downloaded))
            while len(self._samples) > 2 and (now - self._samples[0][0]) > 3.0:
                self._samples.popleft()

            speed_bps = 0.0
            if len(self._samples) >= 2:
                t0, b0 = self._samples[0]
                dt = now - t0
                if dt > 0.05 and downloaded >= b0:
                    speed_bps = (downloaded - b0) / dt

            percent = (
                min(100.0, (downloaded / total_bytes) * 100.0) if total_bytes > 0 else 0.0
            )
            speed_mb_s = speed_bps / (1024 * 1024)
            eta = (
                (total_bytes - downloaded) / speed_bps
                if speed_bps > 1024 and downloaded < total_bytes
                else None
            )

            return DownloadProgress(
                downloaded_bytes=downloaded,
                total_bytes=total_bytes,
                percent=percent,
                speed_mb_s=speed_mb_s,
                eta_seconds=eta,
                files_done=files_done,
                files_total=files_total,
                status=status,
            )


def _make_tracker_tqdm(tracker: _DownloadTracker):
    """Creates a huggingface_hub.utils.tqdm subclass wired to _DownloadTracker."""
    from huggingface_hub.utils import tqdm as hf_tqdm

    class _TrackerTqdm(hf_tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._tracker_id = tracker.next_bar_id()
            desc = str(kwargs.get("desc") or "")
            unit = kwargs.get("unit")
            unit_scale = bool(kwargs.get("unit_scale", False))
            self._tracker_role = tracker.classify_bar(desc, unit, unit_scale)
            self._tracked_n = int(kwargs.get("initial") or 0)
            super().__init__(*args, **kwargs)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )

        def update(self, n: float | None = 1) -> bool | None:
            if n is not None:
                self._tracked_n += int(n)
            res = super().update(n)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )
            return res

        def reset(self, total: float | None = None) -> None:
            self._tracked_n = 0
            res = super().reset(total=total)
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                int(getattr(self, "n", 0) or 0),
                int(getattr(self, "total", 0) or 0),
            )
            return res

        def close(self) -> None:
            tracker.update_bar(
                self._tracker_id,
                self._tracker_role,
                max(self._tracked_n, int(getattr(self, "n", 0) or 0)),
                int(getattr(self, "total", 0) or 0),
            )
            return super().close()

    return _TrackerTqdm


def ensure_model_downloaded(
    model_key: str,
    progress_callback: Callable[[DownloadProgress], None] | None = None,
    poll_interval: float = 0.25,
) -> Path | None:
    """Downloads a Hugging Face model snapshot synchronously with live percentage progress."""
    if model_key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_key!r}. Valid options: {list(MODEL_SPECS.keys())}"
        )

    spec = MODEL_SPECS[model_key]
    repo_id = spec["repo_id"]
    total_bytes = _get_repo_total_bytes(repo_id, float(spec.get("download_gb", 5.5)))

    if is_model_cached(model_key):
        if progress_callback is not None:
            progress_callback(
                DownloadProgress(
                    downloaded_bytes=total_bytes,
                    total_bytes=total_bytes,
                    percent=100.0,
                    speed_mb_s=0.0,
                    eta_seconds=0.0,
                    files_done=0,
                    files_total=0,
                    status="Cached",
                )
            )
        return None

    from huggingface_hub import snapshot_download

    tracker = _DownloadTracker(total_bytes=total_bytes)
    tqdm_cls = _make_tracker_tqdm(tracker)

    result_holder: dict[str, Any] = {"path": None, "error": None}

    def _worker() -> None:
        try:
            result_holder["path"] = snapshot_download(
                repo_id=repo_id,
                tqdm_class=tqdm_cls,
            )
        except Exception as exc:
            result_holder["error"] = exc

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    while worker.is_alive():
        if progress_callback is not None:
            progress_callback(tracker.snapshot(status="Downloading"))
        worker.join(timeout=poll_interval)

    if result_holder["error"] is not None:
        raise result_holder["error"]

    if progress_callback is not None:
        final_snap = tracker.snapshot(status="Complete")
        progress_callback(
            DownloadProgress(
                downloaded_bytes=final_snap.total_bytes,
                total_bytes=final_snap.total_bytes,
                percent=100.0,
                speed_mb_s=final_snap.speed_mb_s,
                eta_seconds=0.0,
                files_done=final_snap.files_total or final_snap.files_done,
                files_total=final_snap.files_total,
                status="Complete",
            )
        )

    return Path(result_holder["path"]) if result_holder["path"] else None


class DownloadManager:
    """Process-wide manager for resumable, pauseable background Hugging Face downloads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadJobStatus] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}

    def _specs(self) -> dict[str, dict[str, Any]]:
        return MODEL_SPECS

    def _is_cached(self, model_key: str) -> bool:
        return is_model_cached(model_key)

    def _initial_progress(self, model_key: str, status_label: str = "Idle") -> DownloadProgress:
        spec = self._specs()[model_key]
        repo_id = spec["repo_id"]
        total_bytes = max(1, int(float(spec.get("download_gb", 5.5)) * (1024**3)))
        cached_bytes = min(total_bytes, get_repo_cached_bytes(repo_id))
        percent = (
            min(99.9, (cached_bytes / total_bytes) * 100.0) if cached_bytes > 0 else 0.0
        )
        return DownloadProgress(
            downloaded_bytes=cached_bytes,
            total_bytes=total_bytes,
            percent=round(percent, 2),
            speed_mb_s=0.0,
            eta_seconds=None,
            files_done=0,
            files_total=0,
            status=status_label,
        )

    @staticmethod
    def _clone_status(job: DownloadJobStatus) -> DownloadJobStatus:
        p = job.progress
        return DownloadJobStatus(
            model_key=job.model_key,
            status=job.status,
            error=job.error,
            progress=DownloadProgress(
                downloaded_bytes=p.downloaded_bytes,
                total_bytes=p.total_bytes,
                percent=p.percent,
                speed_mb_s=p.speed_mb_s,
                eta_seconds=p.eta_seconds,
                files_done=p.files_done,
                files_total=p.files_total,
                status=p.status,
            ),
        )

    def _read_worker_output(
        self,
        model_key: str,
        proc: subprocess.Popen[str],
    ) -> None:
        last_lines: deque[str] = deque(maxlen=15)
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    last_lines.append(line)

                    if line.startswith("PROGRESS:"):
                        try:
                            data = json.loads(line[len("PROGRESS:") :])
                        except json.JSONDecodeError:
                            continue
                        with self._lock:
                            job = self._jobs.get(model_key)
                            if job is not None and job.status == "downloading":
                                job.progress = DownloadProgress(
                                    downloaded_bytes=int(data.get("downloaded_bytes", 0)),
                                    total_bytes=max(1, int(data.get("total_bytes", 1))),
                                    percent=float(data.get("percent", 0.0)),
                                    speed_mb_s=float(data.get("speed_mb_s", 0.0)),
                                    eta_seconds=data.get("eta_seconds"),
                                    files_done=int(data.get("files_done", 0)),
                                    files_total=int(data.get("files_total", 0)),
                                    status="Downloading",
                                )
                    elif line.startswith("DONE:"):
                        try:
                            data = json.loads(line[len("DONE:") :])
                        except json.JSONDecodeError:
                            data = {}
                        with self._lock:
                            job = self._jobs.get(model_key)
                            if job is not None and job.status != "paused":
                                tot = max(
                                    job.progress.total_bytes,
                                    int(data.get("total_bytes", job.progress.total_bytes)),
                                )
                                job.status = "completed"
                                job.error = None
                                job.progress = DownloadProgress(
                                    downloaded_bytes=tot,
                                    total_bytes=tot,
                                    percent=100.0,
                                    speed_mb_s=0.0,
                                    eta_seconds=0.0,
                                    files_done=job.progress.files_total or job.progress.files_done,
                                    files_total=job.progress.files_total,
                                    status="Complete",
                                )
                    elif line.startswith("ERROR:"):
                        try:
                            data = json.loads(line[len("ERROR:") :])
                            err_msg = str(data.get("message") or "Download failed.")
                        except json.JSONDecodeError:
                            err_msg = line
                        with self._lock:
                            job = self._jobs.get(model_key)
                            if job is not None and job.status != "paused":
                                job.status = "error"
                                job.error = err_msg
                                job.progress.speed_mb_s = 0.0
                                job.progress.eta_seconds = None
                                job.progress.status = "Error"
        finally:
            rc = proc.wait()
            with self._lock:
                if self._procs.get(model_key) is proc:
                    self._procs.pop(model_key, None)
                job = self._jobs.get(model_key)
                if job is not None and job.status == "downloading":
                    if rc == 0 or self._is_cached(model_key):
                        tot = job.progress.total_bytes
                        job.status = "completed"
                        job.progress.downloaded_bytes = tot
                        job.progress.percent = 100.0
                        job.progress.speed_mb_s = 0.0
                        job.progress.eta_seconds = 0.0
                        job.progress.status = "Complete"
                    else:
                        job.status = "error"
                        job.error = job.error or (
                            last_lines[-1] if last_lines else f"Worker exited with code {rc}"
                        )
                        job.progress.speed_mb_s = 0.0
                        job.progress.eta_seconds = None
                        job.progress.status = "Error"

    def start(self, model_key: str) -> DownloadJobStatus:
        """Starts or resumes downloading model_key in a separate subprocess."""
        specs = self._specs()
        if model_key not in specs:
            raise ValueError(
                f"Unknown model {model_key!r}. Valid options: {list(specs.keys())}"
            )

        if self._is_cached(model_key):
            init_p = self._initial_progress(model_key, "Complete")
            init_p.downloaded_bytes = init_p.total_bytes
            init_p.percent = 100.0
            init_p.eta_seconds = 0.0
            status = DownloadJobStatus(
                model_key=model_key,
                status="completed",
                progress=init_p,
            )
            with self._lock:
                self._jobs[model_key] = status
                return self._clone_status(status)

        with self._lock:
            existing_proc = self._procs.get(model_key)
            existing_job = self._jobs.get(model_key)
            if (
                existing_proc is not None
                and existing_proc.poll() is None
                and existing_job is not None
                and existing_job.status == "downloading"
            ):
                return self._clone_status(existing_job)

            spec = specs[model_key]
            fallback_bytes = max(1, int(float(spec.get("download_gb", 5.5)) * (1024**3)))
            init_progress = self._initial_progress(model_key, "Downloading")
            if (
                existing_job is not None
                and existing_job.progress.downloaded_bytes > init_progress.downloaded_bytes
            ):
                init_progress.downloaded_bytes = existing_job.progress.downloaded_bytes
                init_progress.total_bytes = max(
                    init_progress.total_bytes, existing_job.progress.total_bytes
                )
                init_progress.percent = min(
                    99.9,
                    (init_progress.downloaded_bytes / init_progress.total_bytes) * 100.0,
                )

            job = DownloadJobStatus(
                model_key=model_key,
                status="downloading",
                progress=init_progress,
                error=None,
            )
            self._jobs[model_key] = job

            worker_script = Path(__file__).resolve().parent / "download_worker.py"
            worker_env = dict(os.environ)
            worker_env["PYTHONUTF8"] = "1"
            worker_env["PYTHONIOENCODING"] = "utf-8"
            proc = subprocess.Popen(
                [sys.executable, str(worker_script), spec["repo_id"], str(fallback_bytes)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=worker_env,
            )
            self._procs[model_key] = proc

            reader = threading.Thread(
                target=self._read_worker_output,
                args=(model_key, proc),
                daemon=True,
            )
            reader.start()
            return self._clone_status(job)

    def pause(self, model_key: str) -> DownloadJobStatus:
        """Pauses an active download by terminating its worker cleanly."""
        with self._lock:
            job = self._jobs.get(model_key)
            if job is None:
                job = DownloadJobStatus(
                    model_key=model_key,
                    status="paused",
                    progress=self._initial_progress(model_key, "Paused"),
                )
                self._jobs[model_key] = job
            else:
                job.status = "paused"
                job.progress.speed_mb_s = 0.0
                job.progress.eta_seconds = None
                job.progress.status = "Paused"

            proc = self._procs.pop(model_key, None)

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with self._lock:
            return self._clone_status(self._jobs[model_key])

    def get_status(self, model_key: str) -> DownloadJobStatus:
        """Returns the current persistent download status for model_key."""
        specs = self._specs()
        if model_key not in specs:
            raise ValueError(
                f"Unknown model {model_key!r}. Valid options: {list(specs.keys())}"
            )

        if self._is_cached(model_key):
            disk_bytes = get_repo_cached_bytes(specs[model_key]["repo_id"])
            with self._lock:
                existing = self._jobs.get(model_key)
                tot = (
                    disk_bytes
                    if disk_bytes > 0
                    else (
                        existing.progress.total_bytes
                        if existing is not None
                        else max(
                            1,
                            int(float(specs[model_key].get("download_gb", 5.5)) * (1024**3)),
                        )
                    )
                )
                done = DownloadJobStatus(
                    model_key=model_key,
                    status="completed",
                    progress=DownloadProgress(
                        downloaded_bytes=tot,
                        total_bytes=tot,
                        percent=100.0,
                        speed_mb_s=0.0,
                        eta_seconds=0.0,
                        files_done=existing.progress.files_total if existing else 0,
                        files_total=existing.progress.files_total if existing else 0,
                        status="Complete",
                    ),
                )
                self._jobs[model_key] = done
                return self._clone_status(done)

        with self._lock:
            existing = self._jobs.get(model_key)
            if existing is not None:
                if existing.status in {"idle", "paused"}:
                    disk_bytes = get_repo_cached_bytes(specs[model_key]["repo_id"])
                    if disk_bytes > existing.progress.downloaded_bytes:
                        existing.progress.downloaded_bytes = min(
                            existing.progress.total_bytes, disk_bytes
                        )
                        existing.progress.percent = round(
                            min(
                                99.9,
                                (existing.progress.downloaded_bytes / existing.progress.total_bytes)
                                * 100.0,
                            ),
                            2,
                        )
                return self._clone_status(existing)

        return DownloadJobStatus(
            model_key=model_key,
            status="idle",
            progress=self._initial_progress(model_key, "Idle"),
        )

    def stop_all(self) -> None:
        """Terminates all running download worker subprocesses."""
        with self._lock:
            keys = list(self._procs.keys())
        for key in keys:
            self.pause(key)


download_manager = DownloadManager()
atexit.register(download_manager.stop_all)


def get_model_disk_info(model_key: str) -> dict[str, Any]:
    """Returns verified on-disk size, expected size, and live download status."""
    if model_key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_key!r}. Valid options: {list(MODEL_SPECS.keys())}"
        )
    spec = MODEL_SPECS[model_key]
    job = download_manager.get_status(model_key)
    disk_bytes = get_repo_cached_bytes(spec["repo_id"])
    expected_gb = float(spec.get("download_gb", 5.5))
    disk_gb = (disk_bytes / (1024**3)) if disk_bytes > 0 else 0.0
    cached = job.status == "completed"
    return {
        "model_key": model_key,
        "cached": cached,
        "disk_bytes": disk_bytes,
        "disk_gb": round(disk_gb, 2),
        "expected_gb": expected_gb,
        "status": job.status,
        "percent": float(job.progress.percent),
    }


def format_model_label(model_key: str) -> str:
    """Formats a truthful model dropdown label reflecting actual on-disk state."""
    spec = MODEL_SPECS[model_key]
    base_name = spec["label"]
    info = get_model_disk_info(model_key)

    if info["cached"] or info["status"] == "completed":
        size_gb = info["disk_gb"] if info["disk_gb"] > 0 else info["expected_gb"]
        return f"✅ {base_name} · Downloaded ({size_gb:.2f} GB)"
    if info["status"] == "downloading":
        return f"⏬ {base_name} · Downloading ({info['percent']:.0f}%)"
    if info["status"] == "paused":
        return f"⏸️ {base_name} · Paused ({info['percent']:.0f}%)"
    if info["disk_bytes"] > 0:
        return f"⏳ {base_name} · Partial ({info['disk_gb']:.2f} / {info['expected_gb']:.1f} GB)"
    return f"⬇️ {base_name} · Not Downloaded (~{info['expected_gb']:.1f} GB)"


def get_system_telemetry() -> dict[str, Any]:
    """Returns live CPU, RAM, VRAM (CUDA), hardware label, and macOS Low Power telemetry safely."""
    cpu_pct = 0.0
    ram_used_gb = 0.0
    ram_total_gb = 16.0
    ram_pct = 0.0

    try:
        import psutil

        cpu_pct = float(psutil.cpu_percent(interval=None))
        vm = psutil.virtual_memory()
        ram_total_gb = vm.total / (1024**3)
        ram_used_gb = vm.used / (1024**3)
        ram_pct = float(vm.percent)
    except Exception:
        pass

    hw = get_hardware_profile()

    vram_used_gb: float | None = None
    vram_total_gb: float | None = hw.get("vram_total_gb")
    vram_pct: float | None = None
    if hw.get("cuda_available"):
        try:
            torch_mod = sys.modules.get("torch")
            if torch_mod is None:
                import torch as torch_mod
            free_b, total_b = torch_mod.cuda.mem_get_info()
            if total_b > 0:
                vram_total_gb = round(total_b / (1024**3), 1)
                vram_used_gb = round((total_b - free_b) / (1024**3), 1)
                vram_pct = round(((total_b - free_b) / total_b) * 100.0, 1)
        except Exception:
            pass

    low_power = False
    if sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["pmset", "-g"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            if proc.returncode == 0:
                for line in proc.stdout.splitlines():
                    if "lowpowermode" in line.lower() and line.strip().endswith("1"):
                        low_power = True
                        break
        except Exception:
            pass

    return {
        "cpu_percent": round(cpu_pct, 1),
        "ram_used_gb": round(ram_used_gb, 1),
        "ram_total_gb": round(ram_total_gb, 1),
        "ram_percent": round(ram_pct, 1),
        "low_power_mode": low_power,
        "os": hw["os"],
        "accelerator": hw["accelerator"],
        "device_label": hw["device_label"],
        "memory_label": hw["memory_label"],
        "vram_used_gb": vram_used_gb,
        "vram_total_gb": vram_total_gb,
        "vram_percent": vram_pct,
    }


def clear_model_cache() -> None:
    """Releases the cached model and clears MLX / PyTorch CUDA & MPS memory caches."""

    def _clear_mlx() -> None:
        _MODEL_CACHE["key"] = None
        _MODEL_CACHE["model"] = None
        gc.collect()

        mx = sys.modules.get("mlx.core")
        if mx is not None:
            try:
                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
                elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                    mx.metal.clear_cache()
            except Exception:
                pass

    if _MLX_EXECUTOR is not None or sys.modules.get("mlx.core") is not None:
        _run_on_mlx_thread(_clear_mlx)
    else:
        _clear_mlx()

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            if (
                hasattr(torch_mod, "backends")
                and hasattr(torch_mod.backends, "mps")
                and torch_mod.backends.mps.is_available()
                and hasattr(torch_mod, "mps")
                and hasattr(torch_mod.mps, "empty_cache")
            ):
                torch_mod.mps.empty_cache()
        except Exception:
            pass


def _configure_mlx_for_max_performance() -> tuple[Any, bool]:
    """Configures MLX wired Metal GPU memory and selects native FP16 on M1/M2 GPUs."""
    import mlx.core as mx

    compute_precision: Any = None
    high_ram = False
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        working_set = int(info.get("max_recommended_working_set_size") or 0)
        if working_set > 0 and hasattr(mx, "set_wired_limit"):
            mx.set_wired_limit(working_set)

        memory_gb = int(info.get("memory_size") or 0) / (1024**3)
        high_ram = memory_gb >= 24.0

        arch = str(info.get("architecture") or "").lower()
        if arch.startswith("applegpu_g13") or arch.startswith("applegpu_g14"):
            compute_precision = mx.float16
    except Exception:
        pass

    return compute_precision, high_ram


def _apply_scheduler(pipe: Any, scheduler_key: str) -> None:
    """Applies one of the supported diffusers schedulers cleanly from base config."""
    if scheduler_key not in DIFFUSERS_SCHEDULERS:
        raise ValueError(
            f"Unknown scheduler {scheduler_key!r}. Valid options: {list(DIFFUSERS_SCHEDULERS.keys())}"
        )

    base_cfg = getattr(pipe, "_base_scheduler_config", None)
    if not isinstance(base_cfg, dict):
        return

    if getattr(pipe, "_active_scheduler_key", None) == scheduler_key:
        return

    from diffusers import (
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        UniPCMultistepScheduler,
    )

    if scheduler_key == "dpmpp_karras":
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            base_cfg,
            algorithm_type="dpmsolver++",
            use_karras_sigmas=True,
        )
    elif scheduler_key == "unipc":
        pipe.scheduler = UniPCMultistepScheduler.from_config(base_cfg)
    elif scheduler_key == "euler_a":
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(base_cfg)

    pipe._active_scheduler_key = scheduler_key


def _encode_sd15_long_prompt(
    pipe: Any,
    prompt: str,
    negative_prompt: str | None,
    device: str,
) -> tuple[Any, Any] | None:
    """Encodes >75-token prompts into concatenated CLIP chunks for SD 1.5 (DreamShaper 8).

    Returns None when the prompt fits inside a single 77-token CLIP window or when
    the pipeline does not expose a standard Hugging Face CLIP tokenizer + text_encoder.
    """
    tokenizer = getattr(pipe, "tokenizer", None)
    text_encoder = getattr(pipe, "text_encoder", None)
    if tokenizer is None or text_encoder is None:
        return None

    max_len = getattr(tokenizer, "model_max_length", None)
    bos_id = getattr(tokenizer, "bos_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if (
        not isinstance(max_len, int)
        or max_len < 4
        or not isinstance(bos_id, int)
        or not isinstance(eos_id, int)
    ):
        return None

    pad_raw = getattr(tokenizer, "pad_token_id", None)
    pad_id = pad_raw if isinstance(pad_raw, int) else eos_id
    chunk_size = max_len - 2

    if has_prompt_weights(prompt) or has_prompt_weights(negative_prompt or ""):
        return _encode_sd15_weighted_prompt(
            tokenizer,
            text_encoder,
            prompt,
            negative_prompt,
            device,
            max_len=max_len,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
        )

    pos_out = tokenizer(prompt, add_special_tokens=False, truncation=False)
    neg_out = tokenizer(
        negative_prompt or "",
        add_special_tokens=False,
        truncation=False,
    )
    pos_ids = pos_out.get("input_ids") if hasattr(pos_out, "get") else getattr(pos_out, "input_ids", None)
    neg_ids = neg_out.get("input_ids") if hasattr(neg_out, "get") else getattr(neg_out, "input_ids", None)
    if not isinstance(pos_ids, list) or not isinstance(neg_ids, list):
        return None
    if len(pos_ids) <= chunk_size and len(neg_ids) <= chunk_size:
        return None

    import torch

    def _slice_chunks(token_ids: list[int]) -> list[list[int]]:
        if not token_ids:
            return [[]]
        return [token_ids[i : i + chunk_size] for i in range(0, len(token_ids), chunk_size)]

    pos_chunks = _slice_chunks(pos_ids)
    neg_chunks = _slice_chunks(neg_ids)
    num_chunks = max(len(pos_chunks), len(neg_chunks))
    while len(pos_chunks) < num_chunks:
        pos_chunks.append([])
    while len(neg_chunks) < num_chunks:
        neg_chunks.append([])

    def _encode_chunks(chunks: list[list[int]]) -> Any:
        embeds: list[Any] = []
        for chunk in chunks:
            padded = [bos_id, *chunk, eos_id]
            if len(padded) < max_len:
                padded.extend([pad_id] * (max_len - len(padded)))
            ids_t = torch.tensor([padded], dtype=torch.long, device=device)
            hidden = text_encoder(ids_t)[0]
            embeds.append(hidden)
        return torch.cat(embeds, dim=1)

    with torch.inference_mode():
        prompt_embeds = _encode_chunks(pos_chunks)
        negative_prompt_embeds = _encode_chunks(neg_chunks)
    return prompt_embeds, negative_prompt_embeds


def _tokenize_weighted_segments(
    tokenizer: Any,
    text: str,
) -> tuple[list[int], list[float]] | None:
    """Tokenizes A1111-style weighted prompt segments into parallel token/weight lists."""
    token_ids: list[int] = []
    weights: list[float] = []
    for seg_text, seg_weight in parse_prompt_weights(text or ""):
        if not seg_text.strip():
            continue
        seg_out = tokenizer(seg_text, add_special_tokens=False, truncation=False)
        seg_ids = (
            seg_out.get("input_ids")
            if hasattr(seg_out, "get")
            else getattr(seg_out, "input_ids", None)
        )
        if not isinstance(seg_ids, list):
            return None
        token_ids.extend(int(t) for t in seg_ids)
        weights.extend([float(seg_weight)] * len(seg_ids))
    return token_ids, weights


def _encode_sd15_weighted_prompt(
    tokenizer: Any,
    text_encoder: Any,
    prompt: str,
    negative_prompt: str | None,
    device: str,
    *,
    max_len: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
) -> tuple[Any, Any] | None:
    """Encodes `(text:1.3)` attention-weighted prompts for SD 1.5 CLIP (any length).

    Each token's hidden state is scaled by its weight, then the whole chunk is rescaled
    back to its original mean so emphasis shifts attention without blowing out the image.
    """
    pos = _tokenize_weighted_segments(tokenizer, prompt)
    neg = _tokenize_weighted_segments(tokenizer, negative_prompt or "")
    if pos is None or neg is None:
        return None

    import torch

    chunk_size = max_len - 2

    def _slice(ids: list[int], ws: list[float]) -> list[tuple[list[int], list[float]]]:
        if not ids:
            return [([], [])]
        return [
            (ids[i : i + chunk_size], ws[i : i + chunk_size])
            for i in range(0, len(ids), chunk_size)
        ]

    pos_chunks = _slice(*pos)
    neg_chunks = _slice(*neg)
    num_chunks = max(len(pos_chunks), len(neg_chunks))
    while len(pos_chunks) < num_chunks:
        pos_chunks.append(([], []))
    while len(neg_chunks) < num_chunks:
        neg_chunks.append(([], []))

    def _encode(chunks: list[tuple[list[int], list[float]]]) -> Any:
        embeds: list[Any] = []
        for ids, ws in chunks:
            padded = [bos_id, *ids, eos_id]
            clamped_ws = [max(0.0, min(2.5, float(w))) for w in ws]
            padded_w = [1.0, *clamped_ws, 1.0]
            if len(padded) < max_len:
                fill = max_len - len(padded)
                padded.extend([pad_id] * fill)
                padded_w.extend([1.0] * fill)
            ids_t = torch.tensor([padded], dtype=torch.long, device=device)
            hidden = text_encoder(ids_t)[0]
            if any(abs(w - 1.0) > 1e-6 for w in padded_w):
                w_t = torch.tensor(padded_w, dtype=hidden.dtype, device=hidden.device)
                # Preserve RMS energy (always >= 0) instead of signed mean so zero-mean
                # CLIP LayerNorm embeddings can never invert sign or explode.
                orig_rms = hidden.float().pow(2).mean().sqrt()
                hidden = hidden * w_t.reshape(1, -1, 1)
                new_rms = hidden.float().pow(2).mean().sqrt()
                if new_rms > 1e-8:
                    hidden = hidden * (orig_rms / new_rms).to(hidden.dtype)
            embeds.append(hidden)
        return torch.cat(embeds, dim=1)

    with torch.inference_mode():
        prompt_embeds = _encode(pos_chunks)
        negative_prompt_embeds = _encode(neg_chunks)
    return prompt_embeds, negative_prompt_embeds


def _load_diffusers_from_pretrained(
    pipe_cls: Any,
    repo_id: str,
    *,
    dtype: Any,
    local_files_only: bool,
    extra_kwargs: dict[str, Any] | None = None,
) -> Any:
    """Calls `pipe_cls.from_pretrained` safely across diffusers versions (`dtype` vs `torch_dtype`)."""
    kwargs = dict(extra_kwargs or {})
    kwargs["local_files_only"] = local_files_only
    try:
        return pipe_cls.from_pretrained(repo_id, dtype=dtype, **kwargs)
    except TypeError:
        return pipe_cls.from_pretrained(repo_id, torch_dtype=dtype, **kwargs)


def _sync_torch_device(torch_mod: Any) -> None:
    """Synchronizes active GPU device (CUDA or MPS) after inference."""
    if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
    elif (
        hasattr(torch_mod, "backends")
        and hasattr(torch_mod.backends, "mps")
        and torch_mod.backends.mps.is_available()
    ):
        torch_mod.mps.synchronize()


def _instantiate_diffusers_model(repo_id: str, pipeline_kind: str = "sd15") -> Any:
    """Loads a Diffusers image pipeline tuned for CUDA (Windows/Linux), Apple MPS, or CPU."""
    import torch

    device = detect_torch_device()
    use_cuda = device == "cuda"
    use_mps = device == "mps"
    vram_gb = 0.0
    if use_cuda:
        try:
            vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
        except Exception:
            vram_gb = 0.0

    if pipeline_kind == "z_image":
        from diffusers import ZImagePipeline

        pipe_cls: Any = ZImagePipeline
        dtype = (
            torch.bfloat16
            if (use_cuda and torch.cuda.is_bf16_supported())
            else (torch.float16 if (use_cuda or use_mps) else torch.float32)
        )
        extra_kwargs: dict[str, Any] = {}
    elif pipeline_kind == "flux":
        from diffusers import FluxPipeline

        pipe_cls = FluxPipeline
        dtype = (
            torch.bfloat16
            if (use_cuda and torch.cuda.is_bf16_supported())
            else (torch.float16 if (use_cuda or use_mps) else torch.float32)
        )
        extra_kwargs = {}
    else:
        from diffusers import StableDiffusionPipeline

        pipe_cls = StableDiffusionPipeline
        dtype = torch.float16 if (use_cuda or use_mps) else torch.float32
        extra_kwargs = {
            "safety_checker": None,
            "requires_safety_checker": False,
        }
        if use_cuda or use_mps:
            extra_kwargs["variant"] = "fp16"

    try:
        pipe = _load_diffusers_from_pretrained(
            pipe_cls, repo_id, dtype=dtype, local_files_only=True, extra_kwargs=extra_kwargs
        )
    except OSError:
        try:
            pipe = _load_diffusers_from_pretrained(
                pipe_cls, repo_id, dtype=dtype, local_files_only=False, extra_kwargs=extra_kwargs
            )
        except OSError:
            fallback_extra = {k: v for k, v in extra_kwargs.items() if k != "variant"}
            pipe = _load_diffusers_from_pretrained(
                pipe_cls,
                repo_id,
                dtype=torch.float32 if device == "cpu" else dtype,
                local_files_only=False,
                extra_kwargs=fallback_extra,
            )

    pipe.set_progress_bar_config(disable=True)
    pipe._pipeline_kind = pipeline_kind

    if pipeline_kind == "sd15":
        pipe._base_scheduler_config = dict(pipe.scheduler.config)
        _apply_scheduler(pipe, "dpmpp_karras")
        pipe = pipe.to(device)
        if use_cuda and 0.0 < vram_gb <= 8.5 and hasattr(pipe, "enable_attention_slicing"):
            pipe.enable_attention_slicing()
        if use_mps:
            with torch.inference_mode():
                _ = pipe(
                    prompt="warmup",
                    width=512,
                    height=512,
                    num_inference_steps=1,
                )
                torch.mps.synchronize()
    else:
        if use_cuda:
            if vram_gb >= 22.0:
                pipe = pipe.to("cuda")
            elif hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe = pipe.to("cuda")
            vae = getattr(pipe, "vae", None)
            if vae is not None:
                if hasattr(vae, "enable_tiling"):
                    vae.enable_tiling()
                if hasattr(vae, "enable_slicing"):
                    vae.enable_slicing()
        elif use_mps:
            pipe = pipe.to("mps")
        else:
            pipe = pipe.to("cpu")

    return pipe


def _instantiate_model(model_key: str, quantize: int | None) -> Any:
    """Instantiates the requested mflux (Apple MLX) or diffusers (CUDA/MPS/CPU) model."""
    spec = MODEL_SPECS[model_key]
    if spec["backend"] == "diffusers":
        return _instantiate_diffusers_model(
            spec["repo_id"],
            pipeline_kind=str(spec.get("diffusers_pipeline") or "sd15"),
        )

    if not is_mlx_supported():
        raise RuntimeError(
            f"Model {model_key!r} uses Apple Silicon MLX, which is only available on macOS arm64. "
            "On Windows / Linux, choose DreamShaper 8, Z-Image Turbo (CUDA / CPU), or FLUX.1 Schnell (CUDA / CPU)."
        )

    from mflux.models.common.config import ModelConfig
    from mflux.models.common.vae.block_decoder import VAEBlockDecoder

    compute_prec, high_ram = _configure_mlx_for_max_performance()
    variant = spec.get("mflux_variant")
    model_path = spec.get("repo_id") if spec.get("prequantized") else None
    init_quantize = None if spec.get("prequantized") else quantize

    if variant == "z_image_turbo":
        from mflux.models.z_image import ZImageTurbo

        model = ZImageTurbo(
            quantize=init_quantize,
            model_path=model_path,
            model_config=ModelConfig.z_image_turbo(),
            compute_precision=compute_prec,
        )
        if high_ram and hasattr(model, "vae"):
            model.vae.decode_mode = VAEBlockDecoder.LEGACY
    elif variant == "flux_schnell":
        from mflux.models.flux.variants.txt2img.flux import Flux1

        model = Flux1(
            quantize=init_quantize,
            model_path=model_path,
            model_config=ModelConfig.schnell(),
        )
    else:
        raise ValueError(f"Unsupported model key: {model_key!r}")

    import mlx.core as mx

    if hasattr(model, "parameters"):
        mx.eval(model.parameters())
    return model


def load_model(model_key: str, quantize: int | None = None) -> Any:
    """Returns a cached model instance, unloading any different cached model first."""
    if model_key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_key!r}. Valid options: {list(MODEL_SPECS.keys())}"
        )

    spec = MODEL_SPECS[model_key]
    if spec["backend"] == "diffusers":
        cache_key: tuple[str, int | None] = (model_key, None)
        effective_quantize: int | None = None
    elif spec.get("prequantized"):
        effective_quantize = int(spec["quantize_bits"])
        cache_key = (model_key, effective_quantize)
    else:
        effective_quantize = QUANTIZE_OPTIONS[0] if quantize is None else quantize
        if effective_quantize not in QUANTIZE_OPTIONS:
            raise ValueError(
                f"Unsupported quantization {quantize!r}. Valid options: {QUANTIZE_OPTIONS}"
            )
        cache_key = (model_key, effective_quantize)

    def _load_impl() -> Any:
        if _MODEL_CACHE["key"] == cache_key and _MODEL_CACHE["model"] is not None:
            return _MODEL_CACHE["model"]

        if _MODEL_CACHE["model"] is not None:
            clear_model_cache()

        model = _instantiate_model(model_key, effective_quantize)
        _MODEL_CACHE["key"] = cache_key
        _MODEL_CACHE["model"] = model
        return model

    if spec["backend"] == "mflux":
        return _run_on_mlx_thread(_load_impl)
    return _load_impl()


def _extract_png_bytes(generated: Any, out_path: Path) -> bytes:
    """Extracts PNG bytes from an mflux GeneratedImage or PIL Image and saves to disk."""
    pil_image = getattr(generated, "image", None)
    if pil_image is None and isinstance(generated, Image.Image):
        pil_image = generated

    if pil_image is not None:
        buf = io.BytesIO()
        pil_image.save(buf, format="PNG")
        image_bytes = buf.getvalue()
        out_path.write_bytes(image_bytes)
        return image_bytes

    if hasattr(generated, "save"):
        generated.save(path=str(out_path))
        return out_path.read_bytes()

    raise RuntimeError("Model returned an unrecognized image object.")


class _MfluxProgressCallback:
    """Adapts mflux InLoopCallback into our (step, total, elapsed) callback."""

    def __init__(
        self,
        callback: Callable[[int, int, float], None],
        total_steps: int,
        batch_index: int,
        batch_size: int,
        start_time: float,
    ) -> None:
        self._callback = callback
        self._total = total_steps * batch_size
        self._offset = batch_index * total_steps
        self._step = 0
        self._start_time = start_time

    def call_in_loop(
        self,
        t: int,
        seed: int,
        prompt: str,
        latents: Any,
        config: Any,
        time_steps: Any,
    ) -> None:
        self._step += 1
        current = min(self._total, self._offset + self._step)
        self._callback(current, self._total, time.perf_counter() - self._start_time)


def generate_image(
    prompt: str,
    model_key: str = "z-image-turbo-4bit",
    quantize: int | None = None,
    width: int = 1024,
    height: int = 1024,
    steps: int | None = None,
    seed: int | None = None,
    source_image_bytes: bytes | None = None,
    image_strength: float = 0.5,
    negative_prompt: str | None = None,
    guidance_scale: float | None = None,
    batch_size: int = 1,
    scheduler_key: str = "dpmpp_karras",
    face_variety: str = "off",
    face_seed: int | None = None,
    art_style: str = "",
    progress_callback: Callable[[int, int, float], None] | None = None,
    download_callback: Callable[[DownloadProgress], None] | None = None,
    image_callback: Callable[[int, int, Path, bytes], None] | None = None,
    output_dir: Path = OUTPUT_IMAGES_DIR,
) -> LocalImageResult:
    """Generates or remixes one or more images locally on Apple Silicon."""
    prompt_text = (prompt or "").strip()
    if not prompt_text:
        raise ValueError("Prompt cannot be empty.")

    if model_key not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model {model_key!r}. Valid options: {list(MODEL_SPECS.keys())}"
        )

    if face_variety not in FACE_VARIETY_MODES:
        raise ValueError(
            f"Unknown face_variety {face_variety!r}. Valid options: {list(FACE_VARIETY_MODES.keys())}"
        )

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or not (1 <= batch_size <= MAX_BATCH_SIZE)
    ):
        raise ValueError(
            f"batch_size must be an integer between 1 and {MAX_BATCH_SIZE} (got {batch_size})."
        )

    spec = MODEL_SPECS[model_key]
    if (
        spec["backend"] == "diffusers"
        and spec.get("supports_scheduler_switch", True)
        and scheduler_key not in DIFFUSERS_SCHEDULERS
    ):
        raise ValueError(
            f"Unknown scheduler {scheduler_key!r}. Valid options: {list(DIFFUSERS_SCHEDULERS.keys())}"
        )

    valid_w, valid_h = validate_dimensions(width, height)
    actual_seed = resolve_seed(seed)
    num_steps = int(steps if steps is not None else spec["default_steps"])
    if num_steps < 1 or num_steps > 50:
        raise ValueError(f"Steps must be between 1 and 50 (got {num_steps}).")

    if source_image_bytes is not None:
        if not spec.get("supports_img2img", False):
            raise ValueError(f"Model {model_key!r} does not support image-to-image.")
        if not (0.0 < float(image_strength) <= 1.0):
            raise ValueError(
                f"image_strength must be in (0.0, 1.0] (got {image_strength})."
            )

    if spec["backend"] == "diffusers":
        effective_quantize: int | None = None
    elif spec.get("prequantized"):
        effective_quantize = int(spec["quantize_bits"])
    else:
        effective_quantize = QUANTIZE_OPTIONS[0] if quantize is None else quantize

    if download_callback is not None and not is_model_cached(model_key):
        ensure_model_downloaded(model_key, progress_callback=download_callback)

    # Never override the uploaded face in Image-to-Image mode
    effective_face_mode = "off" if source_image_bytes is not None else face_variety
    locked_face_id = (
        resolve_seed(face_seed)
        if (effective_face_mode == "locked" and face_seed is not None)
        else derive_face_seed(actual_seed, 0)
    )

    item_seeds: list[int] = []
    item_face_seeds: list[int] = []
    item_prompts: list[str] = []
    for idx in range(batch_size):
        item_seed = derive_batch_seed(actual_seed, idx)
        item_seeds.append(item_seed)
        item_face_seed = (
            locked_face_id
            if effective_face_mode == "locked"
            else derive_face_seed(actual_seed, idx)
        )
        item_face_seeds.append(item_face_seed)
        if effective_face_mode != "off":
            item_prompt = apply_face_diversity_to_prompt(
                prompt_text,
                face_seed=item_face_seed,
                mode=effective_face_mode,
                model_key=model_key,
                art_style=art_style,
            )
        else:
            item_prompt = prompt_text
        item_prompts.append(item_prompt)

    # T5/LLM encoders (Z-Image, FLUX on MLX or Diffusers) can't parse `(text:1.3)` weights
    is_sd15_diffusers = (
        spec["backend"] == "diffusers" and spec.get("diffusers_pipeline", "sd15") == "sd15"
    )
    if not is_sd15_diffusers:
        item_prompts = [
            strip_prompt_weights(p) if has_prompt_weights(p) else p for p in item_prompts
        ]

    start_time = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_slug = slugify(prompt_text)
    saved_images: list[tuple[Path, bytes]] = []

    if spec["backend"] == "diffusers":
        import torch

        model = load_model(model_key, effective_quantize)
        pipeline_kind = str(spec.get("diffusers_pipeline") or "sd15")
        if spec.get("supports_scheduler_switch", True):
            _apply_scheduler(model, scheduler_key)
        cfg = float(
            guidance_scale
            if guidance_scale is not None
            else (spec["default_guidance"] if spec["default_guidance"] is not None else 0.0)
        )
        neg = (
            ((negative_prompt or "").strip() or None)
            if spec.get("supports_negative_prompt", False)
            else None
        )
        distinct_prompts = len(set(item_prompts)) > 1

        def _make_img2img_pipe(base_pipe: Any) -> Any:
            if pipeline_kind == "z_image":
                from diffusers import ZImageImg2ImgPipeline

                return ZImageImg2ImgPipeline.from_pipe(base_pipe)
            if pipeline_kind == "flux":
                from diffusers import FluxImg2ImgPipeline

                return FluxImg2ImgPipeline.from_pipe(base_pipe)
            from diffusers import StableDiffusionImg2ImgPipeline

            return StableDiffusionImg2ImgPipeline.from_pipe(base_pipe)

        with torch.inference_mode():
            enc_device = detect_torch_device()
            te = getattr(model, "text_encoder", None)
            te_dev = getattr(te, "device", None)
            if isinstance(te_dev, (str, torch.device)):
                enc_device = str(te_dev)

            if distinct_prompts and source_image_bytes is None:
                total_batch_steps = num_steps * batch_size
                for idx, (i_seed, i_prompt) in enumerate(zip(item_seeds, item_prompts)):
                    gen = torch.Generator(device="cpu").manual_seed(i_seed)
                    chunked_embeds = (
                        _encode_sd15_long_prompt(model, i_prompt, neg, enc_device)
                        if pipeline_kind == "sd15"
                        else None
                    )

                    def _on_item_step_end(
                        _pipe: Any,
                        step_idx: int,
                        _timestep: Any,
                        callback_kwargs: dict[str, Any],
                        _batch_idx: int = idx,
                    ) -> dict[str, Any]:
                        if progress_callback is not None:
                            progress_callback(
                                _batch_idx * num_steps + step_idx + 1,
                                total_batch_steps,
                                time.perf_counter() - start_time,
                            )
                        return callback_kwargs

                    call_kwargs: dict[str, Any] = {
                        "width": valid_w,
                        "height": valid_h,
                        "num_inference_steps": num_steps,
                        "guidance_scale": cfg,
                        "num_images_per_prompt": 1,
                        "generator": gen,
                    }
                    if chunked_embeds is not None:
                        call_kwargs["prompt_embeds"] = chunked_embeds[0]
                        call_kwargs["negative_prompt_embeds"] = chunked_embeds[1]
                    else:
                        call_kwargs["prompt"] = i_prompt
                        if neg is not None:
                            call_kwargs["negative_prompt"] = neg
                    if progress_callback is not None:
                        call_kwargs["callback_on_step_end"] = _on_item_step_end
                    output = model(**call_kwargs)
                    _sync_torch_device(torch)

                    item_pil = list(output.images)[0]
                    suffix = f"_{idx + 1}" if batch_size > 1 else ""
                    out_path = output_dir / f"{timestamp}_{base_slug}{suffix}.png"
                    item_bytes = _extract_png_bytes(item_pil, out_path)
                    saved_images.append((out_path, item_bytes))
                    if image_callback is not None:
                        image_callback(idx + 1, batch_size, out_path, item_bytes)
            else:
                active_prompt = item_prompts[0]
                gen = torch.Generator(device="cpu").manual_seed(actual_seed)

                def _on_step_end(
                    _pipe: Any,
                    step_idx: int,
                    _timestep: Any,
                    callback_kwargs: dict[str, Any],
                ) -> dict[str, Any]:
                    if progress_callback is not None:
                        progress_callback(
                            step_idx + 1,
                            num_steps,
                            time.perf_counter() - start_time,
                        )
                    return callback_kwargs

                chunked_embeds = (
                    _encode_sd15_long_prompt(model, active_prompt, neg, enc_device)
                    if pipeline_kind == "sd15"
                    else None
                )

                if source_image_bytes is not None:
                    img2img = _make_img2img_pipe(model)
                    with Image.open(io.BytesIO(source_image_bytes)) as src_im:
                        init_img = src_im.convert("RGB").resize(
                            (valid_w, valid_h),
                            Image.Resampling.LANCZOS,
                        )
                    call_kwargs = {
                        "image": init_img,
                        "strength": float(image_strength),
                        "num_inference_steps": num_steps,
                        "guidance_scale": cfg,
                        "num_images_per_prompt": batch_size,
                        "generator": gen,
                    }
                    if pipeline_kind in {"z_image", "flux"}:
                        call_kwargs["width"] = valid_w
                        call_kwargs["height"] = valid_h
                    if chunked_embeds is not None:
                        call_kwargs["prompt_embeds"] = chunked_embeds[0]
                        call_kwargs["negative_prompt_embeds"] = chunked_embeds[1]
                    else:
                        call_kwargs["prompt"] = active_prompt
                        if neg is not None:
                            call_kwargs["negative_prompt"] = neg
                    if progress_callback is not None:
                        call_kwargs["callback_on_step_end"] = _on_step_end
                    output = img2img(**call_kwargs)
                else:
                    call_kwargs = {
                        "width": valid_w,
                        "height": valid_h,
                        "num_inference_steps": num_steps,
                        "guidance_scale": cfg,
                        "num_images_per_prompt": batch_size,
                        "generator": gen,
                    }
                    if chunked_embeds is not None:
                        call_kwargs["prompt_embeds"] = chunked_embeds[0]
                        call_kwargs["negative_prompt_embeds"] = chunked_embeds[1]
                    else:
                        call_kwargs["prompt"] = active_prompt
                        if neg is not None:
                            call_kwargs["negative_prompt"] = neg
                    if progress_callback is not None:
                        call_kwargs["callback_on_step_end"] = _on_step_end
                    output = model(**call_kwargs)

                _sync_torch_device(torch)

                for idx, item in enumerate(list(output.images)):
                    suffix = f"_{idx + 1}" if batch_size > 1 else ""
                    out_path = output_dir / f"{timestamp}_{base_slug}{suffix}.png"
                    item_bytes = _extract_png_bytes(item, out_path)
                    saved_images.append((out_path, item_bytes))
                    if image_callback is not None:
                        image_callback(idx + 1, batch_size, out_path, item_bytes)
    else:
        event_q: queue.Queue[tuple[str, Any]] = queue.Queue()
        mflux_strength = (
            to_mflux_image_strength(float(image_strength))
            if source_image_bytes is not None
            else None
        )
        if source_image_bytes is not None and mflux_strength is not None:
            init_step = max(1, int(num_steps * mflux_strength)) if mflux_strength > 0.0 else 0
            effective_steps = max(1, num_steps - init_step)
        else:
            effective_steps = num_steps

        def _enqueue_progress(cur: int, tot: int, elapsed_s: float) -> None:
            event_q.put(("progress", (cur, tot, elapsed_s)))

        def _run_mflux_job() -> None:
            global _MLX_THREAD_ID
            _MLX_THREAD_ID = threading.get_ident()
            tmp_path: str | None = None
            callbacks_reg = None
            has_in_loop_list = False
            prev_in_loop = None
            local_saved: list[tuple[Path, bytes]] = []
            caught_exc: Exception | None = None

            try:
                model = load_model(model_key, effective_quantize)

                if source_image_bytes is not None:
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
                        tmp_file.write(source_image_bytes)
                        tmp_path = tmp_file.name

                callbacks_reg = getattr(model, "callbacks", None)
                has_in_loop_list = callbacks_reg is not None and isinstance(
                    getattr(callbacks_reg, "in_loop", None), list
                )
                prev_in_loop = list(callbacks_reg.in_loop) if has_in_loop_list else None

                for idx in range(batch_size):
                    if (
                        progress_callback is not None
                        and callbacks_reg is not None
                        and hasattr(callbacks_reg, "register")
                    ):
                        if prev_in_loop is not None:
                            callbacks_reg.in_loop[:] = prev_in_loop
                        callbacks_reg.register(
                            _MfluxProgressCallback(
                                callback=_enqueue_progress,
                                total_steps=effective_steps,
                                batch_index=idx,
                                batch_size=batch_size,
                                start_time=start_time,
                            )
                        )

                    gen_kwargs: dict[str, Any] = {
                        "seed": item_seeds[idx],
                        "prompt": item_prompts[idx],
                        "num_inference_steps": num_steps,
                        "width": valid_w,
                        "height": valid_h,
                    }
                    if tmp_path is not None and mflux_strength is not None:
                        gen_kwargs["image_path"] = tmp_path
                        gen_kwargs["image_strength"] = mflux_strength
                    generated_item = model.generate_image(**gen_kwargs)

                    suffix = f"_{idx + 1}" if batch_size > 1 else ""
                    out_path = output_dir / f"{timestamp}_{base_slug}{suffix}.png"
                    item_bytes = _extract_png_bytes(generated_item, out_path)
                    local_saved.append((out_path, item_bytes))
                    if image_callback is not None:
                        event_q.put(("image", (idx + 1, batch_size, out_path, item_bytes)))
            except Exception as exc:
                caught_exc = exc
            finally:
                if has_in_loop_list and prev_in_loop is not None:
                    callbacks_reg.in_loop[:] = prev_in_loop
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

            if caught_exc is not None:
                event_q.put(("error", caught_exc))
            else:
                event_q.put(("done", local_saved))

        if threading.get_ident() == _MLX_THREAD_ID:
            _run_mflux_job()
        else:
            _get_mlx_executor().submit(_run_mflux_job)

        while True:
            kind, payload = event_q.get()
            if kind == "progress":
                if progress_callback is not None:
                    progress_callback(*payload)
            elif kind == "image":
                if image_callback is not None:
                    image_callback(*payload)
            elif kind == "done":
                saved_images = payload
                break
            elif kind == "error":
                raise payload

    elapsed = round(time.perf_counter() - start_time, 2)
    first_path, first_bytes = saved_images[0]
    return LocalImageResult(
        path=first_path,
        image_bytes=first_bytes,
        seed=actual_seed,
        width=valid_w,
        height=valid_h,
        steps=num_steps,
        model_key=model_key,
        quantize=effective_quantize,
        elapsed_seconds=elapsed,
        images=saved_images,
        face_seeds=item_face_seeds,
        prompts_used=item_prompts,
    )
