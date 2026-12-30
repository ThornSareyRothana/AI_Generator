"""Local cross-platform video generation powered by Wan 2.2 TI2V-5B (Apple MLX & PyTorch Diffusers)."""

from __future__ import annotations

import atexit
from collections import deque
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

from download_worker import get_repo_cached_bytes
from local_image_gen import (
    DownloadManager,
    clear_model_cache,
    get_hardware_profile,
    get_photo_first_keyframe_model_key,
    is_mlx_video_supported,
    resolve_seed,
    slugify,
)
from prompt_builder import (
    FACE_VARIETY_MODES,
    apply_face_diversity_to_prompt,
    build_video_continuation_prompt,
    derive_face_seed,
    has_prompt_weights,
    strip_prompt_weights,
    strip_video_motion_for_keyframe,
)

OUTPUT_VIDEOS_DIR = Path("outputs/videos")

VIDEO_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "wan2.2-ti2v-5b-q8": {
        "backend": "mlx-video",
        "repo_id": "Anes1032/Wan2.2-TI2V-5B-mlx-q8",
        "download_gb": 18.24,
        "label": "Wan 2.2 TI2V-5B 8-bit MLX",
        "description": (
            "Alibaba Wan 2.2 5B hybrid Text+Image-to-Video model (8-bit MLX, 24fps). "
            "Best realism for Apple Silicon Macs (up to 15s via seamless I2V chaining)."
        ),
        "default_steps": 24,
        "min_steps": 8,
        "max_steps": 40,
        "default_guidance": 4.0,
        "default_shift": 5.0,
        "fps": 24,
        "supports_i2v": True,
    },
    "wan2.2-ti2v-5b-diffusers": {
        "backend": "diffusers-wan",
        "repo_id": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "download_gb": 21.5,
        "label": "Wan 2.2 TI2V-5B (CUDA / CPU)",
        "description": (
            "Alibaba Wan 2.2 5B hybrid Text+Image-to-Video via PyTorch Diffusers "
            "(BF16 on NVIDIA CUDA GPUs with automatic CPU offload, 24fps, up to 15s via I2V chaining)."
        ),
        "default_steps": 24,
        "min_steps": 8,
        "max_steps": 50,
        "default_guidance": 4.0,
        "default_shift": 5.0,
        "fps": 24,
        "supports_i2v": True,
    },
}


def get_available_video_model_keys() -> list[str]:
    """Returns video model keys supported on the current OS / accelerator."""
    if is_mlx_video_supported():
        return ["wan2.2-ti2v-5b-q8"]
    return ["wan2.2-ti2v-5b-diffusers"]


def get_video_engine_label(model_key: str) -> str:
    """Returns a concise video accelerator label for UI badges and captions."""
    spec = VIDEO_MODEL_SPECS.get(model_key) or {}
    fps = int(spec.get("fps", 24))
    if spec.get("backend") == "mlx-video":
        return f"Apple MLX · {fps}fps"
    hw = get_hardware_profile()
    if hw["cuda_available"]:
        return f"CUDA BF16 · {fps}fps"
    if hw["mps_available"]:
        return f"Apple MPS · {fps}fps"
    return f"PyTorch CPU · {fps}fps"

VIDEO_ASPECT_PRESETS: dict[str, tuple[int, int]] = {
    "16:9 Fast Preview (640x384)": (640, 384),
    "16:9 Balanced (832x480)": (832, 480),
    "16:9 HD 720p (1280x704)": (1280, 704),
    "9:16 HD 720p Portrait (704x1280)": (704, 1280),
    "9:16 Vertical Fast (384x640)": (384, 640),
    "9:16 Vertical (480x832)": (480, 832),
    "1:1 Square (512x512)": (512, 512),
}

VIDEO_DURATION_PRESETS: dict[str, int] = {
    "~1.4 sec (33 frames · Quick Test)": 33,
    "~3.0 sec (73 frames · 1 clip, Balanced)": 73,
    "~3.4 sec (81 frames · 1 clip, Full)": 81,
    "~5.0 sec (121 frames · 2 clips)": 121,
    "~8.0 sec (193 frames · 3 clips)": 193,
    "~10.0 sec (241 frames · 4 clips)": 241,
    "~12.0 sec (289 frames · 4 clips)": 289,
    "~15.0 sec (361 frames · 5 clips)": 361,
}

VIDEO_SCHEDULERS: dict[str, str] = {
    "unipc": "UniPC (Fastest, 16-24 steps)",
    "dpm++": "DPM++ 2M (Smooth)",
    "euler": "Euler (Classic)",
}

MIN_VIDEO_DIM = 256
MAX_VIDEO_DIM = 1280
MIN_VIDEO_FRAMES = 9
MAX_SINGLE_PASS_FRAMES = 81
CHAIN_SEGMENT_FRAMES = 73
MAX_VIDEO_FRAMES = 361

WAN22_REALISM_NEGATIVE_PROMPT = (
    "overexposed, over-brightening, exposure drift, highlight clipping, "
    "blown highlights, washed out, harsh glare, plastic skin, "
    "waxy skin, airbrushed, uncanny CGI, 3D render, stiff motion, static, "
    "flickering, jitter, morphed anatomy, blurry face, distorted eyes, "
    "melting face, warped facial features, generic identical clone face, "
    "duplicate head, bad eyes, extra fingers, watermark, text, "
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

WAN22_STYLIZED_NEGATIVE_PROMPT = (
    "overexposed, blown highlights, washed out, muddy colors, stiff motion, "
    "flickering, jitter, morphed anatomy, distorted face, extra fingers, watermark, text, "
    "过曝，静态，细节模糊不清，字幕，最差质量，低质量，JPEG压缩残留，"
    "丑陋的，残缺的，多余的手指，畸形的，静止不动的画面"
)

REALISM_POSITIVE_BOOST = (
    "raw candid live-action footage, shot on 35mm cinema camera, "
    "authentic natural skin texture, balanced highlights and soft natural shadows, "
    "subtle organic film grain, natural lifelike movement"
)

I2V_MOTION_REALISM_BOOST = (
    "natural lifelike motion, consistent facial identity and natural expression, "
    "gentle breathing and subtle natural blinking, "
    "soft hair and fabric movement in the breeze, realistic weight and physics, "
    "consistent natural lighting and exposure, 35mm cinema footage"
)

KEYFRAME_REALISM_BOOST = (
    "candid 35mm photograph, natural soft lighting, authentic skin texture with subtle pores, "
    "balanced highlight exposure, sharp eyes, shallow depth of field, shot on Leica M6"
)

_STYLIZED_VIDEO_KEYWORDS: tuple[str, ...] = (
    "anime",
    "donghua",
    "cartoon",
    "2d illustration",
    "watercolor",
    "oil painting",
    "pencil sketch",
    "pixel art",
    "studio ghibli",
    "pixar",
    "claymation",
    "cel shaded",
)


@dataclass(slots=True)
class VideoJobStatus:
    """Thread-safe snapshot of a background local video generation job."""

    status: str  # "idle" | "running" | "completed" | "cancelled" | "error"
    model_key: str
    stage: str = "Idle"
    step: int = 0
    total_steps: int = 0
    percent: float = 0.0
    elapsed_seconds: float = 0.0
    output_path: Path | None = None
    seed: int | None = None
    face_seed: int | None = None
    prompt_used: str | None = None
    width: int = 832
    height: int = 480
    num_frames: int = 33
    steps: int = 24
    error: str | None = None


def validate_video_dimensions(width: int, height: int) -> tuple[int, int]:
    """Validates and snaps width/height to multiples of 32 within [256, 1280]."""
    for name, value in (("Width", width), ("Height", height)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer (got {value}).")
        if value < MIN_VIDEO_DIM or value > MAX_VIDEO_DIM:
            raise ValueError(
                f"{name} must be between {MIN_VIDEO_DIM} and {MAX_VIDEO_DIM} (got {value})."
            )

    snapped_w = max(MIN_VIDEO_DIM, min(MAX_VIDEO_DIM, round(width / 32) * 32))
    snapped_h = max(MIN_VIDEO_DIM, min(MAX_VIDEO_DIM, round(height / 32) * 32))
    return int(snapped_w), int(snapped_h)


def validate_video_frames(num_frames: int) -> int:
    """Validates and snaps num_frames to Wan 2.2's 4n+1 rule within [9, 361]."""
    if not isinstance(num_frames, int) or isinstance(num_frames, bool):
        raise ValueError(f"num_frames must be an integer (got {num_frames}).")
    if num_frames < MIN_VIDEO_FRAMES or num_frames > MAX_VIDEO_FRAMES:
        raise ValueError(
            f"num_frames must be between {MIN_VIDEO_FRAMES} and {MAX_VIDEO_FRAMES} (got {num_frames})."
        )
    snapped = 1 + 4 * round((num_frames - 1) / 4)
    return int(max(MIN_VIDEO_FRAMES, min(MAX_VIDEO_FRAMES, snapped)))


def plan_video_segments(num_frames: int) -> list[int]:
    """Splits num_frames into 4n+1 Wan 2.2 segments for safe <=81-frame Metal passes.

    For >81 frames, each continuation clip reuses the previous clip's last frame as
    its anchor frame 0 (dropped during stitching), contributing (seg_i - 1) new frames.
    """
    target = validate_video_frames(num_frames)
    if target <= MAX_SINGLE_PASS_FRAMES:
        return [target]

    net_frames = target - 1
    max_net_per_clip = CHAIN_SEGMENT_FRAMES - 1
    num_clips = math.ceil(net_frames / max_net_per_clip)
    total_quads = net_frames // 4
    base_q, rem = divmod(total_quads, num_clips)
    return [4 * (base_q + (1 if idx < rem else 0)) + 1 for idx in range(num_clips)]


def is_stylized_video_style(video_style: str | None, prompt: str = "") -> bool:
    """Returns True when the user selected or requested a non-photorealistic style."""
    haystack = f"{video_style or ''} {prompt}".lower()
    return any(keyword in haystack for keyword in _STYLIZED_VIDEO_KEYWORDS)


def enhance_video_prompts(
    prompt: str,
    negative_prompt: str | None = None,
    *,
    realism_boost: bool = True,
    video_style: str | None = None,
    is_i2v: bool = False,
) -> tuple[str, str | None]:
    """Combines optional Realism Boost tokens with Wan 2.2 anti-overexposure negatives."""
    clean_prompt = (prompt or "").strip()
    user_neg = (negative_prompt or "").strip()
    # Wan 2.2's UMT5 encoder can't parse `(text:1.3)` weights: keep text, drop syntax
    if has_prompt_weights(clean_prompt):
        clean_prompt = strip_prompt_weights(clean_prompt)
    if has_prompt_weights(user_neg):
        user_neg = strip_prompt_weights(user_neg)

    if not realism_boost:
        return clean_prompt, (user_neg or None)

    stylized = is_stylized_video_style(video_style, clean_prompt)
    if stylized:
        enhanced_prompt = clean_prompt
        base_neg = WAN22_STYLIZED_NEGATIVE_PROMPT
    else:
        lower = clean_prompt.lower()
        if is_i2v:
            if (
                "natural lifelike motion" in lower
                or "consistent natural lighting and exposure" in lower
            ):
                enhanced_prompt = clean_prompt
            else:
                enhanced_prompt = f"{clean_prompt}, {I2V_MOTION_REALISM_BOOST}"
        elif (
            "authentic natural skin texture" in lower
            or "balanced highlights and soft natural shadows" in lower
        ):
            enhanced_prompt = clean_prompt
        else:
            enhanced_prompt = f"{clean_prompt}, {REALISM_POSITIVE_BOOST}"
        base_neg = WAN22_REALISM_NEGATIVE_PROMPT

    enhanced_neg = f"{user_neg}, {base_neg}" if user_neg else base_neg
    return enhanced_prompt, enhanced_neg


def compute_keyframe_dimensions(width: int, height: int) -> tuple[int, int]:
    """Supersamples Stage 1 Z-Image keyframe dimensions to ~1 MP while keeping aspect ratio."""
    area = int(width) * int(height)
    if area >= 900_000:
        return int(width), int(height)

    scale = math.sqrt(901_120 / max(1, area))
    kf_w = max(256, min(1280, round((width * scale) / 16) * 16))
    kf_h = max(256, min(1280, round((height * scale) / 16) * 16))
    return int(kf_w), int(kf_h)


def build_keyframe_prompt(
    prompt: str,
    *,
    realism_boost: bool = True,
    video_style: str | None = None,
    face_variety: str = "off",
    face_seed: int | None = None,
) -> str:
    """Builds a photorealistic Z-Image still prompt for Stage 1 of Photo-First mode.

    Strips temporal video/camera-pan jargon so Z-Image generates a razor-sharp still
    starting frame, and optionally injects a consistent unique facial profile.
    """
    still_prompt = strip_video_motion_for_keyframe(prompt)
    if face_variety != "off" and face_seed is not None:
        still_prompt = apply_face_diversity_to_prompt(
            still_prompt,
            face_seed=face_seed,
            mode=face_variety,
            model_key="z-image-turbo-4bit",
            art_style=video_style or "",
        )

    if not realism_boost or is_stylized_video_style(video_style, still_prompt):
        return still_prompt

    lower = still_prompt.lower()
    if "authentic skin texture" in lower or "leica m6" in lower:
        return still_prompt
    return f"{still_prompt}, {KEYFRAME_REALISM_BOOST}"


def is_video_model_cached(model_key: str, cache_dir: Path | None = None) -> bool:
    """Checks locally whether the Hugging Face snapshot for video model_key is complete."""
    spec = VIDEO_MODEL_SPECS.get(model_key)
    if not spec:
        return False

    repo_id = spec.get("repo_id")
    if not repo_id or "/" not in repo_id:
        return False

    if cache_dir is None:
        try:
            from huggingface_hub import snapshot_download

            snap_path = Path(snapshot_download(repo_id=repo_id, local_files_only=True))
            has_manifest = (snap_path / "config.json").is_file() or (
                snap_path / "model_index.json"
            ).is_file()
            return has_manifest and any(snap_path.rglob("*.safetensors"))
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
        has_cfg = (snap / "config.json").exists() or (snap / "model_index.json").exists()
        if has_weights and has_cfg:
            return True
    return False


def resolve_video_model_dir(model_key: str) -> Path:
    """Resolves the local cached snapshot directory for model_key."""
    if model_key not in VIDEO_MODEL_SPECS:
        raise ValueError(
            f"Unknown video model {model_key!r}. Valid options: {list(VIDEO_MODEL_SPECS.keys())}"
        )
    from huggingface_hub import snapshot_download

    repo_id = VIDEO_MODEL_SPECS[model_key]["repo_id"]
    return Path(snapshot_download(repo_id=repo_id, local_files_only=True))


class VideoDownloadManager(DownloadManager):
    """Persistent Pause/Resume downloader for local video models."""

    def _specs(self) -> dict[str, dict[str, Any]]:
        return VIDEO_MODEL_SPECS

    def _is_cached(self, model_key: str) -> bool:
        return is_video_model_cached(model_key)


video_download_manager = VideoDownloadManager()
atexit.register(video_download_manager.stop_all)


def get_video_model_disk_info(model_key: str) -> dict[str, Any]:
    """Returns verified on-disk size, expected size, and live download status."""
    if model_key not in VIDEO_MODEL_SPECS:
        raise ValueError(
            f"Unknown video model {model_key!r}. Valid options: {list(VIDEO_MODEL_SPECS.keys())}"
        )
    spec = VIDEO_MODEL_SPECS[model_key]
    job = video_download_manager.get_status(model_key)
    disk_bytes = get_repo_cached_bytes(spec["repo_id"])
    expected_gb = float(spec.get("download_gb", 18.24))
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


def format_video_model_label(model_key: str) -> str:
    """Formats a truthful video model dropdown label reflecting actual on-disk state."""
    spec = VIDEO_MODEL_SPECS[model_key]
    base_name = spec["label"]
    info = get_video_model_disk_info(model_key)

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


class VideoJobManager:
    """Manages an isolated background subprocess for Wan 2.2 (MLX or Diffusers) video generation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._status = VideoJobStatus(
            status="idle",
            model_key=get_available_video_model_keys()[0],
        )

    @staticmethod
    def _clone_status(st: VideoJobStatus) -> VideoJobStatus:
        return VideoJobStatus(
            status=st.status,
            model_key=st.model_key,
            stage=st.stage,
            step=st.step,
            total_steps=st.total_steps,
            percent=st.percent,
            elapsed_seconds=st.elapsed_seconds,
            output_path=st.output_path,
            seed=st.seed,
            face_seed=st.face_seed,
            prompt_used=st.prompt_used,
            width=st.width,
            height=st.height,
            num_frames=st.num_frames,
            steps=st.steps,
            error=st.error,
        )

    @staticmethod
    def _cleanup_paths(*paths: Path | None) -> None:
        for p in paths:
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass

    def _read_worker_output(
        self,
        proc: subprocess.Popen[str],
        spec_path: Path,
        tmp_image_path: Path | None,
    ) -> None:
        last_lines: deque[str] = deque(maxlen=20)
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    last_lines.append(line)

                    if line.startswith("STATUS:"):
                        try:
                            data = json.loads(line[len("STATUS:") :])
                        except json.JSONDecodeError:
                            continue
                        with self._lock:
                            if self._proc is proc and self._status.status == "running":
                                self._status.stage = str(
                                    data.get("stage") or self._status.stage
                                )
                    elif line.startswith("PROGRESS:"):
                        try:
                            data = json.loads(line[len("PROGRESS:") :])
                        except json.JSONDecodeError:
                            continue
                        with self._lock:
                            if self._proc is proc and self._status.status == "running":
                                self._status.step = int(data.get("step", 0))
                                self._status.total_steps = max(
                                    1, int(data.get("total", self._status.steps or 1))
                                )
                                self._status.percent = float(data.get("percent", 0.0))
                                self._status.elapsed_seconds = float(
                                    data.get("elapsed_s", self._status.elapsed_seconds)
                                )
                                if data.get("stage"):
                                    self._status.stage = str(data["stage"])
                    elif line.startswith("DONE:"):
                        try:
                            data = json.loads(line[len("DONE:") :])
                        except json.JSONDecodeError:
                            data = {}
                        with self._lock:
                            if self._proc is proc and self._status.status != "cancelled":
                                out_raw = data.get("path")
                                if out_raw:
                                    self._status.output_path = Path(out_raw)
                                self._status.elapsed_seconds = float(
                                    data.get("elapsed_s", self._status.elapsed_seconds)
                                )
                                self._status.step = self._status.total_steps or self._status.steps
                                self._status.percent = 100.0
                                self._status.stage = "Complete"
                                self._status.status = "completed"
                                self._status.error = None
                    elif line.startswith("ERROR:"):
                        try:
                            data = json.loads(line[len("ERROR:") :])
                            err_msg = str(data.get("message") or "Video generation failed.")
                        except json.JSONDecodeError:
                            err_msg = line
                        with self._lock:
                            if self._proc is proc and self._status.status != "cancelled":
                                self._status.status = "error"
                                self._status.stage = "Error"
                                self._status.error = err_msg
        finally:
            rc = proc.wait()
            self._cleanup_paths(spec_path, tmp_image_path)
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._status.status == "running":
                        if (
                            rc == 0
                            and self._status.output_path is not None
                            and self._status.output_path.is_file()
                        ):
                            self._status.status = "completed"
                            self._status.percent = 100.0
                            self._status.stage = "Complete"
                        else:
                            self._status.status = "error"
                            self._status.stage = "Error"
                            self._status.error = self._status.error or (
                                last_lines[-1]
                                if last_lines
                                else f"Video worker exited with code {rc}"
                            )

    def start(
        self,
        prompt: str,
        model_key: str | None = None,
        width: int = 832,
        height: int = 480,
        num_frames: int = 73,
        steps: int | None = None,
        guide_scale: float | None = None,
        shift: float | None = None,
        seed: int | None = None,
        negative_prompt: str | None = None,
        scheduler_key: str = "unipc",
        source_image_bytes: bytes | None = None,
        realism_boost: bool = True,
        video_style: str | None = None,
        photo_first: bool = False,
        keyframe_steps: int = 9,
        cinema_finish: bool = True,
        face_variety: str = "off",
        face_seed: int | None = None,
        output_dir: Path = OUTPUT_VIDEOS_DIR,
    ) -> VideoJobStatus:
        """Validates inputs and starts background video generation via video_worker.py."""
        prompt_text = (prompt or "").strip()
        if not prompt_text:
            raise ValueError("Video prompt cannot be empty.")

        resolved_model_key = model_key or get_available_video_model_keys()[0]
        if resolved_model_key not in VIDEO_MODEL_SPECS:
            raise ValueError(
                f"Unknown video model {resolved_model_key!r}. Valid options: {list(VIDEO_MODEL_SPECS.keys())}"
            )
        model_key = resolved_model_key
        spec = VIDEO_MODEL_SPECS[model_key]

        if scheduler_key not in VIDEO_SCHEDULERS:
            raise ValueError(
                f"Unknown video scheduler {scheduler_key!r}. Valid options: {list(VIDEO_SCHEDULERS.keys())}"
            )

        if face_variety not in FACE_VARIETY_MODES:
            raise ValueError(
                f"Unknown face_variety {face_variety!r}. Valid options: {list(FACE_VARIETY_MODES.keys())}"
            )

        valid_w, valid_h = validate_video_dimensions(width, height)
        valid_frames = validate_video_frames(num_frames)
        segments = plan_video_segments(valid_frames)
        actual_seed = resolve_seed(seed)
        num_steps = int(steps if steps is not None else spec["default_steps"])
        if num_steps < 1 or num_steps > 60:
            raise ValueError(f"Steps must be between 1 and 60 (got {num_steps}).")

        cfg_scale = float(
            guide_scale if guide_scale is not None else spec["default_guidance"]
        )
        if cfg_scale < 0.0 or cfg_scale > 10.0:
            raise ValueError(f"Guidance scale must be in [0.0, 10.0] (got {cfg_scale}).")

        flow_shift = float(shift if shift is not None else spec.get("default_shift", 5.0))
        if flow_shift < 1.0 or flow_shift > 12.0:
            raise ValueError(f"Flow shift must be in [1.0, 12.0] (got {flow_shift}).")

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._status.status == "running"
            ):
                return self._clone_status(self._status)

        # Release any cached image model before spawning Wan 2.2 so 32 GB RAM stays free
        clear_model_cache()

        model_dir = resolve_video_model_dir(model_key)
        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = output_dir / f"{timestamp}_{slugify(prompt_text)}.mp4"

        tmp_img_path: Path | None = None
        spec_path: Path | None = None
        try:
            if source_image_bytes is not None:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as img_f:
                    img_f.write(source_image_bytes)
                    tmp_img_path = Path(img_f.name)

            use_photo_first = bool(photo_first and tmp_img_path is None)
            is_i2v_run = bool(tmp_img_path is not None or use_photo_first)

            # Never alter facial identity when animating an uploaded reference photo
            effective_face_mode = "off" if tmp_img_path is not None else face_variety
            actual_face_seed: int | None = None
            prompt_for_video = prompt_text
            if effective_face_mode != "off":
                actual_face_seed = (
                    resolve_seed(face_seed)
                    if (effective_face_mode == "locked" and face_seed is not None)
                    else derive_face_seed(actual_seed, 0)
                )
                prompt_for_video = apply_face_diversity_to_prompt(
                    prompt_text,
                    face_seed=actual_face_seed,
                    mode=effective_face_mode,
                    model_key=model_key,
                    art_style=video_style or "",
                )

            final_prompt, final_neg = enhance_video_prompts(
                prompt_for_video,
                negative_prompt,
                realism_boost=realism_boost,
                video_style=video_style,
                is_i2v=is_i2v_run,
            )
            continuation_prompt = build_video_continuation_prompt(
                final_prompt,
                is_stylized=is_stylized_video_style(video_style, prompt_text),
            )
            trim_first = 1 if (realism_boost and tmp_img_path is None and not use_photo_first) else 0
            kf_w, kf_h = (
                compute_keyframe_dimensions(valid_w, valid_h)
                if use_photo_first
                else (valid_w, valid_h)
            )
            total_steps = num_steps * len(segments)

            kf_model_key = get_photo_first_keyframe_model_key()
            job_payload = {
                "backend": spec["backend"],
                "model_dir": str(model_dir),
                "prompt": final_prompt,
                "continuation_prompt": continuation_prompt,
                "negative_prompt": final_neg,
                "image_path": str(tmp_img_path) if tmp_img_path is not None else None,
                "width": valid_w,
                "height": valid_h,
                "keyframe_width": kf_w,
                "keyframe_height": kf_h,
                "keyframe_model_key": kf_model_key,
                "num_frames": valid_frames,
                "segments": segments,
                "trim_first_frames": trim_first,
                "fps": int(spec.get("fps", 24)),
                "steps": num_steps,
                "guide_scale": cfg_scale,
                "shift": flow_shift,
                "tiling": "auto",
                "cinema_finish": bool(cinema_finish),
                "photo_first": use_photo_first,
                "keyframe_prompt": (
                    build_keyframe_prompt(
                        prompt_text,
                        realism_boost=realism_boost,
                        video_style=video_style,
                        face_variety=effective_face_mode,
                        face_seed=actual_face_seed,
                    )
                    if use_photo_first
                    else None
                ),
                "keyframe_steps": int(keyframe_steps),
                "seed": actual_seed,
                "face_seed": actual_face_seed,
                "scheduler": scheduler_key,
                "output_path": str(out_path),
            }
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", encoding="utf-8", delete=False
            ) as spec_f:
                json.dump(job_payload, spec_f, ensure_ascii=False)
                spec_path = Path(spec_f.name)

            worker_script = Path(__file__).resolve().parent / "video_worker.py"
            clip_label = f"{len(segments)} clip{'s' if len(segments) > 1 else ''}"
            backend_tag = "MLX" if spec["backend"] == "mlx-video" else "Diffusers"
            worker_env = dict(os.environ)
            worker_env["PYTHONUTF8"] = "1"
            worker_env["PYTHONIOENCODING"] = "utf-8"
            with self._lock:
                self._status = VideoJobStatus(
                    status="running",
                    model_key=model_key,
                    stage=f"Starting Wan 2.2 {backend_tag} worker ({clip_label})...",
                    step=0,
                    total_steps=total_steps,
                    percent=0.0,
                    elapsed_seconds=0.0,
                    output_path=out_path,
                    seed=actual_seed,
                    face_seed=actual_face_seed,
                    prompt_used=final_prompt,
                    width=valid_w,
                    height=valid_h,
                    num_frames=valid_frames,
                    steps=num_steps,
                    error=None,
                )
                proc = subprocess.Popen(
                    [sys.executable, str(worker_script), str(spec_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=worker_env,
                )
                self._proc = proc

                reader = threading.Thread(
                    target=self._read_worker_output,
                    args=(proc, spec_path, tmp_img_path),
                    daemon=True,
                )
                reader.start()
                return self._clone_status(self._status)
        except Exception:
            self._cleanup_paths(spec_path, tmp_img_path)
            raise

    def cancel(self) -> VideoJobStatus:
        """Cancels an active video generation subprocess cleanly."""
        with self._lock:
            proc = self._proc
            if self._status.status == "running":
                self._status.status = "cancelled"
                self._status.stage = "Cancelled"
                self._status.error = None

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

        with self._lock:
            if self._proc is proc:
                self._proc = None
            return self._clone_status(self._status)

    def get_status(self) -> VideoJobStatus:
        """Returns a thread-safe snapshot of the current video generation status."""
        with self._lock:
            return self._clone_status(self._status)


video_job_manager = VideoJobManager()
atexit.register(video_job_manager.cancel)
