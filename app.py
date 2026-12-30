"""Streamlit Web UI for 100% Local Cross-Platform AI Image & Video Generation (Windows CUDA/CPU & Apple Silicon)."""

from __future__ import annotations

import io
from pathlib import Path
import random

from PIL import Image
import streamlit as st

from local_image_gen import (
    ASPECT_PRESETS,
    DIFFUSERS_SCHEDULERS,
    MAX_DIMENSION,
    MIN_DIMENSION,
    MODEL_SPECS,
    OUTPUT_IMAGES_DIR,
    QUANTIZE_LABELS,
    QUANTIZE_OPTIONS,
    DownloadProgress,
    clear_model_cache,
    compute_aspect_matched_dimensions,
    download_manager,
    format_model_label,
    generate_image,
    get_available_model_keys,
    get_engine_label,
    get_hardware_profile,
    get_model_disk_info,
    get_photo_first_keyframe_model_key,
    get_system_telemetry,
    is_model_cached,
)
from local_video_gen import (
    OUTPUT_VIDEOS_DIR,
    VIDEO_ASPECT_PRESETS,
    VIDEO_DURATION_PRESETS,
    VIDEO_MODEL_SPECS,
    VIDEO_SCHEDULERS,
    format_video_model_label,
    get_available_video_model_keys,
    get_video_engine_label,
    get_video_model_disk_info,
    plan_video_segments,
    video_download_manager,
    video_job_manager,
)
from prompt_builder import (
    BODY_TYPE_OPTIONS,
    BUILDER_FIELDS,
    DEFAULT_PRIORITY_LEVEL,
    FACE_VARIETY_MODES,
    FIELD_OPTIONS,
    I2I_PRIORITY_OPTIONS,
    IMAGE_PRIORITY_OPTIONS,
    PRIORITY_EXTRA_KEY,
    PRIORITY_LEVELS,
    VIDEO_BUILDER_FIELDS,
    VIDEO_FIELD_OPTIONS,
    VIDEO_PRIORITY_OPTIONS,
    apply_body_type_to_prompt,
    apply_conflict_fix_to_values,
    apply_i2i_priority_to_prompt,
    build_accurate_prompt,
    build_accurate_video_prompt,
    build_body_type_negative_prompt,
    build_combined_prompt,
    build_combined_video_prompt,
    build_i2i_priority_negative_prompt,
    build_priority_negative_prompt,
    detect_prompt_conflicts_detailed,
    detect_video_prompt_conflicts_detailed,
    estimate_prompt_tokens,
    has_prompt_weights,
    load_saved_prompts,
    merge_negative_prompts,
    pick_random_preset,
    pick_random_video_preset,
    save_saved_prompts,
    strip_prompt_weights,
)

st.set_page_config(
    page_title="Local AI Image Studio",
    page_icon=":material/auto_awesome:",
    layout="wide",
)

PAGES: list[str] = [
    "Text-to-Image",
    "Image-to-Image",
    "Text-to-Video",
    "Gallery",
    "Video Gallery",
]

PAGE_LABELS: dict[str, str] = {
    "Text-to-Image": ":material/image: Text-to-Image",
    "Image-to-Image": ":material/auto_fix_high: Image-to-Image",
    "Text-to-Video": ":material/movie: Text-to-Video",
    "Gallery": ":material/photo_library: Gallery",
    "Video Gallery": ":material/video_library: Video Gallery",
}

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, distorted face, asymmetrical eyes, melted features, "
    "plastic airbrushed skin, waxy skin, generic identical clone face, "
    "deformed hands, extra fingers, bad anatomy, watermark, text"
)

STYLE_PRESETS: dict[str, str] = {
    "35mm Photo": ", candid 35mm film photography, natural skin texture, shallow depth of field, golden hour lighting",
    "Studio Portrait": ", high-end editorial studio portrait, softbox rim light, sharp focus, 85mm f/1.4",
    "Cinematic": ", cinematic still, anamorphic lens, atmospheric volumetric light, rich color grading",
    "Ghibli Art": ", vibrant Studio Ghibli hand-painted watercolor illustration, warm sunlight, crisp detail",
}

VIDEO_MOTION_PRESETS: dict[str, str] = {
    "Slow Camera Pan": ", smooth slow cinematic camera pan, steady fluid motion",
    "Gentle Breeze": ", gentle natural wind softly moving hair and fabric, lifelike motion",
    "Cinematic Dolly": ", subtle slow dolly-in camera movement, atmospheric depth",
    "Golden Hour": ", warm golden hour sunlight with delicate shimmering highlights",
}


def _render_prompt_preview(label: str, text: str) -> None:
    """Renders a clean native bordered card showing the exact prompt sent to the model."""
    with st.container(border=True):
        st.badge(label, icon=":material/auto_awesome:", color="orange")
        st.markdown(text)


def _render_empty_canvas(message: str, icon: str = ":material/image:") -> None:
    """Renders a native bordered empty-state placeholder for output panels."""
    with st.container(border=True):
        st.space("medium")
        st.markdown(f"{icon}", text_alignment="center")
        st.caption(message, text_alignment="center")
        st.space("medium")


def _init_session_state() -> None:
    if "_persisted_prompts" not in st.session_state:
        st.session_state["_persisted_prompts"] = load_saved_prompts()
    persisted = st.session_state["_persisted_prompts"]
    saved_fields = persisted.get("t2i_fields", {})
    saved_v_fields = persisted.get("t2v_fields", {})

    defaults: dict[str, object] = {
        "active_page": "Text-to-Image",
        "last_t2i_result": None,
        "last_i2i_result": None,
        "i2i_source_image": None,
        "t2v_source_image": None,
        "t2v_use_source_image": False,
        "last_preset_name": None,
        "last_video_preset_name": None,
        "t2i_prompt": persisted.get("t2i_prompt", ""),
        "i2i_prompt": persisted.get("i2i_prompt", ""),
        "t2v_prompt": persisted.get("t2v_prompt", ""),
        "t2i_face_variety": "auto",
        "t2i_locked_face_seed": 104729,
        "t2i_body_type": "auto",
        "t2v_face_variety": "auto",
        "t2v_locked_face_seed": 104729,
        "t2v_body_type": "auto",
        "_priority_memory": {
            "t2i_priority_fields": list(persisted.get("t2i_priority_fields") or []),
            "t2i_priority_level": str(
                persisted.get("t2i_priority_level") or DEFAULT_PRIORITY_LEVEL
            ),
            "t2v_priority_fields": list(persisted.get("t2v_priority_fields") or []),
            "t2v_priority_level": str(
                persisted.get("t2v_priority_level") or DEFAULT_PRIORITY_LEVEL
            ),
            "i2i_priority_fields": [],
            "i2i_priority_level": DEFAULT_PRIORITY_LEVEL,
        },
    }
    for key, _title, _ph in BUILDER_FIELDS:
        defaults[f"t2i_field_{key}"] = saved_fields.get(key) or None
    for key, _title, _ph in VIDEO_BUILDER_FIELDS:
        defaults[f"t2v_field_{key}"] = saved_v_fields.get(key) or None

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _list_saved_images(directory: Path = OUTPUT_IMAGES_DIR) -> list[Path]:
    if not directory.exists():
        return []
    files = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _list_saved_videos(directory: Path = OUTPUT_VIDEOS_DIR) -> list[Path]:
    if not directory.exists():
        return []
    files = [
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm"}
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def _to_png_bytes(raw_bytes: bytes) -> bytes:
    """Converts uploaded image bytes (PNG/JPEG/WebP) to normalized RGB PNG bytes."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue()


@st.cache_data(max_entries=400, show_spinner=False)
def _make_thumbnail_bytes(path_str: str, mtime: float, max_size: int = 240) -> bytes:
    """Returns a cached JPEG thumbnail so large galleries render quickly."""
    with Image.open(path_str) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=85)
        return buf.getvalue()


def _select_gallery_image(state_key: str, path_str: str) -> None:
    st.session_state[state_key] = path_str


def _render_visual_gallery_picker(
    saved: list[Path],
    state_key: str,
    key_prefix: str,
    columns: int = 4,
) -> Path | None:
    """Renders a scrollable thumbnail grid so users pick saved images visually."""
    if not saved:
        return None

    valid_strs = [str(p) for p in saved]
    current_str = st.session_state.get(state_key)
    if current_str not in valid_strs:
        current_str = valid_strs[0]
        st.session_state[state_key] = current_str

    st.caption("Choose a saved image")
    with st.container(height=320, border=True):
        grid = st.grid(columns, gap="small")
        for idx, img_path in enumerate(saved):
            p_str = str(img_path)
            is_selected = p_str == current_str
            try:
                thumb = _make_thumbnail_bytes(p_str, img_path.stat().st_mtime)
            except Exception:
                continue
            with grid.cell():
                st.image(thumb, alt=f"Saved image thumbnail {img_path.name}", width="stretch")
                if is_selected:
                    st.button(
                        "Selected",
                        icon=":material/check:",
                        type="primary",
                        width="stretch",
                        disabled=True,
                        key=f"{key_prefix}_pick_{idx}_{img_path.name}",
                    )
                else:
                    st.button(
                        "Select",
                        type="secondary",
                        width="stretch",
                        key=f"{key_prefix}_pick_{idx}_{img_path.name}",
                        on_click=_select_gallery_image,
                        args=(state_key, p_str),
                    )

    for img_path in saved:
        if str(img_path) == current_str:
            return img_path
    return saved[0]


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds <= 0:
        return ""
    total_s = int(round(seconds))
    mins, secs = divmod(total_s, 60)
    if mins >= 60:
        hrs, mins = divmod(mins, 60)
        return f" · ETA {hrs}h {mins}m"
    if mins > 0:
        return f" · ETA {mins}m {secs:02d}s"
    return f" · ETA {secs}s"


def _format_download_bar(dp: DownloadProgress) -> str:
    dl_gb = dp.downloaded_bytes / (1024**3)
    tot_gb = dp.total_bytes / (1024**3)
    eta_part = _format_eta(dp.eta_seconds)
    return (
        f"Downloading: {dp.percent:.1f}% "
        f"({dl_gb:.2f} / {tot_gb:.2f} GB · {dp.speed_mb_s:.1f} MB/s{eta_part})"
    )


def _format_result_caption(result, item_index: int | None = None) -> str:
    precision = (
        f"{result.quantize}-bit MLX (Native FP16)"
        if result.quantize is not None
        else get_engine_label(result.model_key)
    )
    face_part = ""
    face_seeds = getattr(result, "face_seeds", None) or []
    if face_seeds:
        if item_index is not None and item_index < len(face_seeds):
            face_part = f" · Face ID: `{face_seeds[item_index]}`"
        elif len(face_seeds) == 1:
            face_part = f" · Face ID: `{face_seeds[0]}`"
    return (
        f"Model: `{result.model_key}` ({precision}) · "
        f"{result.width}x{result.height} · {result.steps} steps · "
        f"Seed: `{result.seed}`{face_part} · Time: {result.elapsed_seconds}s"
    )


def _lock_face_id(face_id: int) -> None:
    st.session_state["t2i_face_variety"] = "locked"
    st.session_state["t2i_locked_face_seed"] = int(face_id)
    st.session_state["t2v_face_variety"] = "locked"
    st.session_state["t2v_locked_face_seed"] = int(face_id)
    st.toast(f"Locked Face ID {face_id} for consistent character generations!")


def _open_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


def _extract_video_frame_png(video_path: Path, *, last: bool = True) -> bytes:
    """Extracts the last (or first) frame of a saved MP4 as RGB PNG bytes."""
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if last and total > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
            ok, bgr = cap.read()
            if not ok and last and total > 2:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 2))
                ok, bgr = cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, format="PNG")
                return buf.getvalue()
        finally:
            cap.release()
    except Exception:
        pass

    import imageio

    with imageio.get_reader(str(video_path)) as reader:
        frame = None
        for f in reader:
            frame = f
            if not last:
                break
        if frame is None:
            raise RuntimeError(f"Could not decode frames from {video_path.name}")
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="PNG")
        return buf.getvalue()


def _send_video_frame_to_t2v(video_path_str: str) -> None:
    """Extracts the final frame of a generated video and loads it to continue/extend in Text-to-Video."""
    vid_path = Path(video_path_str)
    try:
        frame_bytes = _extract_video_frame_png(vid_path, last=True)
    except Exception as exc:
        st.toast(f"Could not extract frame: {exc}")
        return
    _send_image_to_t2v(frame_bytes, f"{vid_path.stem}_last_frame.png")


def _send_video_frame_to_i2i(video_path_str: str) -> None:
    """Extracts the final frame of a generated video and loads it into Image-to-Image."""
    vid_path = Path(video_path_str)
    try:
        frame_bytes = _extract_video_frame_png(vid_path, last=True)
    except Exception as exc:
        st.toast(f"Could not extract frame: {exc}")
        return
    _send_image_to_i2i(frame_bytes, f"{vid_path.stem}_frame.png")


def _roll_face_id(state_key: str) -> None:
    st.session_state[state_key] = random.randint(1, 2**31 - 1)


def _render_face_identity_control(prefix: str) -> tuple[str, int | None]:
    mode_key = f"{prefix}_face_variety"
    seed_key = f"{prefix}_locked_face_seed"
    if st.session_state.get(mode_key) not in FACE_VARIETY_MODES:
        st.session_state[mode_key] = "auto"

    c_mode, c_id, c_roll = st.columns([2.2, 1.3, 0.9], vertical_alignment="bottom")
    with c_mode:
        face_mode = st.selectbox(
            "Face Identity (Anti-Same-Face)",
            options=list(FACE_VARIETY_MODES.keys()),
            format_func=lambda k: FACE_VARIETY_MODES[k],
            key=mode_key,
        )

    locked_seed: int | None = None
    if face_mode == "locked":
        with c_id:
            locked_seed = int(
                st.number_input(
                    "Face ID",
                    min_value=1,
                    max_value=2**31 - 1,
                    step=1,
                    key=seed_key,
                )
            )
        with c_roll:
            st.button(
                "New ID",
                icon=":material/shuffle:",
                width="stretch",
                key=f"{prefix}_roll_face_btn",
                on_click=_roll_face_id,
                args=(seed_key,),
            )
        st.caption(
            "Reuses the same anatomical facial profile across runs, batches, and videos for character consistency."
        )
    elif face_mode == "auto":
        st.caption(
            "Each human image/batch item gets distinct bone structure, eye geometry, nose, brows & natural skin texture (auto-skipped for non-human scenes)."
        )
    else:
        st.caption("Face diversity off — uses your prompt text as-is.")

    return face_mode, locked_seed


def _render_body_type_control(prefix: str) -> str:
    body_key = f"{prefix}_body_type"
    if st.session_state.get(body_key) not in BODY_TYPE_OPTIONS:
        st.session_state[body_key] = "auto"

    body_type = st.selectbox(
        "Body Type",
        options=list(BODY_TYPE_OPTIONS.keys()),
        format_func=lambda k: BODY_TYPE_OPTIONS[k],
        key=body_key,
    )
    if body_type == "full_body":
        st.caption(
            "Enforces head-to-toe Full Body framing (including legs & footwear). "
            "Tip: 3:4 or 9:16 portrait gives extra vertical room."
        )
    elif body_type == "half_body":
        st.caption("Enforces waist-up Half Body medium portrait framing.")
    return str(body_type)


def _append_prompt_style(prompt_key: str, suffix: str) -> None:
    current = st.session_state.get(prompt_key, "").strip()
    if not current:
        st.session_state[prompt_key] = suffix.lstrip(", ")
    elif suffix.lstrip(", ") not in current:
        st.session_state[prompt_key] = current.rstrip(",") + suffix
    if "_persisted_prompts" in st.session_state and prompt_key in (
        "t2i_prompt",
        "i2i_prompt",
        "t2v_prompt",
    ):
        st.session_state["_persisted_prompts"][prompt_key] = st.session_state[prompt_key]


def _apply_random_preset() -> None:
    preset = pick_random_preset(exclude_name=st.session_state.get("last_preset_name"))
    st.session_state["last_preset_name"] = preset["name"]
    for key, _title, _ph in BUILDER_FIELDS:
        st.session_state[f"t2i_field_{key}"] = preset.get(key) or None
    if "_persisted_prompts" in st.session_state:
        st.session_state["_persisted_prompts"]["t2i_fields"] = {
            key: preset.get(key, "") for key, _title, _ph in BUILDER_FIELDS
        }
    st.toast(f"Loaded preset: {preset['name']}")


def _clear_builder_fields() -> None:
    for key, _title, _ph in BUILDER_FIELDS:
        st.session_state[f"t2i_field_{key}"] = None
    if "_persisted_prompts" in st.session_state:
        st.session_state["_persisted_prompts"]["t2i_fields"] = {
            key: "" for key, _title, _ph in BUILDER_FIELDS
        }
    st.session_state["last_preset_name"] = None


def _apply_random_video_preset() -> None:
    preset = pick_random_video_preset(
        exclude_name=st.session_state.get("last_video_preset_name")
    )
    st.session_state["last_video_preset_name"] = preset["name"]
    for key, _title, _ph in VIDEO_BUILDER_FIELDS:
        st.session_state[f"t2v_field_{key}"] = preset.get(key) or None
    if "_persisted_prompts" in st.session_state:
        st.session_state["_persisted_prompts"]["t2v_fields"] = {
            key: preset.get(key, "") for key, _title, _ph in VIDEO_BUILDER_FIELDS
        }
    st.toast(f"Loaded video preset: {preset['name']}")


def _clear_video_builder_fields() -> None:
    for key, _title, _ph in VIDEO_BUILDER_FIELDS:
        st.session_state[f"t2v_field_{key}"] = None
    if "_persisted_prompts" in st.session_state:
        st.session_state["_persisted_prompts"]["t2v_fields"] = {
            key: "" for key, _title, _ph in VIDEO_BUILDER_FIELDS
        }
    st.session_state["last_video_preset_name"] = None


def _send_image_to_i2i(img_bytes: bytes, name: str) -> None:
    """Stores the chosen image and switches straight to the Image-to-Image page."""
    st.session_state["i2i_source_image"] = {
        "bytes": img_bytes,
        "name": name,
    }
    st.session_state["i2i_source_mode"] = "Sent from Text-to-Image / Gallery"
    st.session_state["active_page"] = "Image-to-Image"
    st.toast(f"Loaded {name} into Image-to-Image!")


def _send_image_to_t2v(img_bytes: bytes, name: str) -> None:
    """Stores the chosen image for Image-to-Video animation and switches to Text-to-Video."""
    st.session_state["t2v_source_image"] = {
        "bytes": img_bytes,
        "name": name,
    }
    st.session_state["t2v_use_source_image"] = True
    st.session_state["t2v_source_mode"] = "Sent from Image Studio"
    st.session_state["active_page"] = "Text-to-Video"
    st.toast(f"Loaded {name} into Text-to-Video!")


def _send_image_path_to_i2i(path_str: str) -> None:
    """Loads an image from disk on demand and sends it to Image-to-Image."""
    img_path = Path(path_str)
    try:
        _send_image_to_i2i(_to_png_bytes(img_path.read_bytes()), img_path.name)
    except Exception as exc:
        st.toast(f"Could not load {img_path.name}: {exc}")


def _send_image_path_to_t2v(path_str: str) -> None:
    """Loads an image from disk on demand and sends it to Text-to-Video."""
    img_path = Path(path_str)
    try:
        _send_image_to_t2v(_to_png_bytes(img_path.read_bytes()), img_path.name)
    except Exception as exc:
        st.toast(f"Could not load {img_path.name}: {exc}")


@st.fragment(run_every=2)
def _render_system_monitor() -> None:
    tel = get_system_telemetry()
    ram_frac = min(1.0, max(0.0, tel["ram_percent"] / 100.0))
    device_label = str(tel.get("device_label") or "LOCAL DEVICE")
    memory_label = str(tel.get("memory_label") or "Memory")
    stats_parts = [
        f"RAM **{tel['ram_used_gb']:.1f}/{tel['ram_total_gb']:.1f} GB** ({tel['ram_percent']:.0f}%)"
    ]
    if tel.get("vram_used_gb") is not None and tel.get("vram_total_gb"):
        stats_parts.append(
            f"VRAM **{tel['vram_used_gb']:.1f}/{tel['vram_total_gb']:.1f} GB**"
        )
    stats_parts.append(f"CPU **{tel['cpu_percent']:.0f}%**")
    with st.container(border=True):
        st.caption(f":material/memory: {device_label}")
        st.markdown(" · ".join(stats_parts))
        st.progress(ram_frac, text=f"{memory_label} {tel['ram_percent']:.0f}% used")
        if tel.get("vram_percent") is not None:
            vram_frac = min(1.0, max(0.0, float(tel["vram_percent"]) / 100.0))
            st.progress(vram_frac, text=f"GPU VRAM {tel['vram_percent']:.0f}% used")
    accel = tel.get("accelerator")
    if accel in {"mlx", "mps"}:
        st.caption("Inference runs on Apple Metal GPU cores (CPU stays low ~10–15%).")
    elif accel == "cuda":
        st.caption("Inference runs on your NVIDIA CUDA GPU with automatic VRAM management.")
    else:
        st.caption("Running on CPU — install CUDA PyTorch on an NVIDIA GPU for fast generation.")


def _render_download_status_card(
    info: dict,
    job,
    manager,
    model_key: str,
    key_prefix: str,
    bg_hint: str,
) -> None:
    dp = job.progress

    if job.status == "completed" and info["cached"]:
        size_gb = info["disk_gb"] if info["disk_gb"] > 0 else info["expected_gb"]
        st.success(f"Verified on disk ({size_gb:.2f} GB) — Ready offline")
        return

    if job.status == "downloading":
        st.progress(
            min(1.0, max(0.0, dp.percent / 100.0)),
            text=_format_download_bar(dp),
        )
        if dp.files_total > 0:
            st.caption(f"Files: {dp.files_done}/{dp.files_total} · Saving to `~/.cache/huggingface/`")
        else:
            st.caption(bg_hint)
        if st.button("Pause Download", width="stretch", key=f"{key_prefix}_pause_{model_key}"):
            manager.pause(model_key)
            st.rerun()
        return

    if job.status == "paused":
        dl_gb = dp.downloaded_bytes / (1024**3)
        tot_gb = dp.total_bytes / (1024**3)
        st.progress(
            min(1.0, max(0.0, dp.percent / 100.0)),
            text=f"Paused at {dp.percent:.1f}% ({dl_gb:.2f} / {tot_gb:.2f} GB)",
        )
        if st.button(
            "Resume Download",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_resume_{model_key}",
        ):
            manager.start(model_key)
            st.rerun()
        return

    if job.status == "error":
        st.error(f"Download error: {job.error}")
        if st.button("Retry Download", width="stretch", key=f"{key_prefix}_retry_{model_key}"):
            manager.start(model_key)
            st.rerun()
        return

    if info["disk_bytes"] > 0:
        st.progress(
            min(1.0, max(0.0, dp.percent / 100.0)),
            text=f"Partial on disk: {info['disk_gb']:.2f} / {info['expected_gb']:.1f} GB ({dp.percent:.1f}%)",
        )
        if st.button(
            "Resume Download",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_resume_idle_{model_key}",
        ):
            manager.start(model_key)
            st.rerun()
    else:
        st.warning(
            f"Not downloaded yet (~{info['expected_gb']:.1f} GB one-time download)."
        )
        if st.button(
            "Download Model Now",
            type="primary",
            width="stretch",
            key=f"{key_prefix}_start_{model_key}",
        ):
            manager.start(model_key)
            st.rerun()


@st.fragment(run_every=1)
def _render_model_download_panel(model_key: str) -> None:
    _render_download_status_card(
        info=get_model_disk_info(model_key),
        job=download_manager.get_status(model_key),
        manager=download_manager,
        model_key=model_key,
        key_prefix="dl",
        bg_hint="Downloading in background — safe to switch pages or use DreamShaper 8.",
    )


@st.fragment(run_every=1)
def _render_video_download_panel(model_key: str) -> None:
    _render_download_status_card(
        info=get_video_model_disk_info(model_key),
        job=video_download_manager.get_status(model_key),
        manager=video_download_manager,
        model_key=model_key,
        key_prefix="vdl",
        bg_hint="Downloading Wan 2.2 in background — Pause / Resume supported.",
    )


def _render_sidebar() -> tuple[str, int | None, str, int]:
    with st.sidebar:
        st.header("Inspector", icon=":material/tune:")
        _render_system_monitor()

        available_models = get_available_model_keys()
        if st.session_state.get("sidebar_model_key") not in available_models:
            st.session_state["sidebar_model_key"] = available_models[0]

        model_key = st.selectbox(
            "Model",
            options=available_models,
            format_func=format_model_label,
            key="sidebar_model_key",
        )
        spec = MODEL_SPECS[model_key]
        st.caption(spec["description"])

        _render_model_download_panel(model_key)

        quantize: int | None = None
        scheduler_key = "dpmpp_karras"

        if spec["backend"] == "mflux":
            if spec.get("prequantized"):
                quantize = int(spec["quantize_bits"])
                st.caption(":material/bolt: 4-bit Pre-Quantized · Native Apple Silicon MLX")
            else:
                quantize = st.selectbox(
                    "Quantization",
                    options=QUANTIZE_OPTIONS,
                    index=0,
                    format_func=lambda q: QUANTIZE_LABELS[q],
                    key="sidebar_quantize",
                )
        else:
            st.caption(f":material/bolt: PyTorch Diffusers · {get_engine_label(model_key)}")
            if spec.get("supports_scheduler_switch", True):
                scheduler_key = st.selectbox(
                    "Sampler / Scheduler",
                    options=list(DIFFUSERS_SCHEDULERS.keys()),
                    format_func=lambda k: DIFFUSERS_SCHEDULERS[k],
                    key="sidebar_scheduler",
                )

        batch_size = int(
            st.selectbox(
                "Batch Size (images per prompt)",
                options=[1, 2, 4],
                index=0,
                key="sidebar_batch_size",
            )
        )

        if st.button(
            "Unload Model from Memory",
            icon=":material/memory:",
            width="stretch",
            key="sidebar_unload",
        ):
            clear_model_cache()
            st.toast("Model unloaded and GPU cache cleared.")

        storage_exp = st.expander(
            "Model Storage Overview",
            icon=":material/hard_drive:",
            on_change="rerun",
        )
        if storage_exp.open:
            with storage_exp:
                for k in available_models:
                    st.caption(format_model_label(k))

        st.caption(f"Outputs saved under `{OUTPUT_IMAGES_DIR}/`.")
    return model_key, quantize, scheduler_key, batch_size


def _render_generation_controls(
    prefix: str, model_key: str
) -> tuple[int, int, int, int | None, str | None, float | None]:
    spec = MODEL_SPECS[model_key]
    preset_names = list(ASPECT_PRESETS.keys())
    default_preset = spec.get("default_preset", preset_names[0])
    default_idx = (
        preset_names.index(default_preset) if default_preset in preset_names else 0
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        preset_name = st.selectbox(
            "Aspect Ratio & Size",
            options=preset_names,
            index=default_idx,
            key=f"{prefix}_preset_{model_key}",
        )
    width, height = ASPECT_PRESETS[preset_name]

    with c2:
        steps = st.slider(
            "Inference Steps",
            min_value=int(spec["min_steps"]),
            max_value=int(spec["max_steps"]),
            value=int(spec["default_steps"]),
            key=f"{prefix}_steps_{model_key}",
        )
    if model_key in {"z-image-turbo-4bit", "z-image-turbo-diffusers"} and int(steps) > 11:
        st.caption(
            "Tip: Z-Image Turbo is distilled for **8–10 steps** (9 is optimal for sharpest prompt accuracy)."
        )

    negative_prompt: str | None = None
    guidance_scale: float | None = None
    if spec.get("supports_negative_prompt"):
        negative_prompt = st.text_input(
            "Negative Prompt (things to avoid)",
            value=DEFAULT_NEGATIVE_PROMPT,
            key=f"{prefix}_neg_prompt",
        )

    with st.expander("Custom Dimensions, Seed & Guidance", icon=":material/tune:"):
        d1, d2 = st.columns(2)
        with d1:
            width = st.number_input(
                "Width (px)",
                min_value=MIN_DIMENSION,
                max_value=MAX_DIMENSION,
                value=width,
                step=16,
                key=f"{prefix}_width_{model_key}_{preset_name}",
            )
        with d2:
            height = st.number_input(
                "Height (px)",
                min_value=MIN_DIMENSION,
                max_value=MAX_DIMENSION,
                value=height,
                step=16,
                key=f"{prefix}_height_{model_key}_{preset_name}",
            )

        if spec.get("supports_negative_prompt"):
            guidance_scale = st.slider(
                "Guidance Scale (CFG)",
                min_value=1.0,
                max_value=15.0,
                value=float(spec.get("default_guidance") or 7.5),
                step=0.5,
                key=f"{prefix}_cfg_{model_key}",
            )

        s1, s2 = st.columns([1, 2], vertical_alignment="bottom")
        with s1:
            use_random_seed = st.toggle(
                "Random Seed",
                value=True,
                key=f"{prefix}_random_seed",
            )
        with s2:
            seed_val: int | None = None
            if not use_random_seed:
                seed_val = int(
                    st.number_input(
                        "Seed",
                        min_value=0,
                        max_value=2**31 - 1,
                        value=42,
                        step=1,
                        key=f"{prefix}_seed_input",
                    )
                )

    return int(width), int(height), int(steps), seed_val, negative_prompt, guidance_scale


def _render_style_chips(prefix: str, prompt_key: str) -> None:
    st.caption("Quick style boosters:")
    with st.container(horizontal=True):
        for idx, (label, suffix) in enumerate(STYLE_PRESETS.items()):
            st.button(
                label,
                icon=":material/add:",
                key=f"{prefix}_style_{idx}",
                on_click=_append_prompt_style,
                args=(prompt_key, suffix),
            )


def _render_result_panel(result, prefix: str) -> None:
    items = result.images if result.images else [(result.path, result.image_bytes)]
    face_seeds = getattr(result, "face_seeds", None) or []
    prompts_used = getattr(result, "prompts_used", None) or []

    if len(items) == 1:
        out_path, img_bytes = items[0]
        st.image(
            img_bytes,
            caption=out_path.name,
            alt=f"Generated image {out_path.name}",
            width="stretch",
        )
        st.caption(_format_result_caption(result, item_index=0))
        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                "Download PNG",
                icon=":material/download:",
                data=img_bytes,
                file_name=out_path.name,
                mime="image/png",
                on_click="ignore",
                width="stretch",
                key=f"{prefix}_download_btn",
            )
        with b2:
            if prefix == "t2i":
                st.button(
                    "Send to Image-to-Image",
                    icon=":material/auto_fix_high:",
                    width="stretch",
                    key=f"{prefix}_send_to_i2i",
                    on_click=_send_image_to_i2i,
                    args=(img_bytes, out_path.name),
                )
        if prefix == "t2i":
            if face_seeds:
                v_col, lock_col = st.columns(2)
                with v_col:
                    st.button(
                        "Animate Video",
                        icon=":material/movie:",
                        width="stretch",
                        key=f"{prefix}_send_to_t2v",
                        on_click=_send_image_to_t2v,
                        args=(img_bytes, out_path.name),
                    )
                with lock_col:
                    st.button(
                        "Lock This Face",
                        icon=":material/lock:",
                        width="stretch",
                        key=f"{prefix}_lock_face_0",
                        on_click=_lock_face_id,
                        args=(int(face_seeds[0]),),
                    )
            else:
                st.button(
                    "Animate Video",
                    icon=":material/movie:",
                    width="stretch",
                    key=f"{prefix}_send_to_t2v",
                    on_click=_send_image_to_t2v,
                    args=(img_bytes, out_path.name),
                )
    else:
        st.caption(_format_result_caption(result))
        grid = st.grid(2, border=True)
        for idx, (out_path, img_bytes) in enumerate(items):
            with grid.cell():
                item_cap = (
                    f"{out_path.name} · Face ID: {face_seeds[idx]}"
                    if idx < len(face_seeds)
                    else out_path.name
                )
                st.image(
                    img_bytes,
                    caption=item_cap,
                    alt=f"Generated batch image {idx + 1}: {out_path.name}",
                    width="stretch",
                )
                st.download_button(
                    f"Download #{idx + 1}",
                    icon=":material/download:",
                    data=img_bytes,
                    file_name=out_path.name,
                    mime="image/png",
                    on_click="ignore",
                    width="stretch",
                    key=f"{prefix}_download_btn_{idx}",
                )
                if prefix == "t2i":
                    a1, a2 = st.columns(2)
                    with a1:
                        st.button(
                            f"Remix #{idx + 1}",
                            icon=":material/auto_fix_high:",
                            width="stretch",
                            key=f"{prefix}_send_to_i2i_{idx}",
                            on_click=_send_image_to_i2i,
                            args=(img_bytes, out_path.name),
                        )
                    with a2:
                        st.button(
                            f"Video #{idx + 1}",
                            icon=":material/movie:",
                            width="stretch",
                            key=f"{prefix}_send_to_t2v_{idx}",
                            on_click=_send_image_to_t2v,
                            args=(img_bytes, out_path.name),
                        )
                    if idx < len(face_seeds):
                        st.button(
                            f"Lock Face #{idx + 1}",
                            icon=":material/lock:",
                            width="stretch",
                            key=f"{prefix}_lock_face_{idx}",
                            on_click=_lock_face_id,
                            args=(int(face_seeds[idx]),),
                        )

    if prompts_used:
        prompt_exp = st.expander(
            "Final Prompt Sent to Model",
            icon=":material/description:",
            on_change="rerun",
        )
        if prompt_exp.open:
            with prompt_exp:
                for idx, p_txt in enumerate(prompts_used):
                    if len(prompts_used) > 1:
                        fid = f" (Face ID `{face_seeds[idx]}`)" if idx < len(face_seeds) else ""
                        st.caption(f"Image #{idx + 1}{fid}: {p_txt}")
                    else:
                        st.caption(p_txt)


def _run_generation_with_progress(
    generate_fn,
    preview_container=None,
) -> tuple[object | None, str | None]:
    hw = get_hardware_profile()
    hw_short = hw.get("device_label") or "local device"
    progress_bar = st.progress(0.0, text=f"Loading model on {hw_short}...")
    status_text = st.empty()
    streamed_items: list[tuple[Path, bytes]] = []

    def on_progress(step: int, total: int, elapsed: float) -> None:
        frac = min(1.0, max(0.0, step / max(1, total)))
        speed = (step / elapsed) if elapsed > 0 else 0.0
        progress_bar.progress(
            frac,
            text=f"Step {step}/{total} · {elapsed:.1f}s ({speed:.2f} it/s)",
        )
        status_text.caption(f"Running on {hw_short} — step {step} of {total}")

    def on_image(idx: int, total_imgs: int, out_path: Path, img_bytes: bytes) -> None:
        if preview_container is None or total_imgs <= 1:
            return
        streamed_items.append((out_path, img_bytes))
        with preview_container.container():
            st.caption(f"Live Batch Progress: {idx}/{total_imgs} image(s) ready")
            cols = st.columns(2)
            for i, (p, b) in enumerate(streamed_items):
                with cols[i % 2]:
                    st.image(b, caption=p.name, alt=f"Live batch preview {i + 1}", width="stretch")

    try:
        result = generate_fn(on_progress, on_image)
        progress_bar.empty()
        status_text.empty()
        if preview_container is not None:
            preview_container.empty()
        return result, None
    except Exception as exc:
        progress_bar.empty()
        status_text.empty()
        return None, str(exc)


def _ensure_ready_or_start_download(model_key: str) -> bool:
    """Returns True if model is cached and ready; otherwise starts background download."""
    job = download_manager.get_status(model_key)
    if job.status == "completed":
        return True

    if job.status != "downloading":
        download_manager.start(model_key)
    st.info(
        f"**{MODEL_SPECS[model_key]['label']}** is downloading in the background — "
        "watch live progress or **Pause / Resume** in the left sidebar. "
        "You can switch pages or generate with **DreamShaper 8** while it downloads!"
    )
    return False


def _render_builder_dropdown(
    key: str,
    title: str,
    placeholder: str,
    options_map: dict[str, list[str]] = FIELD_OPTIONS,
    key_prefix: str = "t2i_field",
) -> str:
    opts = list(options_map.get(key, []))
    state_key = f"{key_prefix}_{key}"
    cur_val = st.session_state.get(state_key)
    if isinstance(cur_val, str) and cur_val.strip() and cur_val not in opts:
        opts = [cur_val, *opts]

    selected = st.selectbox(
        title,
        options=opts,
        index=None,
        placeholder=placeholder,
        accept_new_options=True,
        key=state_key,
    )
    return str(selected) if selected else ""


def _render_structured_builder(
    heading: str,
    fields: list[tuple[str, str, str]],
    options_map: dict[str, list[str]],
    key_prefix: str,
    preset_state_key: str,
    on_random,
    on_clear,
    rand_btn_key: str,
    clear_btn_key: str,
) -> dict[str, str]:
    header_col, rand_col, clear_col = st.columns([2.2, 1.3, 1.0], vertical_alignment="bottom")
    with header_col:
        st.markdown(f"#### {heading}")
    with rand_col:
        st.button(
            "Random Preset",
            icon=":material/shuffle:",
            width="stretch",
            key=rand_btn_key,
            on_click=on_random,
        )
    with clear_col:
        st.button(
            "Clear Fields",
            icon=":material/delete_sweep:",
            width="stretch",
            key=clear_btn_key,
            on_click=on_clear,
        )

    if st.session_state.get(preset_state_key):
        st.caption(
            f"Active preset: **{st.session_state[preset_state_key]}** (editable below)"
        )

    values: dict[str, str] = {}
    top_key, top_title, top_ph = fields[0]
    values[top_key] = _render_builder_dropdown(
        top_key, top_title, top_ph, options_map=options_map, key_prefix=key_prefix
    )

    remaining_fields = fields[1:]
    for row_start in range(0, len(remaining_fields), 2):
        row_fields = remaining_fields[row_start : row_start + 2]
        if len(row_fields) == 1:
            key, title, placeholder = row_fields[0]
            values[key] = _render_builder_dropdown(
                key, title, placeholder, options_map=options_map, key_prefix=key_prefix
            )
        else:
            c1, c2 = st.columns(2)
            for col, (key, title, placeholder) in zip((c1, c2), row_fields):
                with col:
                    values[key] = _render_builder_dropdown(
                        key, title, placeholder, options_map=options_map, key_prefix=key_prefix
                    )
    return values


def _render_priority_control(
    prefix: str,
    options: dict[str, str],
    values: dict[str, str],
    extra_text: str,
    *,
    enabled: bool = True,
    excluded_keys: tuple[str, ...] = (),
) -> tuple[list[str], str]:
    """High Priority picker: sections the model must follow exactly + strength level."""
    memory = st.session_state.setdefault("_priority_memory", {})
    sel_key = f"{prefix}_priority_fields"
    lvl_key = f"{prefix}_priority_level"
    if sel_key not in st.session_state:
        st.session_state[sel_key] = [k for k in memory.get(sel_key, []) if k in options]
    if lvl_key not in st.session_state or st.session_state[lvl_key] not in PRIORITY_LEVELS:
        st.session_state[lvl_key] = memory.get(lvl_key, DEFAULT_PRIORITY_LEVEL)

    sel_col, lvl_col = st.columns([2.3, 1.2])
    with sel_col:
        selected = st.multiselect(
            "High Priority (must follow exactly)",
            options=list(options.keys()),
            format_func=lambda k: options.get(k, k),
            placeholder="Pick sections the model must nail (Clothes, Background, Camera...)",
            help=(
                "Selected sections are moved right after the subject, get stronger prompt weight "
                "(real (text:1.3) CLIP attention on DreamShaper 8, emphasis sentences on "
                "Z-Image / FLUX / Wan 2.2), and add matching auto negative terms where supported."
            ),
            key=sel_key,
            disabled=not enabled,
        )
    with lvl_col:
        level = st.selectbox(
            "Priority Strength",
            options=list(PRIORITY_LEVELS.keys()),
            format_func=lambda k: PRIORITY_LEVELS[k]["label"].split(" (")[0],
            help="; ".join(v["label"] for v in PRIORITY_LEVELS.values()),
            key=lvl_key,
            disabled=not enabled,
        )
    memory[sel_key] = list(selected)
    memory[lvl_key] = level

    if not enabled:
        st.caption("High Priority needs Smart Prompt Accuracy enabled.")
        return [], level

    filled = {**values, PRIORITY_EXTRA_KEY: extra_text or ""}
    ignored = [
        options[k]
        for k in selected
        if k in excluded_keys or not str(filled.get(k) or "").strip()
    ]
    if ignored:
        st.caption(f"Ignored (empty or not used here): {', '.join(ignored)}")
    return list(selected), level


def _apply_single_fix_state(
    prefix: str,
    field_prefix: str,
    persisted_fields_key: str,
    prompt_key: str,
    model_key: str,
    fix: dict,
) -> None:
    cur_fields = {
        k: (st.session_state.get(f"{field_prefix}_{k}") or "")
        for k in (fix.get("field_updates") or {})
    }
    cur_extra = str(st.session_state.get(prompt_key) or "")
    new_fields, new_extra = apply_conflict_fix_to_values(cur_fields, cur_extra, fix)
    for k, v in new_fields.items():
        st.session_state[f"{field_prefix}_{k}"] = v or None
        if "_persisted_prompts" in st.session_state:
            st.session_state["_persisted_prompts"].setdefault(persisted_fields_key, {})[k] = v
    if new_extra != cur_extra:
        st.session_state[prompt_key] = new_extra
        if "_persisted_prompts" in st.session_state:
            st.session_state["_persisted_prompts"][prompt_key] = new_extra

    state_updates = fix.get("state_updates") or {}
    if "body_type" in state_updates:
        st.session_state[f"{prefix}_body_type"] = state_updates["body_type"]
    if "aspect_preset" in state_updates and model_key:
        st.session_state[f"{prefix}_preset_{model_key}"] = state_updates["aspect_preset"]
    if "video_aspect_preset" in state_updates:
        st.session_state["t2v_aspect_preset"] = state_updates["video_aspect_preset"]
    if "remove_priority" in state_updates:
        to_remove = set(state_updates["remove_priority"])
        sel_key = f"{prefix}_priority_fields"
        updated_prio = [k for k in (st.session_state.get(sel_key) or []) if k not in to_remove]
        st.session_state[sel_key] = updated_prio
        if "_priority_memory" in st.session_state:
            st.session_state["_priority_memory"][sel_key] = list(updated_prio)


def _apply_conflict_fix(
    prefix: str,
    field_prefix: str,
    persisted_fields_key: str,
    prompt_key: str,
    model_key: str,
    fix: dict,
) -> None:
    """Applies a single 1-click prompt conflict resolution in session state."""
    _apply_single_fix_state(
        prefix, field_prefix, persisted_fields_key, prompt_key, model_key, fix
    )
    st.toast(f"Resolved: {fix['label']}")


def _apply_all_conflict_fixes(
    prefix: str,
    field_prefix: str,
    persisted_fields_key: str,
    prompt_key: str,
    model_key: str,
    conflicts: list[dict],
) -> None:
    """Applies the primary recommended fix for every active prompt conflict."""
    count = 0
    for conflict in conflicts:
        fixes = conflict.get("fixes") or []
        if not fixes:
            continue
        _apply_single_fix_state(
            prefix, field_prefix, persisted_fields_key, prompt_key, model_key, fixes[0]
        )
        count += 1
    if count:
        st.toast(f"Auto-resolved {count} prompt conflict{'s' if count > 1 else ''}!")


def _render_conflict_resolver(
    prefix: str,
    field_prefix: str,
    persisted_fields_key: str,
    prompt_key: str,
    conflicts: list[dict],
    *,
    model_key: str = "",
) -> None:
    """Renders detected prompt conflicts with inline 1-click Resolve & Auto-Fix All actions."""
    if not conflicts:
        return
    with st.container(border=True):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(
                f"{len(conflicts)} prompt conflict{'s' if len(conflicts) > 1 else ''}",
                icon=":material/warning:",
                color="orange",
            )
            if len(conflicts) >= 2:
                st.button(
                    "Auto-Fix All",
                    icon=":material/auto_fix_high:",
                    type="primary",
                    key=f"{prefix}_fix_all_conflicts",
                    on_click=_apply_all_conflict_fixes,
                    args=(
                        prefix,
                        field_prefix,
                        persisted_fields_key,
                        prompt_key,
                        model_key,
                        conflicts,
                    ),
                )
        for c_idx, conflict in enumerate(conflicts):
            st.warning(conflict["message"], icon=":material/warning:")
            fixes = conflict.get("fixes") or []
            if fixes:
                with st.container(horizontal=True):
                    for f_idx, fix in enumerate(fixes):
                        st.button(
                            fix["label"],
                            icon=fix.get("icon"),
                            type="secondary",
                            key=f"{prefix}_fix_{conflict['id']}_{fix['id']}_{c_idx}_{f_idx}",
                            on_click=_apply_conflict_fix,
                            args=(
                                prefix,
                                field_prefix,
                                persisted_fields_key,
                                prompt_key,
                                model_key,
                                fix,
                            ),
                        )


def _render_prompt_builder() -> dict[str, str]:
    return _render_structured_builder(
        heading="Prompt Builder",
        fields=BUILDER_FIELDS,
        options_map=FIELD_OPTIONS,
        key_prefix="t2i_field",
        preset_state_key="last_preset_name",
        on_random=_apply_random_preset,
        on_clear=_clear_builder_fields,
        rand_btn_key="t2i_random_preset_btn",
        clear_btn_key="t2i_clear_fields_btn",
    )


def _render_video_prompt_builder() -> dict[str, str]:
    return _render_structured_builder(
        heading="Video Prompt Builder",
        fields=VIDEO_BUILDER_FIELDS,
        options_map=VIDEO_FIELD_OPTIONS,
        key_prefix="t2v_field",
        preset_state_key="last_video_preset_name",
        on_random=_apply_random_video_preset,
        on_clear=_clear_video_builder_fields,
        rand_btn_key="t2v_random_preset_btn",
        clear_btn_key="t2v_clear_fields_btn",
    )


def _render_t2i_page(
    model_key: str,
    quantize: int | None,
    scheduler_key: str,
    batch_size: int,
) -> None:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        width, height, steps, seed_val, neg_prompt, cfg = _render_generation_controls(
            "t2i", model_key
        )
        face_variety, locked_face_seed = _render_face_identity_control("t2i")
        body_type = _render_body_type_control("t2i")

        prompt_mode = st.segmented_control(
            "Prompt Mode",
            options=["Prompt Builder", "Direct Custom Prompt"],
            default="Prompt Builder",
            selection_mode="single",
            required=True,
            key="t2i_prompt_mode",
        )

        if prompt_mode == "Prompt Builder":
            builder_values = _render_prompt_builder()
            accurate_mode = st.toggle(
                "Smart Prompt Accuracy (natural sentences, front-loaded subject/action & auto-conflict fix)",
                value=True,
                key="t2i_accurate_prompt_mode",
            )
            extra_prompt = st.text_area(
                "Extra Details / Custom Prompt (prioritized right after subject & action)",
                placeholder="Any specific details, props, camera angle, or mood to highlight...",
                height=90,
                key="t2i_prompt",
            )
            st.session_state["_persisted_prompts"]["t2i_fields"] = dict(builder_values)
            st.session_state["_persisted_prompts"]["t2i_prompt"] = extra_prompt
            _render_style_chips("t2i", "t2i_prompt")
            priority_fields, priority_level = _render_priority_control(
                "t2i",
                IMAGE_PRIORITY_OPTIONS,
                builder_values,
                extra_prompt,
                enabled=bool(accurate_mode),
            )

            final_prompt = (
                build_accurate_prompt(
                    builder_values,
                    extra_prompt,
                    model_key=model_key,
                    priority_fields=priority_fields,
                    priority_level=priority_level,
                )
                if accurate_mode
                else build_combined_prompt(builder_values, extra_prompt)
            )
            if priority_fields and neg_prompt is not None:
                prio_neg = build_priority_negative_prompt(builder_values, priority_fields)
                if prio_neg:
                    neg_prompt = merge_negative_prompts(neg_prompt, prio_neg)
                    st.caption(f"Auto priority negatives added: {prio_neg}")
            t2i_conflicts = detect_prompt_conflicts_detailed(
                builder_values,
                extra_prompt,
                priority_fields=priority_fields,
                body_type=body_type,
                width=width,
                height=height,
            )
            _render_conflict_resolver(
                "t2i",
                "t2i_field",
                "t2i_fields",
                "t2i_prompt",
                t2i_conflicts,
                model_key=model_key,
            )
        else:
            builder_values = dict(
                st.session_state["_persisted_prompts"].get("t2i_fields") or {}
            )
            accurate_mode = False
            priority_fields = []
            priority_level = DEFAULT_PRIORITY_LEVEL
            extra_prompt = st.text_area(
                "Direct Custom Prompt (100% literal — Prompt Builder dropdowns ignored)",
                placeholder="Write your exact prompt here — nothing from Prompt Builder dropdowns will be prepended...",
                height=140,
                key="t2i_prompt",
            )
            st.caption(
                "100% literal prompt mode — saved Prompt Builder dropdowns are preserved and ignored here."
            )
            if model_key == "dreamshaper-8":
                st.caption(
                    "Tip: DreamShaper 8 supports real prompt weighting — wrap words like "
                    "`(red dress:1.3)` to emphasize or `(hat:0.8)` to soften."
                )
            st.session_state["_persisted_prompts"]["t2i_prompt"] = extra_prompt
            _render_style_chips("t2i", "t2i_prompt")
            final_prompt = (extra_prompt or "").strip()

        if final_prompt and body_type != "auto":
            final_prompt = apply_body_type_to_prompt(
                final_prompt, body_type=body_type, model_key=model_key
            )
            if neg_prompt is not None:
                body_neg = build_body_type_negative_prompt(body_type)
                if body_neg:
                    neg_prompt = merge_negative_prompts(neg_prompt, body_neg)

        if final_prompt:
            _render_prompt_preview("PROMPT", final_prompt)
            tok_est = estimate_prompt_tokens(strip_prompt_weights(final_prompt))
            if model_key == "dreamshaper-8":
                mode_note = (
                    "Long-prompt CLIP chunking active (>75 tokens preserved)"
                    if tok_est > 75
                    else "Fits inside single 77-token CLIP window"
                )
                if has_prompt_weights(final_prompt):
                    mode_note += " · Weighted CLIP attention active"
            elif prompt_mode == "Direct Custom Prompt":
                mode_note = "Direct literal prompt"
            elif accurate_mode:
                mode_note = "Natural LLM sentence mode (front-loaded subject & details)"
            else:
                mode_note = "Classic comma-tag mode"
            if prompt_mode == "Prompt Builder" and accurate_mode and priority_fields:
                prio_names = ", ".join(
                    IMAGE_PRIORITY_OPTIONS.get(k, k) for k in priority_fields
                )
                lvl_short = PRIORITY_LEVELS[priority_level]["label"].split(" (")[0]
                mode_note += f" · High Priority: {prio_names} ({lvl_short})"
            st.caption(f"~{tok_est} tokens · {mode_note}")

        generate_btn = st.button(
            "Generate Image",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
            key="t2i_generate_btn",
        )

    with col_right:
        preview_slot = st.empty()

    if generate_btn:
        if not final_prompt:
            st.error("Please fill in at least one Prompt Builder field or enter a custom prompt.")
        else:
            save_kwargs: dict[str, object] = {
                "t2i_fields": builder_values,
                "t2i_prompt": extra_prompt,
            }
            if prompt_mode == "Prompt Builder":
                save_kwargs["t2i_priority_fields"] = priority_fields
                save_kwargs["t2i_priority_level"] = priority_level
            st.session_state["_persisted_prompts"] = save_saved_prompts(**save_kwargs)
            if _ensure_ready_or_start_download(model_key):
                active_art_style = (
                    builder_values.get("art_style", "")
                    if prompt_mode == "Prompt Builder"
                    else ""
                )
                result, err = _run_generation_with_progress(
                    lambda cb, img_cb: generate_image(
                        prompt=final_prompt,
                        model_key=model_key,
                        quantize=quantize,
                        width=width,
                        height=height,
                        steps=steps,
                        seed=seed_val,
                        negative_prompt=neg_prompt,
                        guidance_scale=cfg,
                        batch_size=batch_size,
                        scheduler_key=scheduler_key,
                        face_variety=face_variety,
                        face_seed=locked_face_seed,
                        art_style=active_art_style,
                        progress_callback=cb,
                        image_callback=img_cb,
                    ),
                    preview_container=preview_slot,
                )
                if err:
                    st.error(f"Generation failed: {err}")
                else:
                    st.session_state["last_t2i_result"] = result

    with col_right:
        current = st.session_state.get("last_t2i_result")
        if current:
            _render_result_panel(current, "t2i")
        else:
            _render_empty_canvas("Generated images will appear here", icon=":material/image:")


def _render_i2i_page(
    model_key: str,
    quantize: int | None,
    scheduler_key: str,
    batch_size: int,
) -> None:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        source_bytes: bytes | None = None
        sent_img = st.session_state.get("i2i_source_image")

        source_options = ["Upload Image", "Saved Gallery Image"]
        if sent_img:
            source_options.insert(0, "Sent from Text-to-Image / Gallery")

        if st.session_state.get("i2i_source_mode") not in source_options:
            st.session_state["i2i_source_mode"] = source_options[0]

        source_mode = st.segmented_control(
            "Source Image",
            options=source_options,
            selection_mode="single",
            required=True,
            key="i2i_source_mode",
        )

        if source_mode == "Sent from Text-to-Image / Gallery" and sent_img:
            st.image(
                sent_img["bytes"],
                caption=f"Source: {sent_img['name']}",
                alt=f"Source image {sent_img['name']} for remixing",
                width=260,
            )
            source_bytes = sent_img["bytes"]
            if st.button("Clear Sent Image", icon=":material/close:", key="i2i_clear_sent"):
                st.session_state["i2i_source_image"] = None
                st.rerun()
        elif source_mode == "Saved Gallery Image":
            saved = _list_saved_images()
            if not saved:
                st.info("No saved images yet. Generate or upload one first.")
            else:
                picked = _render_visual_gallery_picker(
                    saved,
                    state_key="i2i_selected_gallery_path",
                    key_prefix="i2i",
                )
                if picked:
                    source_bytes = _to_png_bytes(picked.read_bytes())
                    st.caption("Selected source image:")
                    st.image(
                        source_bytes,
                        alt=f"Selected gallery source image {picked.name}",
                        width=240,
                    )
        else:
            uploaded = st.file_uploader(
                "Upload Source Image",
                type=["png", "jpg", "jpeg", "webp"],
                key="i2i_upload",
            )
            if uploaded is not None:
                source_bytes = _to_png_bytes(uploaded.getvalue())
                st.image(
                    source_bytes,
                    caption=uploaded.name,
                    alt=f"Uploaded source image {uploaded.name}",
                    width=260,
                )

        strength = st.slider(
            "Transformation Strength",
            min_value=0.10,
            max_value=0.95,
            value=0.50,
            step=0.05,
            key="i2i_strength",
            help="Lower stays closer to the original image; higher allows stronger changes.",
        )

        match_aspect = st.toggle(
            "Match Source Image Aspect Ratio (prevents squashed/stretched faces)",
            value=True,
            key="i2i_match_aspect",
        )
        width, height, steps, seed_val, neg_prompt, cfg = _render_generation_controls(
            "i2i", model_key
        )
        eff_width, eff_height = width, height
        if match_aspect and source_bytes is not None:
            target_px = 512 * 512 if model_key == "dreamshaper-8" else 1024 * 1024
            eff_width, eff_height = compute_aspect_matched_dimensions(
                source_bytes, target_pixels=target_px
            )
            st.caption(
                f"Auto-matched output dimensions to source photo: **{eff_width}x{eff_height}**"
            )

        prompt = st.text_area(
            "Remix Prompt",
            placeholder="Transform into a vibrant Studio Ghibli watercolor painting, warm sunlight...",
            height=115,
            key="i2i_prompt",
        )
        st.session_state["_persisted_prompts"]["i2i_prompt"] = prompt
        _render_style_chips("i2i", "i2i_prompt")
        if model_key == "dreamshaper-8":
            st.caption(
                "Tip: DreamShaper 8 supports real prompt weighting — wrap words like "
                "`(watercolor:1.3)` to emphasize or `(dark shadows:0.8)` to soften."
            )

        i2i_memory = st.session_state.setdefault("_priority_memory", {})
        if "i2i_priority_fields" not in st.session_state:
            st.session_state["i2i_priority_fields"] = [
                k
                for k in i2i_memory.get("i2i_priority_fields", [])
                if k in I2I_PRIORITY_OPTIONS
            ]
        if (
            "i2i_priority_level" not in st.session_state
            or st.session_state["i2i_priority_level"] not in PRIORITY_LEVELS
        ):
            st.session_state["i2i_priority_level"] = i2i_memory.get(
                "i2i_priority_level", DEFAULT_PRIORITY_LEVEL
            )

        i2i_p_col, i2i_l_col = st.columns([2.3, 1.2])
        with i2i_p_col:
            i2i_priority_fields = st.multiselect(
                "High Priority Focus (must keep or emphasize)",
                options=list(I2I_PRIORITY_OPTIONS.keys()),
                format_func=lambda k: I2I_PRIORITY_OPTIONS.get(k, k),
                placeholder="Optional: lock face, pose, outfit, background, or boost remix prompt...",
                key="i2i_priority_fields",
            )
        with i2i_l_col:
            i2i_priority_level = st.selectbox(
                "Priority Strength",
                options=list(PRIORITY_LEVELS.keys()),
                format_func=lambda k: PRIORITY_LEVELS[k]["label"].split(" (")[0],
                key="i2i_priority_level",
            )
        i2i_memory["i2i_priority_fields"] = list(i2i_priority_fields)
        i2i_memory["i2i_priority_level"] = i2i_priority_level

        final_i2i_prompt = apply_i2i_priority_to_prompt(
            prompt,
            i2i_priority_fields,
            priority_level=i2i_priority_level,
            model_key=model_key,
        )
        if i2i_priority_fields:
            if neg_prompt is not None:
                i2i_prio_neg = build_i2i_priority_negative_prompt(i2i_priority_fields)
                if i2i_prio_neg:
                    neg_prompt = merge_negative_prompts(neg_prompt, i2i_prio_neg)
                    st.caption(f"Auto priority negatives added: {i2i_prio_neg}")
            if final_i2i_prompt:
                _render_prompt_preview("REMIX PROMPT", final_i2i_prompt)

        remix_btn = st.button(
            "Remix Image",
            icon=":material/auto_fix_high:",
            type="primary",
            width="stretch",
            key="i2i_generate_btn",
        )

    with col_right:
        preview_slot = st.empty()

    if remix_btn:
        if source_bytes is None:
            st.error("Please select or upload a source image.")
        elif not final_i2i_prompt.strip():
            st.error("Please enter a remix prompt.")
        else:
            st.session_state["_persisted_prompts"] = save_saved_prompts(
                i2i_prompt=prompt,
            )
            if _ensure_ready_or_start_download(model_key):
                result, err = _run_generation_with_progress(
                    lambda cb, img_cb: generate_image(
                        prompt=final_i2i_prompt,
                        model_key=model_key,
                        quantize=quantize,
                        width=eff_width,
                        height=eff_height,
                        steps=steps,
                        seed=seed_val,
                        source_image_bytes=source_bytes,
                        image_strength=strength,
                        negative_prompt=neg_prompt,
                        guidance_scale=cfg,
                        batch_size=batch_size,
                        scheduler_key=scheduler_key,
                        progress_callback=cb,
                        image_callback=img_cb,
                    ),
                    preview_container=preview_slot,
                )
                if err:
                    st.error(f"Remix failed: {err}")
                else:
                    st.session_state["last_i2i_result"] = result

    with col_right:
        current = st.session_state.get("last_i2i_result")
        if current:
            _render_result_panel(current, "i2i")
        else:
            _render_empty_canvas("Remixed images will appear here", icon=":material/auto_fix_high:")


@st.fragment(run_every=1)
def _render_video_progress_live() -> None:
    vj = video_job_manager.get_status()
    if vj.status != "running":
        st.rerun()
        return
    pct = min(1.0, max(0.0, vj.percent / 100.0))
    st.progress(
        pct,
        text=f"{vj.stage} · Step {vj.step}/{vj.total_steps} ({vj.percent:.0f}%) · {vj.elapsed_seconds:.0f}s",
    )
    st.caption(
        f"Generating {vj.width}x{vj.height} · {vj.num_frames} frames ({get_video_engine_label(vj.model_key)})..."
    )
    if st.button("Cancel Video Generation", width="stretch", key="t2v_cancel_btn"):
        video_job_manager.cancel()
        st.rerun()


def _render_video_output_panel() -> None:
    vj = video_job_manager.get_status()
    if vj.status == "running":
        _render_video_progress_live()
        return

    if vj.status == "completed" and vj.output_path is not None and vj.output_path.is_file():
        st.video(str(vj.output_path), alt=f"Generated video {vj.output_path.name}")
        face_str = f" · Face ID: `{vj.face_seed}`" if vj.face_seed is not None else ""
        st.caption(
            f"Model: `{vj.model_key}` · {vj.width}x{vj.height} · {vj.num_frames} frames @ 24fps · "
            f"{vj.steps} steps · Seed: `{vj.seed}`{face_str} · Time: {vj.elapsed_seconds}s"
        )
        r1_a, r1_b = st.columns(2)
        with r1_a:
            st.download_button(
                "Download MP4",
                icon=":material/download:",
                data=vj.output_path.read_bytes,
                file_name=vj.output_path.name,
                mime="video/mp4",
                on_click="ignore",
                width="stretch",
                key="t2v_download_btn",
            )
        with r1_b:
            st.button(
                "Continue Video",
                icon=":material/fast_forward:",
                width="stretch",
                key="t2v_continue_video_btn",
                on_click=_send_video_frame_to_t2v,
                args=(str(vj.output_path),),
            )

        r2_a, r2_b = st.columns(2)
        with r2_a:
            st.button(
                "Remix Frame",
                icon=":material/auto_fix_high:",
                width="stretch",
                key="t2v_remix_frame_btn",
                on_click=_send_video_frame_to_i2i,
                args=(str(vj.output_path),),
            )
        with r2_b:
            if vj.face_seed is not None:
                st.button(
                    "Lock This Face",
                    icon=":material/lock:",
                    width="stretch",
                    key="t2v_lock_face_btn",
                    on_click=_lock_face_id,
                    args=(int(vj.face_seed),),
                )
            else:
                st.button(
                    "Open Video Gallery",
                    icon=":material/video_library:",
                    width="stretch",
                    key="t2v_open_vgal_btn",
                    on_click=_open_page,
                    args=("Video Gallery",),
                )

        if vj.face_seed is not None:
            st.button(
                "Open Video Gallery",
                icon=":material/video_library:",
                width="stretch",
                key="t2v_open_vgal_btn_alt",
                on_click=_open_page,
                args=("Video Gallery",),
            )

        if vj.prompt_used:
            v_prompt_exp = st.expander(
                "Final Prompt Sent to Model",
                icon=":material/description:",
                on_change="rerun",
            )
            if v_prompt_exp.open:
                with v_prompt_exp:
                    st.caption(vj.prompt_used)
        return

    if vj.status == "error":
        st.error(f"Video generation failed: {vj.error}")
        return

    if vj.status == "cancelled":
        st.info("Video generation cancelled.")
        return

    saved_videos = _list_saved_videos()
    if saved_videos:
        latest = saved_videos[0]
        st.caption(f"Latest generated video ({len(saved_videos)} total in Video Gallery)")
        st.video(str(latest), alt=f"Latest generated video {latest.name}")
        st.caption(latest.name)
        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                "Download MP4",
                icon=":material/download:",
                data=latest.read_bytes,
                file_name=latest.name,
                mime="video/mp4",
                on_click="ignore",
                width="stretch",
                key="t2v_latest_download_btn",
            )
        with b2:
            st.button(
                f"All Videos ({len(saved_videos)})",
                icon=":material/video_library:",
                width="stretch",
                key="t2v_latest_open_vgal_btn",
                on_click=_open_page,
                args=("Video Gallery",),
            )
    else:
        _render_empty_canvas("Generated videos will appear here", icon=":material/movie:")


def _render_t2v_page() -> None:
    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        video_model_keys = get_available_video_model_keys()
        if st.session_state.get("t2v_model_key") not in video_model_keys:
            st.session_state["t2v_model_key"] = video_model_keys[0]
        video_model_key = st.selectbox(
            "Video Model",
            options=video_model_keys,
            format_func=format_video_model_label,
            key="t2v_model_key",
        )
        spec = VIDEO_MODEL_SPECS[video_model_key]
        st.caption(spec["description"])
        _render_video_download_panel(video_model_key)

        aspect_names = list(VIDEO_ASPECT_PRESETS.keys())
        duration_names = list(VIDEO_DURATION_PRESETS.keys())

        c1, c2, c3 = st.columns([1.4, 1.3, 1.0])
        with c1:
            aspect_name = st.selectbox(
                "Resolution & Aspect",
                options=aspect_names,
                index=1,
                key="t2v_aspect_preset",
            )
        with c2:
            duration_name = st.selectbox(
                "Clip Length (24fps)",
                options=duration_names,
                index=1,
                key="t2v_duration_preset",
            )
        with c3:
            steps = st.slider(
                "Steps",
                min_value=int(spec["min_steps"]),
                max_value=int(spec["max_steps"]),
                value=int(spec["default_steps"]),
                key="t2v_steps",
            )

        width, height = VIDEO_ASPECT_PRESETS[aspect_name]
        if int(width) * int(height) < 832 * 480:
            st.caption(
                "Preview resolution (640x384) blurs faces due to Wan 2.2's 16x spatial compression — "
                "use **832x480**, **1280x704**, or **704x1280** for realistic faces."
            )
        elif int(width) * int(height) < 1280 * 704:
            st.caption(
                "Tip: For maximum facial realism on portraits, switch to **16:9 HD 720p (1280x704)** "
                "or **9:16 HD 720p Portrait (704x1280)** — Wan 2.2's native training resolution."
            )
        num_frames = VIDEO_DURATION_PRESETS[duration_name]
        planned_segments = plan_video_segments(int(num_frames))
        if len(planned_segments) > 1:
            approx_secs = int(num_frames) / max(1, int(spec.get("fps", 24)))
            seg_str = " + ".join(str(s) for s in planned_segments)
            st.info(
                f"Multi-clip seamless chaining: **{len(planned_segments)} clips** "
                f"({seg_str} frames → ~{approx_secs:.1f}s @ 24fps · {len(planned_segments) * int(steps)} total denoising steps)."
            )

        realism_boost = st.toggle(
            "Realism Boost (balanced highlight exposure, natural skin texture & Wan 2.2 anti-overexposure filter)",
            value=True,
            key="t2v_realism_boost",
        )

        source_bytes: bytes | None = None
        sent_img = st.session_state.get("t2v_source_image")
        with st.expander(
            "Animate Reference Image (Optional Image-to-Video)",
            icon=":material/image:",
            expanded=bool(st.session_state.get("t2v_use_source_image")),
        ):
            use_ref = st.toggle(
                "Animate an image instead of pure text-to-video",
                key="t2v_use_source_image",
            )
            if use_ref:
                source_options = ["Upload Image", "Saved Gallery Image"]
                if sent_img:
                    source_options.insert(0, "Sent from Image Studio")
                if st.session_state.get("t2v_source_mode") not in source_options:
                    st.session_state["t2v_source_mode"] = source_options[0]

                source_mode = st.segmented_control(
                    "Reference Image Source",
                    options=source_options,
                    selection_mode="single",
                    required=True,
                    key="t2v_source_mode",
                )
                if source_mode == "Sent from Image Studio" and sent_img:
                    st.image(
                        sent_img["bytes"],
                        caption=f"Source: {sent_img['name']}",
                        alt=f"Reference frame {sent_img['name']} for video animation",
                        width=240,
                    )
                    source_bytes = sent_img["bytes"]
                    if st.button("Clear Sent Image", icon=":material/close:", key="t2v_clear_sent"):
                        st.session_state["t2v_source_image"] = None
                        st.session_state["t2v_use_source_image"] = False
                        st.rerun()
                elif source_mode == "Saved Gallery Image":
                    saved = _list_saved_images()
                    if not saved:
                        st.info("No saved images yet.")
                    else:
                        picked = _render_visual_gallery_picker(
                            saved,
                            state_key="t2v_selected_gallery_path",
                            key_prefix="t2v",
                        )
                        if picked:
                            source_bytes = _to_png_bytes(picked.read_bytes())
                            st.caption("Selected reference frame:")
                            st.image(
                                source_bytes,
                                alt=f"Selected reference frame {picked.name}",
                                width=240,
                            )
                else:
                    uploaded = st.file_uploader(
                        "Upload Starting Frame",
                        type=["png", "jpg", "jpeg", "webp"],
                        key="t2v_upload",
                    )
                    if uploaded is not None:
                        source_bytes = _to_png_bytes(uploaded.getvalue())
                        st.image(
                            source_bytes,
                            caption=uploaded.name,
                            alt=f"Uploaded starting frame {uploaded.name}",
                            width=240,
                        )

        kf_model_key = get_photo_first_keyframe_model_key()
        kf_model_label = MODEL_SPECS[kf_model_key]["label"]
        z_image_ready = is_model_cached(kf_model_key)
        photo_first = False
        if not use_ref:
            photo_first = st.toggle(
                f"Photo-First Ultra-Realism (generate crisp starting frame with {kf_model_label} → animate with Wan 2.2)",
                value=z_image_ready,
                disabled=(not z_image_ready),
                key="t2v_photo_first",
            )
            if not z_image_ready:
                st.caption(f"Download {kf_model_label} in the sidebar to enable automatic Photo-First mode.")

        cinema_finish = st.toggle(
            "Cinema Finishing Pass (filmic highlight roll-off, anti-drift exposure lock, micro-detail sharpening & 35mm film grain)",
            value=True,
            key="t2v_cinema_finish",
        )

        with st.expander("Scheduler, Guidance & Seed", icon=":material/tune:"):
            if "t2v_guidance" in st.session_state:
                try:
                    if float(st.session_state["t2v_guidance"]) > 6.5:
                        st.session_state["t2v_guidance"] = float(spec["default_guidance"])
                except (TypeError, ValueError):
                    st.session_state["t2v_guidance"] = float(spec["default_guidance"])

            s_col, g_col, sh_col = st.columns([1.2, 1.0, 0.9])
            with s_col:
                scheduler_key = st.selectbox(
                    "Sampler / Scheduler",
                    options=list(VIDEO_SCHEDULERS.keys()),
                    format_func=lambda k: VIDEO_SCHEDULERS[k],
                    key="t2v_scheduler",
                )
            with g_col:
                guide_scale = st.slider(
                    "Guidance Scale",
                    min_value=1.0,
                    max_value=6.5,
                    value=float(spec["default_guidance"]),
                    step=0.25,
                    help="Photorealistic sweet spot: 3.5-4.0 (values above 5.5 blow out highlights and fry skin tones).",
                    key="t2v_guidance",
                )
            with sh_col:
                flow_shift = st.slider(
                    "Flow Shift",
                    min_value=2.0,
                    max_value=8.0,
                    value=float(spec.get("default_shift", 5.0)),
                    step=0.5,
                    help="Controls noise schedule curve for structural coherence (official Wan 2.2 default: 5.0).",
                    key="t2v_shift",
                )
            st.caption(
                "Photorealistic sweet spot: Guidance **3.5–4.5** (default **4.0**), Steps **24**, Flow Shift **5.0**, Sampler **UniPC** "
                "(values above 5.5 blow out highlights and fry skin tones)."
            )

            neg_prompt = st.text_input(
                "Negative Prompt (optional)",
                value="",
                placeholder="Leave blank to auto-apply Wan 2.2 anti-overexposure & artifact filter",
                key="t2v_neg_prompt",
            )
            r1, r2 = st.columns([1, 2], vertical_alignment="bottom")
            with r1:
                use_random_seed = st.toggle(
                    "Random Seed",
                    value=True,
                    key="t2v_random_seed",
                )
            with r2:
                seed_val: int | None = None
                if not use_random_seed:
                    seed_val = int(
                        st.number_input(
                            "Seed",
                            min_value=0,
                            max_value=2**31 - 1,
                            value=42,
                            step=1,
                            key="t2v_seed_input",
                        )
                    )

        if not use_ref:
            v_face_variety, v_locked_face_seed = _render_face_identity_control("t2v")
            v_body_type = _render_body_type_control("t2v")
        else:
            v_face_variety, v_locked_face_seed = "off", None
            v_body_type = "auto"
            st.caption("Face Identity & Body Type: controlled by your uploaded/selected reference image.")

        v_prompt_mode = st.segmented_control(
            "Video Prompt Mode",
            options=["Video Prompt Builder", "Direct Custom Prompt"],
            default="Video Prompt Builder",
            selection_mode="single",
            required=True,
            key="t2v_prompt_mode",
        )

        if v_prompt_mode == "Video Prompt Builder":
            video_builder_values = _render_video_prompt_builder()
            video_accurate_mode = st.toggle(
                "Smart Video Prompt Accuracy (chronological Wan 2.2 sentences, prioritized custom details & I2V subject protection)",
                value=True,
                key="t2v_accurate_prompt_mode",
            )
            video_prompt = st.text_area(
                "Extra Details / Custom Video Prompt (prioritized right after subject & action)",
                placeholder="Any extra camera details, action cues, or custom video prompt...",
                height=90,
                key="t2v_prompt",
            )
            st.session_state["_persisted_prompts"]["t2v_fields"] = dict(video_builder_values)
            st.session_state["_persisted_prompts"]["t2v_prompt"] = video_prompt

            st.caption("Quick motion boosters:")
            with st.container(horizontal=True):
                for idx, (label, suffix) in enumerate(VIDEO_MOTION_PRESETS.items()):
                    st.button(
                        label,
                        icon=":material/add:",
                        key=f"t2v_motion_{idx}",
                        on_click=_append_prompt_style,
                        args=("t2v_prompt", suffix),
                    )

            v_priority_fields, v_priority_level = _render_priority_control(
                "t2v",
                VIDEO_PRIORITY_OPTIONS,
                video_builder_values,
                video_prompt,
                enabled=bool(video_accurate_mode),
                excluded_keys=("video_subject",) if use_ref else (),
            )

            final_video_prompt = (
                build_accurate_video_prompt(
                    video_builder_values,
                    video_prompt,
                    is_i2v=bool(use_ref),
                    priority_fields=v_priority_fields,
                    priority_level=v_priority_level,
                )
                if video_accurate_mode
                else build_combined_video_prompt(video_builder_values, video_prompt)
            )
            if v_priority_fields:
                v_prio_neg = build_priority_negative_prompt(
                    video_builder_values,
                    v_priority_fields,
                    mode="video",
                    is_i2v=bool(use_ref),
                )
                if v_prio_neg:
                    neg_prompt = merge_negative_prompts(neg_prompt, v_prio_neg)
                    st.caption(f"Auto priority negatives added: {v_prio_neg}")
            v_conflicts = detect_video_prompt_conflicts_detailed(
                video_builder_values,
                video_prompt,
                is_i2v=bool(use_ref),
                body_type=v_body_type,
                width=width,
                height=height,
            )
            _render_conflict_resolver(
                "t2v",
                "t2v_field",
                "t2v_fields",
                "t2v_prompt",
                v_conflicts,
                model_key=video_model_key,
            )
        else:
            video_builder_values = dict(
                st.session_state["_persisted_prompts"].get("t2v_fields") or {}
            )
            video_accurate_mode = False
            v_priority_fields = []
            v_priority_level = DEFAULT_PRIORITY_LEVEL
            video_prompt = st.text_area(
                "Direct Custom Video Prompt (100% literal — Video Prompt Builder dropdowns ignored)",
                placeholder="Describe your exact video scene, subject, motion, camera, and lighting...",
                height=140,
                key="t2v_prompt",
            )
            st.caption(
                "100% literal video prompt mode — saved Video Prompt Builder dropdowns are preserved and ignored here."
            )
            st.session_state["_persisted_prompts"]["t2v_prompt"] = video_prompt

            st.caption("Quick motion boosters:")
            with st.container(horizontal=True):
                for idx, (label, suffix) in enumerate(VIDEO_MOTION_PRESETS.items()):
                    st.button(
                        label,
                        icon=":material/add:",
                        key=f"t2v_motion_{idx}",
                        on_click=_append_prompt_style,
                        args=("t2v_prompt", suffix),
                    )
            final_video_prompt = (video_prompt or "").strip()

        if final_video_prompt and v_body_type != "auto":
            final_video_prompt = apply_body_type_to_prompt(
                final_video_prompt,
                body_type=v_body_type,
                model_key=video_model_key,
            )
            v_body_neg = build_body_type_negative_prompt(v_body_type)
            if v_body_neg:
                neg_prompt = merge_negative_prompts(neg_prompt, v_body_neg)

        if final_video_prompt:
            _render_prompt_preview("VIDEO PROMPT", final_video_prompt)
            v_tok = estimate_prompt_tokens(strip_prompt_weights(final_video_prompt))
            if v_prompt_mode == "Direct Custom Prompt":
                v_mode_note = "Direct literal video prompt"
            elif video_accurate_mode:
                v_mode_note = "Chronological Wan 2.2 sentence mode"
            else:
                v_mode_note = "Classic comma-tag mode"
            if v_prompt_mode == "Video Prompt Builder" and video_accurate_mode and v_priority_fields:
                v_prio_names = ", ".join(
                    VIDEO_PRIORITY_OPTIONS.get(k, k) for k in v_priority_fields
                )
                v_lvl_short = PRIORITY_LEVELS[v_priority_level]["label"].split(" (")[0]
                v_mode_note += f" · High Priority: {v_prio_names} ({v_lvl_short})"
            st.caption(f"~{v_tok} tokens · {v_mode_note}")

        vj_now = video_job_manager.get_status()
        gen_video_btn = st.button(
            "Generate Video",
            icon=":material/movie:",
            type="primary",
            width="stretch",
            disabled=(vj_now.status == "running"),
            key="t2v_generate_btn",
        )

    with col_right:
        _render_video_output_panel()

    if gen_video_btn:
        if not final_video_prompt:
            st.error(
                "Please fill in at least one Video Prompt Builder field or enter a custom prompt."
            )
        elif use_ref and source_bytes is None:
            st.error("Please choose or upload a reference image, or uncheck Image-to-Video.")
        else:
            v_save_kwargs: dict[str, object] = {
                "t2v_fields": video_builder_values,
                "t2v_prompt": video_prompt,
            }
            if v_prompt_mode == "Video Prompt Builder":
                v_save_kwargs["t2v_priority_fields"] = v_priority_fields
                v_save_kwargs["t2v_priority_level"] = v_priority_level
            st.session_state["_persisted_prompts"] = save_saved_prompts(**v_save_kwargs)
            dl_job = video_download_manager.get_status(video_model_key)
            if dl_job.status != "completed":
                if dl_job.status != "downloading":
                    video_download_manager.start(video_model_key)
                st.info(
                    f"**{spec['label']}** (~{spec['download_gb']:.1f} GB) is downloading in the background — "
                    "watch live progress or **Pause / Resume** above."
                )
            else:
                try:
                    active_v_style = (
                        video_builder_values.get("video_style")
                        if v_prompt_mode == "Video Prompt Builder"
                        else None
                    )
                    video_job_manager.start(
                        prompt=final_video_prompt,
                        model_key=video_model_key,
                        width=int(width),
                        height=int(height),
                        num_frames=int(num_frames),
                        steps=int(steps),
                        guide_scale=float(guide_scale),
                        shift=float(flow_shift),
                        seed=seed_val,
                        negative_prompt=neg_prompt,
                        scheduler_key=scheduler_key,
                        source_image_bytes=source_bytes if use_ref else None,
                        realism_boost=bool(realism_boost),
                        video_style=active_v_style,
                        photo_first=bool(photo_first and not use_ref and z_image_ready),
                        cinema_finish=bool(cinema_finish),
                        face_variety=v_face_variety,
                        face_seed=v_locked_face_seed,
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not start video generation: {exc}")


def _render_video_gallery_grid(saved_videos: list[Path], key_prefix: str) -> None:
    if not saved_videos:
        st.caption(
            f"No generated videos saved yet (outputs go to `{OUTPUT_VIDEOS_DIR}/`)."
        )
        return

    grid = st.grid(2, border=True)
    for idx, vid_path in enumerate(saved_videos):
        try:
            size_mb = vid_path.stat().st_size / (1024 * 1024)
        except OSError:
            continue
        with grid.cell():
            st.video(str(vid_path), alt=f"Saved generated video {vid_path.name}")
            st.caption(f"{vid_path.name} · {size_mb:.1f} MB")
            v1, v2, v3, v4 = st.columns(4)
            with v1:
                st.download_button(
                    "Save",
                    icon=":material/download:",
                    data=vid_path.read_bytes,
                    file_name=vid_path.name,
                    mime="video/mp4",
                    on_click="ignore",
                    width="stretch",
                    key=f"{key_prefix}_vdl_{idx}_{vid_path.name}",
                )
            with v2:
                st.button(
                    "Continue",
                    icon=":material/fast_forward:",
                    width="stretch",
                    key=f"{key_prefix}_vcont_{idx}_{vid_path.name}",
                    on_click=_send_video_frame_to_t2v,
                    args=(str(vid_path),),
                )
            with v3:
                st.button(
                    "Remix",
                    icon=":material/auto_fix_high:",
                    width="stretch",
                    key=f"{key_prefix}_vremix_{idx}_{vid_path.name}",
                    on_click=_send_video_frame_to_i2i,
                    args=(str(vid_path),),
                )
            with v4:
                if st.button(
                    "Delete",
                    icon=":material/delete:",
                    width="stretch",
                    key=f"{key_prefix}_vdel_{idx}_{vid_path.name}",
                ):
                    vid_path.unlink(missing_ok=True)
                    st.rerun()


def _render_video_gallery_page() -> None:
    saved_videos = _list_saved_videos()
    h_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
    with h_col:
        st.subheader(
            f"Generated Video Gallery ({len(saved_videos)})",
            icon=":material/video_library:",
        )
    with btn_col:
        st.button(
            "New Video",
            icon=":material/movie:",
            type="primary",
            width="stretch",
            key="vgal_new_video_btn",
            on_click=_open_page,
            args=("Text-to-Video",),
        )
    st.caption(
        f"All locally generated videos under `{OUTPUT_VIDEOS_DIR}/`. "
        "Click **Continue** to extend a clip from its final frame, or **Remix** to edit a frame in Image-to-Image."
    )
    _render_video_gallery_grid(saved_videos, key_prefix="vgal")


def _render_gallery_page() -> None:
    saved_images = _list_saved_images()
    saved_videos = _list_saved_videos()
    img_tab, vid_tab = st.tabs(
        [
            f":material/photo_library: Generated Images ({len(saved_images)})",
            f":material/video_library: Generated Videos ({len(saved_videos)})",
        ],
        on_change="rerun",
    )

    if img_tab.open:
        with img_tab:
            if not saved_images:
                st.caption("No generated images saved yet.")
            else:
                grid = st.grid(3, border=True)
                for idx, img_path in enumerate(saved_images):
                    try:
                        thumb = _make_thumbnail_bytes(
                            str(img_path), img_path.stat().st_mtime, max_size=512
                        )
                    except Exception:
                        continue
                    with grid.cell():
                        st.image(
                            thumb,
                            caption=img_path.name,
                            alt=f"Saved generated image {img_path.name}",
                            width="stretch",
                        )
                        b1, b2, b3, b4 = st.columns(4)
                        with b1:
                            st.download_button(
                                "Save",
                                icon=":material/download:",
                                data=img_path.read_bytes,
                                file_name=img_path.name,
                                mime="image/png",
                                on_click="ignore",
                                width="stretch",
                                key=f"gal_dl_{idx}_{img_path.name}",
                            )
                        with b2:
                            st.button(
                                "Remix",
                                icon=":material/auto_fix_high:",
                                width="stretch",
                                key=f"gal_remix_{idx}_{img_path.name}",
                                on_click=_send_image_path_to_i2i,
                                args=(str(img_path),),
                            )
                        with b3:
                            st.button(
                                "Video",
                                icon=":material/movie:",
                                width="stretch",
                                key=f"gal_video_{idx}_{img_path.name}",
                                on_click=_send_image_path_to_t2v,
                                args=(str(img_path),),
                            )
                        with b4:
                            if st.button(
                                "Delete",
                                icon=":material/delete:",
                                width="stretch",
                                key=f"gal_del_{idx}_{img_path.name}",
                            ):
                                img_path.unlink(missing_ok=True)
                                st.rerun()

    if vid_tab.open:
        with vid_tab:
            _render_video_gallery_grid(saved_videos, key_prefix="gal")


def main() -> None:
    _init_session_state()

    st.title("Local AI Image Studio")

    model_key, quantize, scheduler_key, batch_size = _render_sidebar()
    tel = get_system_telemetry()

    current_page = st.session_state.get("active_page", "Text-to-Image")
    if current_page in {"Text-to-Video", "Video Gallery"}:
        avail_v = get_available_video_model_keys()
        v_key = st.session_state.get("t2v_model_key")
        if v_key not in VIDEO_MODEL_SPECS:
            v_key = avail_v[0]
        v_info = get_video_model_disk_info(v_key)
        is_cached = bool(v_info["cached"])
        cache_txt = (
            f"Cached · {v_info['disk_gb']:.2f} GB"
            if is_cached
            else v_info["status"].capitalize()
        )
        engine_label = get_video_engine_label(v_key)
        model_label = VIDEO_MODEL_SPECS[v_key]["label"]
    else:
        info = get_model_disk_info(model_key)
        is_cached = bool(info["cached"])
        cache_txt = (
            f"Cached · {info['disk_gb']:.2f} GB"
            if is_cached
            else info["status"].capitalize()
        )
        engine_label = get_engine_label(model_key)
        model_label = MODEL_SPECS[model_key]["label"]

    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(
            model_label,
            icon=":material/check_circle:" if is_cached else ":material/schedule:",
            color="green" if is_cached else "orange",
        )
        st.badge(cache_txt, icon=":material/hard_drive:", color="gray")
        st.badge(engine_label, icon=":material/bolt:", color="blue")
        st.badge("Offline local", icon=":material/cloud_off:", color="gray")

    if tel["low_power_mode"]:
        st.warning(
            "Low Power Mode throttles GPU performance. Turn it off in **System Settings → Battery** "
            "or plug in power for maximum speed.",
            title="macOS Low Power Mode is on",
            icon=":material/battery_alert:",
        )

    active_page = st.segmented_control(
        "Navigation",
        options=PAGES,
        format_func=lambda p: PAGE_LABELS.get(p, p),
        selection_mode="single",
        required=True,
        label_visibility="collapsed",
        key="active_page",
    )

    if active_page == "Image-to-Image":
        _render_i2i_page(model_key, quantize, scheduler_key, batch_size)
    elif active_page == "Text-to-Video":
        _render_t2v_page()
    elif active_page == "Video Gallery":
        _render_video_gallery_page()
    elif active_page == "Gallery":
        _render_gallery_page()
    else:
        _render_t2i_page(model_key, quantize, scheduler_key, batch_size)


if __name__ == "__main__":
    main()
