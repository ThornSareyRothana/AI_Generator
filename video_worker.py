"""Standalone subprocess worker for Wan 2.2 MLX video generation.

Runs in an isolated process so all model weights and Metal caches are released
cleanly when generation finishes or is cancelled, emitting JSON status lines
prefixed with STATUS:, PROGRESS:, DONE:, or ERROR:.
"""

from __future__ import annotations

import builtins
import gc
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import imageio
import numpy as np
from PIL import Image

from video_postprocess import apply_cinema_finish, stabilize_frame_to_anchor

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _emit(prefix: str, payload: dict[str, Any]) -> None:
    print(f"{prefix}:{json.dumps(payload, ensure_ascii=False)}", flush=True)


def _configure_mlx_memory_limits() -> None:
    """Caps MLX Metal buffer cache so freed weights immediately return to macOS."""
    try:
        import mlx.core as mx

        if hasattr(mx, "set_cache_limit"):
            mx.set_cache_limit(2 * 1024**3)
    except Exception:
        pass


def _clear_mlx_cache() -> None:
    """Runs Python GC and releases unused MLX Metal buffers between clips."""
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass


def _save_mp4_hq(frames: Any, output_path: str | Path, fps: int = 24) -> None:
    """Writes H.264 MP4 with yuv420p + quality=9 for crisp, player-compatible output."""
    arr = np.asarray(frames)
    if arr.ndim == 3:
        arr = arr[None, ...]
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(out_path),
        fps=int(fps),
        codec="libx264",
        quality=9,
        pixelformat="yuv420p",
    ) as writer:
        for frame in arr:
            writer.append_data(frame)


def _read_video_rgb_frames(video_path: Path) -> list[np.ndarray]:
    """Reads all RGB frames from an MP4 file as uint8 HxWx3 arrays."""
    with imageio.get_reader(str(video_path)) as reader:
        return [np.asarray(frame, dtype=np.uint8) for frame in reader]


def _write_png_frame(frame_rgb: np.ndarray, dest_path: Path) -> Path:
    """Persists a single RGB frame as PNG for next-clip I2V conditioning."""
    Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8)).save(dest_path, format="PNG")
    return dest_path


def _load_t5_encoder_bf16(model_path: Path, config: Any) -> Any:
    """Loads UMT5-XXL in native bfloat16 (~10.6 GB instead of ~21.2 GB fp32).

    T5Attention already performs Q/K matmul and softmax in float32 internally,
    so native bfloat16 avoids the 32 GB Metal OOM without losing attention stability.
    """
    import mlx.core as mx
    from mlx_video.models.wan_2.text_encoder import T5Encoder

    encoder = T5Encoder(
        vocab_size=config.t5_vocab_size,
        dim=config.t5_dim,
        dim_attn=config.t5_dim_attn,
        dim_ffn=config.t5_dim_ffn,
        num_heads=config.t5_num_heads,
        num_layers=config.t5_num_layers,
        num_buckets=config.t5_num_buckets,
        shared_pos=False,
    )
    weights = mx.load(str(model_path))
    encoder.load_weights(list(weights.items()))
    mx.eval(encoder.parameters())
    del weights
    mx.clear_cache()
    return encoder


def _run_keyframe_cli(kf_spec_path: Path) -> int:
    """Generates a single Z-Image Turbo PNG in an isolated short-lived subprocess."""
    kf_spec = json.loads(kf_spec_path.read_text(encoding="utf-8"))
    out_png = Path(kf_spec["output_path"])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp_out_dir = out_png.parent / "_kf_tmp"
    try:
        from local_image_gen import generate_image

        result = generate_image(
            prompt=str(kf_spec["prompt"]),
            model_key="z-image-turbo-4bit",
            width=int(kf_spec["width"]),
            height=int(kf_spec["height"]),
            steps=int(kf_spec.get("steps") or 9),
            seed=int(kf_spec["seed"]),
            batch_size=1,
            output_dir=tmp_out_dir,
        )
        if not result.images:
            raise RuntimeError("Z-Image keyframe generation returned no image.")
        out_png.write_bytes(result.images[0][1])
        return 0
    finally:
        shutil.rmtree(tmp_out_dir, ignore_errors=True)


def _generate_photo_first_keyframe(spec: dict[str, Any], dest_png: Path) -> Path:
    """Runs Z-Image Turbo in a fresh subprocess so 100% of its Metal RAM is freed before Wan 2.2."""
    kf_w = int(spec.get("keyframe_width") or spec["width"])
    kf_h = int(spec.get("keyframe_height") or spec["height"])
    _emit(
        "STATUS",
        {
            "stage": (
                f"Stage 1/2 · Generating photorealistic starting frame "
                f"(Z-Image Turbo {kf_w}x{kf_h})..."
            )
        },
    )
    dest_png.parent.mkdir(parents=True, exist_ok=True)
    kf_spec_path = dest_png.parent / "keyframe_spec.json"
    kf_spec_path.write_text(
        json.dumps(
            {
                "prompt": str(spec.get("keyframe_prompt") or spec["prompt"]),
                "width": kf_w,
                "height": kf_h,
                "steps": int(spec.get("keyframe_steps") or 9),
                "seed": int(spec["seed"]),
                "output_path": str(dest_png),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--keyframe", str(kf_spec_path)],
        capture_output=True,
        text=True,
    )
    kf_spec_path.unlink(missing_ok=True)
    if proc.returncode != 0 or not dest_png.is_file() or dest_png.stat().st_size == 0:
        details = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(f"Photo-First keyframe generation failed: {details}")
    return dest_png


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 2 and args[0] == "--keyframe":
        return _run_keyframe_cli(Path(args[1]))
    if len(args) != 1:
        _emit("ERROR", {"message": "Usage: video_worker.py <spec_json_path>"})
        return 2

    spec_path = Path(args[0])
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except Exception as exc:
        _emit("ERROR", {"message": f"Failed to read job spec: {exc}"})
        return 1

    start_time = time.perf_counter()
    stage_state = {"stage": "Initializing Wan 2.2 MLX runtime..."}
    _emit("STATUS", {"stage": stage_state["stage"]})

    orig_print = builtins.print

    def _hooked_print(*p_args: Any, **p_kwargs: Any) -> None:
        if p_args:
            raw = " ".join(str(a) for a in p_args)
            if not raw.startswith(("STATUS:", "PROGRESS:", "DONE:", "ERROR:")):
                clean = _ANSI_RE.sub("", raw).strip()
                if clean:
                    for marker in (
                        "Loading T5",
                        "Encoding text",
                        "Encoding input image",
                        "Loading transformer",
                        "Denoising",
                        "Decoding",
                        "Saving video",
                    ):
                        if marker.lower() in clean.lower():
                            stage_state["stage"] = clean
                            _emit("STATUS", {"stage": clean})
                            break
                    return
        orig_print(*p_args, **p_kwargs)

    builtins.print = _hooked_print
    work_dir: Path | None = None
    try:
        _configure_mlx_memory_limits()
        import mlx_video.models.wan_2.generate as wan_gen
        from tqdm import tqdm as base_tqdm

        try:
            import mlx_video.models.wan_2.utils as wan_utils

            wan_utils.load_t5_encoder = _load_t5_encoder_bf16
        except Exception:
            pass
        wan_gen.load_t5_encoder = _load_t5_encoder_bf16

        try:
            import mlx_video.models.wan_2.postprocess as wan_post

            wan_post.save_video = _save_mp4_hq
        except Exception:
            pass
        wan_gen.save_video = _save_mp4_hq

        raw_segments = spec.get("segments") or [int(spec["num_frames"])]
        segments = [int(s) for s in raw_segments]
        fps = int(spec.get("fps") or 24)
        trim_first = int(spec.get("trim_first_frames") or 0)
        clip_steps = max(1, int(spec.get("steps") or 20))
        seg_count = max(1, len(segments))
        global_total = max(1, seg_count * clip_steps)
        seg_state = {"idx": 0}

        def _stage_label() -> str:
            base = stage_state["stage"]
            if seg_count > 1 and not base.startswith(f"Clip {seg_state['idx'] + 1}/"):
                return f"Clip {seg_state['idx'] + 1}/{seg_count} · {base}"
            return base

        def _emit_progress(clip_cur: int, clip_tot: int) -> None:
            per_clip_total = max(1, clip_tot or clip_steps)
            bounded_clip = min(per_clip_total, max(0, clip_cur))
            if per_clip_total != clip_steps:
                # Rescale if scheduler uses a slightly different inner step count
                scaled_clip = round((bounded_clip / per_clip_total) * clip_steps)
            else:
                scaled_clip = bounded_clip
            global_cur = min(global_total, seg_state["idx"] * clip_steps + scaled_clip)
            _emit(
                "PROGRESS",
                {
                    "step": global_cur,
                    "total": global_total,
                    "percent": round(min(100.0, (global_cur / global_total) * 100.0), 1),
                    "elapsed_s": round(time.perf_counter() - start_time, 1),
                    "stage": _stage_label(),
                },
            )

        class _VideoProgressTqdm(base_tqdm):
            def __init__(self, *t_args: Any, **t_kwargs: Any) -> None:
                t_kwargs["disable"] = True
                super().__init__(*t_args, **t_kwargs)
                tot = int(getattr(self, "total", None) or clip_steps or 1)
                desc = str(getattr(self, "desc", "") or "").strip()
                if desc:
                    stage_state["stage"] = desc
                _emit_progress(0, tot)

            def __iter__(self):
                tot = int(getattr(self, "total", None) or clip_steps or 1)
                for idx, item in enumerate(self.iterable, start=1):
                    yield item
                    self.n = idx
                    _emit_progress(idx, tot)

            def update(self, n: float | None = 1) -> bool | None:
                res = super().update(n)
                if n:
                    self.n = int(getattr(self, "n", 0) or 0) + int(n)
                tot = int(getattr(self, "total", None) or clip_steps or 1)
                _emit_progress(int(getattr(self, "n", 0) or 0), tot)
                return res

            def close(self) -> None:
                tot = int(getattr(self, "total", None) or clip_steps or 1)
                _emit_progress(int(getattr(self, "n", 0) or 0), tot)
                return super().close()

        wan_gen.tqdm = _VideoProgressTqdm

        output_path = Path(spec["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base_seed = int(spec["seed"])
        scheduler_name = str(spec.get("scheduler") or "unipc")
        width = int(spec["width"])
        height = int(spec["height"])
        guide_scale = float(spec["guide_scale"])
        flow_shift = float(spec.get("shift") or 5.0)
        tiling_mode = str(spec.get("tiling") or "auto")
        cinema_finish = bool(spec.get("cinema_finish", True))
        initial_image: str | None = spec.get("image_path")
        use_photo_first = bool(spec.get("photo_first")) and initial_image is None

        if len(segments) > 1 or use_photo_first:
            work_dir = Path(tempfile.mkdtemp(prefix="wan_chain_"))

        if use_photo_first and work_dir is not None:
            keyframe_png = _generate_photo_first_keyframe(
                spec, work_dir / "photo_first_keyframe.png"
            )
            initial_image = str(keyframe_png)
            trim_first = 0
            stage_state["stage"] = "Stage 2/2 · Loading Wan 2.2 to animate keyframe..."
            _emit("STATUS", {"stage": stage_state["stage"]})

        if len(segments) == 1:
            def _save_single_clip(frames: Any, out_p: str | Path, fps: int = fps) -> None:
                processed = (
                    apply_cinema_finish(frames, seed=base_seed)
                    if cinema_finish
                    else frames
                )
                _save_mp4_hq(processed, out_p, fps=fps)

            try:
                import mlx_video.models.wan_2.postprocess as wan_post

                wan_post.save_video = _save_single_clip
            except Exception:
                pass
            wan_gen.save_video = _save_single_clip

            wan_gen.generate_video(
                model_dir=spec["model_dir"],
                prompt=spec["prompt"],
                negative_prompt=spec.get("negative_prompt"),
                image=initial_image,
                width=width,
                height=height,
                num_frames=segments[0],
                steps=clip_steps,
                guide_scale=guide_scale,
                shift=flow_shift,
                seed=base_seed,
                output_path=str(output_path),
                scheduler=scheduler_name,
                tiling=tiling_mode,
                no_compile=True,
                trim_first_frames=trim_first,
            )
        else:
            assert work_dir is not None
            carry_image: str | None = initial_image
            first_anchor_rgb: np.ndarray | None = None
            all_rgb_frames: list[np.ndarray] = []
            target_frames = int(spec.get("num_frames") or sum(segments))

            for seg_idx, seg_frames in enumerate(segments):
                seg_state["idx"] = seg_idx
                action = "Generating" if seg_idx == 0 else "Chaining from previous frame"
                stage_state["stage"] = f"Clip {seg_idx + 1}/{seg_count} · {action} ({seg_frames} frames)..."
                _emit("STATUS", {"stage": stage_state["stage"]})

                seg_out = work_dir / f"seg_{seg_idx:02d}.mp4"
                seg_trim = trim_first if (seg_idx == 0 and carry_image is None) else 0
                seg_prompt = (
                    spec["prompt"]
                    if seg_idx == 0
                    else (spec.get("continuation_prompt") or spec["prompt"])
                )
                wan_gen.generate_video(
                    model_dir=spec["model_dir"],
                    prompt=seg_prompt,
                    negative_prompt=spec.get("negative_prompt"),
                    image=carry_image,
                    width=width,
                    height=height,
                    num_frames=seg_frames,
                    steps=clip_steps,
                    guide_scale=guide_scale,
                    shift=flow_shift,
                    seed=base_seed + seg_idx,
                    output_path=str(seg_out),
                    scheduler=scheduler_name,
                    tiling=tiling_mode,
                    no_compile=True,
                    trim_first_frames=seg_trim,
                )

                seg_rgb = _read_video_rgb_frames(seg_out)
                if not seg_rgb:
                    raise RuntimeError(f"Segment {seg_idx + 1} produced no frames.")

                if first_anchor_rgb is None:
                    first_anchor_rgb = seg_rgb[0].copy()

                if seg_idx + 1 < seg_count:
                    carry_png = work_dir / f"carry_{seg_idx:02d}.png"
                    carry_frame = (
                        stabilize_frame_to_anchor(seg_rgb[-1], first_anchor_rgb)
                        if cinema_finish
                        else seg_rgb[-1]
                    )
                    _write_png_frame(carry_frame, carry_png)
                    carry_image = str(carry_png)

                # Continuation clips use the previous clip's final frame as frame 0,
                # which I2V mask locks in place; drop that duplicate at the boundary.
                if seg_idx == 0 or len(seg_rgb) <= 1:
                    all_rgb_frames.extend(seg_rgb)
                else:
                    all_rgb_frames.extend(seg_rgb[1:])

                seg_out.unlink(missing_ok=True)
                _clear_mlx_cache()

            if len(all_rgb_frames) > target_frames:
                all_rgb_frames = all_rgb_frames[:target_frames]

            _emit("STATUS", {"stage": "Applying cinema finish & stitching MP4..."})
            stacked = np.stack(all_rgb_frames, axis=0)
            if cinema_finish:
                stacked = apply_cinema_finish(
                    stacked,
                    anchor_rgb=first_anchor_rgb,
                    seed=base_seed,
                )
            _save_mp4_hq(stacked, output_path, fps=fps)

        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise RuntimeError(f"Video output was not created at {output_path}.")

        elapsed_s = round(time.perf_counter() - start_time, 2)
        _emit("DONE", {"path": str(output_path), "elapsed_s": elapsed_s})
        return 0
    except Exception as exc:
        _emit("ERROR", {"message": str(exc)})
        return 1
    finally:
        builtins.print = orig_print
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
