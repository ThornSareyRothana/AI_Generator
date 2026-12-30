"""Lightweight cinema finishing pass for local Wan 2.2 MLX videos.

Counters the main visual artifacts of quantized 5B latent diffusion + 16x spatial VAE
decoding without extra GPU passes:
  1. Per-frame exposure & white-balance stabilization toward frame 0.
  2. Filmic highlight roll-off above 0.78 luminance to prevent harsh sunset/skin clipping.
  3. Luminance-only micro-detail restoration to crisp up 16x VAE softness.
  4. Midtone-weighted deterministic 35mm monochrome grain.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def _to_float01(frames: np.ndarray) -> np.ndarray:
    """Normalizes uint8 [0..255] or float [0..1] arrays into contiguous float32 [0, 1]."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.size == 0:
        return arr
    if np.issubdtype(np.asarray(frames).dtype, np.integer) or float(np.max(arr)) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Converts a [0, 1] float array to uint8 RGB."""
    return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)


def _luma(rgb: np.ndarray) -> np.ndarray:
    """Computes Rec.709 perceptual luminance over the last (RGB) axis."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def _stabilize_float_frame(
    frame_f: np.ndarray,
    anchor_f: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    """Locks highlight exposure and channel balance gently toward an anchor frame."""
    y_frame = _luma(frame_f)
    y_anchor = _luma(anchor_f)

    hi_frame = float(np.percentile(y_frame, 95))
    hi_anchor = float(np.percentile(y_anchor, 95))
    raw_gain = hi_anchor / max(hi_frame, 1e-4)
    gain = float(np.clip(1.0 + strength * (raw_gain - 1.0), 0.88, 1.12))

    scaled = frame_f * gain
    mean_frame = np.maximum(np.mean(scaled, axis=(0, 1)), 1e-4)
    mean_anchor = np.maximum(np.mean(anchor_f, axis=(0, 1)), 1e-4)
    wb = np.clip(1.0 + strength * ((mean_anchor / mean_frame) - 1.0), 0.95, 1.05)

    return np.clip(scaled * wb[None, None, :], 0.0, 1.0)


def stabilize_frame_to_anchor(
    frame_rgb: np.ndarray,
    anchor_rgb: np.ndarray,
    strength: float = 0.65,
) -> np.ndarray:
    """Stabilizes a single RGB frame's exposure and color balance toward anchor_rgb."""
    frame_f = _to_float01(frame_rgb)
    anchor_f = _to_float01(anchor_rgb)
    return _to_uint8(_stabilize_float_frame(frame_f, anchor_f, strength=strength))


def apply_cinema_finish(
    frames_rgb: np.ndarray,
    *,
    anchor_rgb: np.ndarray | None = None,
    stabilize_exposure: bool = True,
    filmic_highlights: bool = True,
    detail_restore: bool = True,
    film_grain: bool = True,
    seed: int = 0,
) -> np.ndarray:
    """Applies filmic highlight roll-off, exposure stabilization, detail restore, and grain."""
    raw = np.asarray(frames_rgb)
    was_3d = raw.ndim == 3
    arr = _to_float01(raw[None, ...] if was_3d else raw).copy()
    if arr.size == 0:
        return np.asarray(frames_rgb, dtype=np.uint8)

    if stabilize_exposure and (arr.shape[0] > 1 or anchor_rgb is not None):
        ref = _to_float01(anchor_rgb) if anchor_rgb is not None else arr[0].copy()
        start_idx = 0 if anchor_rgb is not None else 1
        for t in range(start_idx, arr.shape[0]):
            arr[t] = _stabilize_float_frame(arr[t], ref)

    if filmic_highlights:
        knee = 0.78
        headroom = 1.0 - knee
        y = _luma(arr)
        over = y > knee
        y_out = np.where(
            over,
            knee + headroom * np.tanh(np.maximum(y - knee, 0.0) / headroom),
            y,
        )
        scale = np.where(y > 1e-6, y_out / np.maximum(y, 1e-6), 1.0)
        arr = np.clip(arr * scale[..., None], 0.0, 1.0)

    if detail_restore:
        y = _luma(arr)
        blurred = gaussian_filter(y, sigma=(0.0, 1.0, 1.0))
        detail = np.clip(y - blurred, -0.08, 0.08)
        y_sharp = np.clip(y + 0.38 * detail, 0.0, 1.0)
        ratio = np.where(
            y > 1e-6,
            np.clip(y_sharp / np.maximum(y, 1e-6), 0.75, 1.25),
            1.0,
        )
        arr = np.clip(arr * ratio[..., None], 0.0, 1.0)

    if film_grain:
        rng = np.random.default_rng(int(seed))
        y = _luma(arr)
        weight = 4.0 * y * (1.0 - y)
        noise = rng.normal(0.0, 0.009, size=y.shape).astype(np.float32)
        arr = np.clip(arr + (noise * weight)[..., None], 0.0, 1.0)

    out = _to_uint8(arr)
    return out[0] if was_3d else out
