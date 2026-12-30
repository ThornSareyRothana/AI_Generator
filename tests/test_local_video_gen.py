"""Unit tests for local_video_gen.py (validation, caching, downloader, worker manager)."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import threading
import time
import types
from unittest.mock import patch

import imageio
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import local_video_gen
import video_postprocess
import video_worker


def test_validate_video_dimensions_and_frames() -> None:
    assert local_video_gen.validate_video_dimensions(832, 480) == (832, 480)
    assert local_video_gen.validate_video_dimensions(1280, 704) == (1280, 704)
    # Snaps to multiple of 32
    assert local_video_gen.validate_video_dimensions(500, 300) == (512, 288)

    with pytest.raises(ValueError, match="Width"):
        local_video_gen.validate_video_dimensions(128, 480)
    with pytest.raises(ValueError, match="Height"):
        local_video_gen.validate_video_dimensions(640, 2000)

    assert local_video_gen.validate_video_frames(33) == 33
    assert local_video_gen.validate_video_frames(81) == 81
    assert local_video_gen.validate_video_frames(361) == 361
    # Snaps to 4n+1
    assert local_video_gen.validate_video_frames(35) == 33
    assert local_video_gen.validate_video_frames(36) == 37

    with pytest.raises(ValueError, match="num_frames"):
        local_video_gen.validate_video_frames(4)
    with pytest.raises(ValueError, match="num_frames"):
        local_video_gen.validate_video_frames(365)


def test_is_video_model_cached_and_format_label(tmp_path: Path) -> None:
    assert local_video_gen.is_video_model_cached("unknown", cache_dir=tmp_path) is False
    assert (
        local_video_gen.is_video_model_cached("wan2.2-ti2v-5b-q8", cache_dir=tmp_path)
        is False
    )

    model_root = tmp_path / "models--Anes1032--Wan2.2-TI2V-5B-mlx-q8"
    blobs = model_root / "blobs"
    blobs.mkdir(parents=True)
    snap = model_root / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").write_bytes(b"123")
    (blobs / "partial.incomplete").write_bytes(b"abc")

    assert (
        local_video_gen.is_video_model_cached("wan2.2-ti2v-5b-q8", cache_dir=tmp_path)
        is False
    )
    (blobs / "partial.incomplete").unlink()
    assert (
        local_video_gen.is_video_model_cached("wan2.2-ti2v-5b-q8", cache_dir=tmp_path)
        is True
    )

    with patch(
        "local_video_gen.get_video_model_disk_info",
        return_value={
            "cached": True,
            "disk_bytes": int(18.24 * 1024**3),
            "disk_gb": 18.24,
            "expected_gb": 18.24,
            "status": "completed",
            "percent": 100.0,
        },
    ):
        lbl = local_video_gen.format_video_model_label("wan2.2-ti2v-5b-q8")
        assert lbl.startswith("✅") and "Downloaded (18.24 GB)" in lbl


def test_video_download_manager_start_pause_and_no_duplicates() -> None:
    manager = local_video_gen.VideoDownloadManager()
    done_gate = threading.Event()

    class FakeProc:
        def __init__(self) -> None:
            self._rc: int | None = None
            self.terminated = False
            self.stdout = self._lines()

        def _lines(self):
            yield 'PROGRESS:{"downloaded_bytes": 500, "total_bytes": 1000, "percent": 50.0, "speed_mb_s": 12.0, "eta_seconds": 5.0, "files_done": 1, "files_total": 3}\n'
            done_gate.wait(timeout=2.0)
            yield 'DONE:{"path": "/tmp/wan", "total_bytes": 1000}\n'

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = 0
            done_gate.set()

        def kill(self):
            self._rc = -9
            done_gate.set()

        def wait(self, timeout=None):
            done_gate.wait(timeout=timeout or 2.0)
            if self._rc is None:
                self._rc = 0
            return self._rc

    fake_proc = FakeProc()
    with (
        patch("local_video_gen.is_video_model_cached", return_value=False),
        patch("local_image_gen.get_repo_cached_bytes", return_value=0),
        patch("subprocess.Popen", return_value=fake_proc) as mock_popen,
    ):
        st1 = manager.start("wan2.2-ti2v-5b-q8")
        st2 = manager.start("wan2.2-ti2v-5b-q8")
        assert mock_popen.call_count == 1
        assert st1.status == "downloading"
        assert st2.status == "downloading"

        paused = manager.pause("wan2.2-ti2v-5b-q8")
        assert fake_proc.terminated is True
        assert paused.status == "paused"


def test_video_job_manager_lifecycle_and_cancel(tmp_path: Path) -> None:
    mgr = local_video_gen.VideoJobManager()
    gate = threading.Event()
    captured: dict[str, object] = {}

    class FakeVideoProc:
        def __init__(self, spec_path: Path) -> None:
            self._rc: int | None = None
            self.terminated = False
            import json

            captured["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
            self.stdout = self._lines()

        def _lines(self):
            out = Path(captured["spec"]["output_path"])
            yield 'STATUS:{"stage": "Encoding text..."}\n'
            yield 'PROGRESS:{"step": 10, "total": 20, "percent": 50.0, "elapsed_s": 8.0, "stage": "Denoising"}\n'
            gate.wait(timeout=2.0)
            out.write_bytes(b"FAKE_MP4_BYTES")
            yield f'DONE:{{"path": "{out}", "elapsed_s": 14.2}}\n'

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -15
            gate.set()

        def kill(self):
            self._rc = -9
            gate.set()

        def wait(self, timeout=None):
            gate.wait(timeout=timeout or 2.0)
            if self._rc is None:
                self._rc = 0
            return self._rc

    def fake_popen(cmd, **_kwargs):
        captured["spec_path"] = Path(cmd[2])
        return FakeVideoProc(Path(cmd[2]))

    with (
        patch("local_video_gen.clear_model_cache") as mock_clear,
        patch("local_video_gen.resolve_video_model_dir", return_value=tmp_path / "wan_dir"),
        patch("subprocess.Popen", side_effect=fake_popen),
    ):
        st = mgr.start(
            prompt="Sunlit ocean waves",
            width=832,
            height=480,
            num_frames=33,
            steps=20,
            seed=7,
            source_image_bytes=b"PNGDATA",
            output_dir=tmp_path / "vids",
        )
        mock_clear.assert_called_once()
        assert st.status == "running"

        for _ in range(30):
            cur = mgr.get_status()
            if cur.step == 10:
                break
            time.sleep(0.02)
        assert cur.stage == "Denoising"
        assert cur.percent == 50.0

        gate.set()
        for _ in range(30):
            done = mgr.get_status()
            if done.status == "completed":
                break
            time.sleep(0.02)

        assert done.status == "completed"
        assert done.percent == 100.0
        assert done.output_path is not None and done.output_path.is_file()
        # Spec JSON and temp image cleaned up
        assert not Path(captured["spec"]["image_path"]).exists()
        assert not Path(captured["spec_path"]).exists()

    # Verify cancel() terminates active process
    mgr2 = local_video_gen.VideoJobManager()
    cancel_gate = threading.Event()

    class BlockingVideoProc:
        def __init__(self) -> None:
            self._rc: int | None = None
            self.terminated = False
            self.stdout = self._lines()

        def _lines(self):
            yield 'STATUS:{"stage": "Loading transformer..."}\n'
            cancel_gate.wait(timeout=3.0)

        def poll(self):
            return self._rc

        def terminate(self):
            self.terminated = True
            self._rc = -15
            cancel_gate.set()

        def wait(self, timeout=None):
            cancel_gate.wait(timeout=timeout or 2.0)
            return self._rc or 0

    bproc = BlockingVideoProc()
    with (
        patch("local_video_gen.clear_model_cache"),
        patch("local_video_gen.resolve_video_model_dir", return_value=tmp_path / "wan_dir"),
        patch("subprocess.Popen", return_value=bproc),
    ):
        mgr2.start(prompt="Windy meadow", output_dir=tmp_path / "vids2")
        cancelled = mgr2.cancel()
        assert bproc.terminated is True
        assert cancelled.status == "cancelled"


def test_plan_video_segments_up_to_15_seconds() -> None:
    assert local_video_gen.plan_video_segments(33) == [33]
    assert local_video_gen.plan_video_segments(81) == [81]

    for target in (121, 193, 241, 289, 361):
        segs = local_video_gen.plan_video_segments(target)
        assert len(segs) >= 2
        assert all(9 <= s <= local_video_gen.CHAIN_SEGMENT_FRAMES for s in segs)
        assert all((s - 1) % 4 == 0 for s in segs)
        total_stitched = segs[0] + sum(s - 1 for s in segs[1:])
        assert total_stitched == target


def test_enhance_video_prompts_realism_and_stylized() -> None:
    pos_real, neg_real = local_video_gen.enhance_video_prompts(
        "A barista pouring latte art",
        negative_prompt="",
        realism_boost=True,
        video_style="Cinematic Realistic",
    )
    assert local_video_gen.REALISM_POSITIVE_BOOST in pos_real
    assert neg_real is not None and "过曝" in neg_real and "plastic skin" in neg_real

    kf_real = local_video_gen.build_keyframe_prompt(
        "A barista pouring latte art",
        realism_boost=True,
        video_style="Cinematic Realistic",
    )
    assert local_video_gen.KEYFRAME_REALISM_BOOST in kf_real

    kf_anime = local_video_gen.build_keyframe_prompt(
        "Knight standing on a windy cliff",
        realism_boost=True,
        video_style="Anime / 2D Animation",
    )
    assert kf_anime == "Knight standing on a windy cliff"

    kf_off = local_video_gen.build_keyframe_prompt(
        "Simple candle flame",
        realism_boost=False,
    )
    assert kf_off == "Simple candle flame"

    pos_i2v, _ = local_video_gen.enhance_video_prompts(
        "A young woman smiling on a beach",
        negative_prompt="",
        realism_boost=True,
        video_style="Cinematic Realistic",
        is_i2v=True,
    )
    assert local_video_gen.I2V_MOTION_REALISM_BOOST in pos_i2v
    assert local_video_gen.REALISM_POSITIVE_BOOST not in pos_i2v


def test_compute_keyframe_dimensions_and_cinema_finish() -> None:
    assert local_video_gen.compute_keyframe_dimensions(832, 480) == (1248, 720)
    assert local_video_gen.compute_keyframe_dimensions(480, 832) == (720, 1248)
    assert local_video_gen.compute_keyframe_dimensions(1280, 704) == (1280, 704)
    sq_w, sq_h = local_video_gen.compute_keyframe_dimensions(512, 512)
    assert sq_w == sq_h == 944
    for w, h in ((832, 480), (480, 832), (640, 384), (512, 512)):
        kw, kh = local_video_gen.compute_keyframe_dimensions(w, h)
        assert kw % 16 == 0 and kh % 16 == 0
        assert 256 <= kw <= 1280 and 256 <= kh <= 1280

    # Synthetic sequence: frame 0 normal bright sky, frame 1 drifted brighter + highlight clipping
    anchor = np.full((32, 32, 3), 160, dtype=np.uint8)
    anchor[:10, :, :] = 235
    drifted = np.full((32, 32, 3), 215, dtype=np.uint8)
    drifted[:10, :, :] = 255
    seq = np.stack([anchor, drifted], axis=0)

    out_a = video_postprocess.apply_cinema_finish(seq, seed=42)
    out_b = video_postprocess.apply_cinema_finish(seq, seed=42)
    assert out_a.dtype == np.uint8 and out_a.shape == seq.shape
    assert np.array_equal(out_a, out_b)  # Deterministic grain
    # Highlight clipping drops & drifted midtone mean pulls back toward anchor
    assert float((out_a[1] >= 252).mean()) < float((drifted >= 252).mean())
    assert float(out_a[1, 15:, :, :].mean()) < float(drifted[15:, :, :].mean())

    stab = video_postprocess.stabilize_frame_to_anchor(drifted, anchor)
    assert stab.dtype == np.uint8 and float(stab.mean()) < float(drifted.mean())

    pos_anime, neg_anime = local_video_gen.enhance_video_prompts(
        "Knight standing on a windy cliff",
        negative_prompt="blurry",
        realism_boost=True,
        video_style="Anime / 2D Animation",
    )
    assert pos_anime == "Knight standing on a windy cliff"
    assert neg_anime is not None
    assert neg_anime.startswith("blurry, ")
    assert "过曝" in neg_anime
    assert "3D render" not in neg_anime

    pos_off, neg_off = local_video_gen.enhance_video_prompts(
        "Simple candle flame",
        negative_prompt="",
        realism_boost=False,
    )
    assert pos_off == "Simple candle flame"
    assert neg_off is None


def test_video_worker_multi_clip_chaining_stitches_seamlessly(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []
    out_mp4 = tmp_path / "chained.mp4"
    spec_path = tmp_path / "job.json"
    spec_path.write_text(
        json.dumps(
            {
                "model_dir": str(tmp_path / "wan_dir"),
                "prompt": "Ocean waves rolling onto sand",
                "negative_prompt": "overexposed",
                "image_path": None,
                "width": 64,
                "height": 64,
                "num_frames": 17,
                "segments": [9, 9],
                "trim_first_frames": 1,
                "fps": 24,
                "steps": 2,
                "guide_scale": 5.0,
                "seed": 100,
                "scheduler": "unipc",
                "output_path": str(out_mp4),
            }
        ),
        encoding="utf-8",
    )

    fake_mlx_video = types.ModuleType("mlx_video")
    fake_models = types.ModuleType("mlx_video.models")
    fake_wan2 = types.ModuleType("mlx_video.models.wan_2")
    fake_gen = types.ModuleType("mlx_video.models.wan_2.generate")

    def fake_generate_video(**kwargs):
        calls.append(dict(kwargs))
        seg_idx = len(calls) - 1
        n = int(kwargs["num_frames"])
        # Distinctive pixel brightness per clip/frame so we can verify stitch order
        base = 40 if seg_idx == 0 else 160
        frames = np.zeros((n, 64, 64, 3), dtype=np.uint8)
        for i in range(n):
            frames[i, ..., :] = base + i * 5
        fake_gen.save_video(frames, kwargs["output_path"], fps=24)

    fake_gen.generate_video = fake_generate_video
    fake_gen.load_t5_encoder = None
    fake_gen.save_video = None

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    cache_calls = {"set_limit": 0, "cleared": 0}
    fake_mx.set_cache_limit = lambda _b: cache_calls.__setitem__("set_limit", cache_calls["set_limit"] + 1)
    fake_mx.clear_cache = lambda: cache_calls.__setitem__("cleared", cache_calls["cleared"] + 1)
    fake_mlx.core = fake_mx

    fake_modules = {
        "mlx": fake_mlx,
        "mlx.core": fake_mx,
        "mlx_video": fake_mlx_video,
        "mlx_video.models": fake_models,
        "mlx_video.models.wan_2": fake_wan2,
        "mlx_video.models.wan_2.generate": fake_gen,
    }
    with patch.dict(sys.modules, fake_modules):
        rc = video_worker.main([str(spec_path)])

    assert rc == 0
    assert cache_calls["set_limit"] == 1
    assert cache_calls["cleared"] == 2
    assert len(calls) == 2
    assert calls[0]["image"] is None
    assert calls[0]["trim_first_frames"] == 1
    assert calls[0]["tiling"] == "auto"
    assert calls[0]["shift"] == 5.0
    assert calls[1]["image"] is not None
    assert str(calls[1]["image"]).endswith(".png")
    assert calls[1]["trim_first_frames"] == 0
    assert calls[1]["tiling"] == "auto"
    assert calls[1]["shift"] == 5.0
    assert calls[1]["seed"] == 101

    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    with imageio.get_reader(str(out_mp4)) as reader:
        decoded = [f for f in reader]
    # 9 frames from clip 0 + 8 new frames from clip 1 (frame 0 dropped) = 17
    assert len(decoded) == 17


def test_video_worker_photo_first_generates_keyframe_then_runs_i2v(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []
    out_mp4 = tmp_path / "photo_first.mp4"
    spec_path = tmp_path / "pf_job.json"
    spec_path.write_text(
        json.dumps(
            {
                "model_dir": str(tmp_path / "wan_dir"),
                "prompt": "A young woman walking along a calm sunset shoreline",
                "negative_prompt": "overexposed",
                "image_path": None,
                "width": 64,
                "height": 64,
                "keyframe_width": 96,
                "keyframe_height": 96,
                "num_frames": 9,
                "segments": [9],
                "trim_first_frames": 1,
                "fps": 24,
                "steps": 2,
                "guide_scale": 3.5,
                "shift": 5.0,
                "tiling": "auto",
                "cinema_finish": True,
                "photo_first": True,
                "keyframe_prompt": "A young woman walking along a calm sunset shoreline, candid 35mm photograph",
                "keyframe_steps": 4,
                "seed": 77,
                "scheduler": "unipc",
                "output_path": str(out_mp4),
            }
        ),
        encoding="utf-8",
    )

    fake_mlx_video = types.ModuleType("mlx_video")
    fake_models = types.ModuleType("mlx_video.models")
    fake_wan2 = types.ModuleType("mlx_video.models.wan_2")
    fake_gen = types.ModuleType("mlx_video.models.wan_2.generate")

    def fake_generate_video(**kwargs):
        calls.append(dict(kwargs))
        n = int(kwargs["num_frames"])
        frames = np.full((n, 64, 64, 3), 255, dtype=np.uint8)
        fake_gen.save_video(frames, kwargs["output_path"], fps=24)

    fake_gen.generate_video = fake_generate_video
    fake_gen.load_t5_encoder = None
    fake_gen.save_video = None

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.set_cache_limit = lambda _b: None
    fake_mx.clear_cache = lambda: None
    fake_mlx.core = fake_mx

    created_dirs: list[Path] = []
    seen_kf_specs: list[dict[str, object]] = []

    def fake_gen_keyframe(spec_obj: dict[str, object], dest_png: Path) -> Path:
        seen_kf_specs.append(dict(spec_obj))
        dest_png.parent.mkdir(parents=True, exist_ok=True)
        created_dirs.append(dest_png.parent)
        Image.new("RGB", (64, 64), color=(180, 140, 110)).save(dest_png, format="PNG")
        return dest_png

    fake_modules = {
        "mlx": fake_mlx,
        "mlx.core": fake_mx,
        "mlx_video": fake_mlx_video,
        "mlx_video.models": fake_models,
        "mlx_video.models.wan_2": fake_wan2,
        "mlx_video.models.wan_2.generate": fake_gen,
    }
    with (
        patch.dict(sys.modules, fake_modules),
        patch.object(video_worker, "_generate_photo_first_keyframe", side_effect=fake_gen_keyframe) as mock_kf,
    ):
        rc = video_worker.main([str(spec_path)])

    assert rc == 0
    mock_kf.assert_called_once()
    assert seen_kf_specs[0]["keyframe_width"] == 96
    assert seen_kf_specs[0]["keyframe_height"] == 96
    assert len(calls) == 1
    assert calls[0]["image"] is not None and str(calls[0]["image"]).endswith("photo_first_keyframe.png")
    assert calls[0]["trim_first_frames"] == 0
    assert calls[0]["tiling"] == "auto"
    assert calls[0]["shift"] == 5.0
    assert calls[0]["guide_scale"] == 3.5
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    with imageio.get_reader(str(out_mp4)) as reader:
        decoded_kf = [np.asarray(f) for f in reader]
    # Filmic highlights + H.264 preserve highlight headroom below pure 255 clip
    assert float(decoded_kf[0].mean()) < 252.0
    assert created_dirs and not created_dirs[0].exists()


def test_video_job_manager_face_variety_photo_first_and_continuation(tmp_path: Path) -> None:
    mgr = local_video_gen.VideoJobManager()
    captured: dict[str, object] = {}

    class InstantProc:
        def __init__(self, spec_path: Path) -> None:
            captured["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
            out = Path(captured["spec"]["output_path"])
            out.write_bytes(b"MP4")
            self.stdout = iter([f'DONE:{{"path": "{out}", "elapsed_s": 1.0}}\n'])

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with (
        patch("local_video_gen.clear_model_cache"),
        patch("local_video_gen.resolve_video_model_dir", return_value=tmp_path / "wan_dir"),
        patch("subprocess.Popen", side_effect=lambda cmd, **_kw: InstantProc(Path(cmd[2]))),
    ):
        st = mgr.start(
            prompt=(
                "A young Japanese woman smiling in a cafe. "
                "Camera: smooth slow dolly-in toward subject, smooth natural 24fps lifelike pacing."
            ),
            photo_first=True,
            face_variety="auto",
            seed=99,
            output_dir=tmp_path / "v_auto",
        )
        assert st.face_seed is not None
        for _ in range(25):
            if mgr.get_status().status == "completed":
                break
            time.sleep(0.02)

    spec = captured["spec"]
    assert "Distinct individual facial features:" in spec["prompt"]
    assert "Distinct individual facial features:" in spec["keyframe_prompt"]
    # Motion jargon stripped from Photo-First Stage 1 still prompt
    assert "dolly-in" not in spec["keyframe_prompt"].lower()
    assert "24fps" not in spec["keyframe_prompt"].lower()
    # Same face profile injected into both Stage 1 Z-Image and Stage 2 Wan 2.2
    kf_face = spec["keyframe_prompt"].split("Distinct individual facial features:")[1].split(".")[0]
    vid_face = spec["prompt"].split("Distinct individual facial features:")[1].split(".")[0]
    assert kf_face == vid_face
    assert "exact same person" in spec["continuation_prompt"].lower()

    # I2V with uploaded image must never override face identity
    mgr_i2v = local_video_gen.VideoJobManager()
    captured_i2v: dict[str, object] = {}

    class InstantI2VProc:
        def __init__(self, spec_path: Path) -> None:
            captured_i2v["spec"] = json.loads(spec_path.read_text(encoding="utf-8"))
            out = Path(captured_i2v["spec"]["output_path"])
            out.write_bytes(b"MP4")
            self.stdout = iter([f'DONE:{{"path": "{out}", "elapsed_s": 1.0}}\n'])

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    with (
        patch("local_video_gen.clear_model_cache"),
        patch("local_video_gen.resolve_video_model_dir", return_value=tmp_path / "wan_dir"),
        patch("subprocess.Popen", side_effect=lambda cmd, **_kw: InstantI2VProc(Path(cmd[2]))),
    ):
        st_i2v = mgr_i2v.start(
            prompt="A young Japanese woman smiling gently",
            source_image_bytes=b"PNG",
            face_variety="auto",
            seed=99,
            output_dir=tmp_path / "v_i2v",
        )
        assert st_i2v.face_seed is None
        for _ in range(25):
            if mgr_i2v.get_status().status == "completed":
                break
            time.sleep(0.02)

    assert "Distinct individual facial features:" not in captured_i2v["spec"]["prompt"]


def test_video_worker_uses_continuation_prompt_for_clip_2_plus(tmp_path: Path) -> None:
    calls: list[dict[str, object]] = []
    out_mp4 = tmp_path / "cont.mp4"
    spec_path = tmp_path / "cont_job.json"
    spec_path.write_text(
        json.dumps(
            {
                "model_dir": str(tmp_path / "wan_dir"),
                "prompt": "Clip 1 initial prompt",
                "continuation_prompt": "Clip 1 initial prompt. Seamless continuous continuation maintaining the exact same person.",
                "negative_prompt": "overexposed",
                "image_path": None,
                "width": 64,
                "height": 64,
                "num_frames": 17,
                "segments": [9, 9],
                "trim_first_frames": 0,
                "fps": 24,
                "steps": 2,
                "guide_scale": 4.0,
                "seed": 10,
                "scheduler": "unipc",
                "output_path": str(out_mp4),
            }
        ),
        encoding="utf-8",
    )

    fake_mlx_video = types.ModuleType("mlx_video")
    fake_models = types.ModuleType("mlx_video.models")
    fake_wan2 = types.ModuleType("mlx_video.models.wan_2")
    fake_gen = types.ModuleType("mlx_video.models.wan_2.generate")

    def fake_generate_video(**kwargs):
        calls.append(dict(kwargs))
        n = int(kwargs["num_frames"])
        frames = np.full((n, 64, 64, 3), 120, dtype=np.uint8)
        fake_gen.save_video(frames, kwargs["output_path"], fps=24)

    fake_gen.generate_video = fake_generate_video
    fake_gen.load_t5_encoder = None
    fake_gen.save_video = None

    fake_mlx = types.ModuleType("mlx")
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.set_cache_limit = lambda _b: None
    fake_mx.clear_cache = lambda: None
    fake_mlx.core = fake_mx

    fake_modules = {
        "mlx": fake_mlx,
        "mlx.core": fake_mx,
        "mlx_video": fake_mlx_video,
        "mlx_video.models": fake_models,
        "mlx_video.models.wan_2": fake_wan2,
        "mlx_video.models.wan_2.generate": fake_gen,
    }
    with patch.dict(sys.modules, fake_modules):
        rc = video_worker.main([str(spec_path)])

    assert rc == 0
    assert len(calls) == 2
    assert calls[0]["prompt"] == "Clip 1 initial prompt"
    assert "exact same person" in str(calls[1]["prompt"])


def test_enhance_video_prompts_strips_clip_weight_syntax() -> None:
    pos, neg = local_video_gen.enhance_video_prompts(
        "A young woman in (red silk dress:1.3), (golden hour:1.2)",
        negative_prompt="(blurry face:1.4), jitter",
        realism_boost=False,
    )
    assert pos == "A young woman in red silk dress, golden hour"
    assert neg == "blurry face, jitter"


def test_windows_diffusers_wan_video_caching_and_worker(tmp_path: Path) -> None:
    with patch("local_video_gen.is_mlx_video_supported", return_value=False):
        assert local_video_gen.get_available_video_model_keys() == ["wan2.2-ti2v-5b-diffusers"]

    # Diffusers repo uses model_index.json + safetensors
    model_root = tmp_path / "models--Wan-AI--Wan2.2-TI2V-5B-Diffusers"
    snap = model_root / "snapshots" / "rev1"
    (snap / "transformer").mkdir(parents=True)
    (snap / "model_index.json").write_text("{}", encoding="utf-8")
    (snap / "transformer" / "diffusion_pytorch_model.safetensors").write_bytes(b"123")
    assert (
        local_video_gen.is_video_model_cached("wan2.2-ti2v-5b-diffusers", cache_dir=tmp_path)
        is True
    )

    # End-to-end video_worker execution on Windows Diffusers Wan 2.2 backend (2-clip chain)
    out_mp4 = tmp_path / "wan_win_chain.mp4"
    spec_path = tmp_path / "wan_win_spec.json"
    spec_path.write_text(
        json.dumps(
            {
                "backend": "diffusers-wan",
                "model_dir": str(snap),
                "prompt": "A serene coastal sunrise with gentle waves",
                "continuation_prompt": "A serene coastal sunrise. Seamless continuous continuation.",
                "negative_prompt": "static, overexposed",
                "image_path": None,
                "width": 256,
                "height": 256,
                "num_frames": 17,
                "segments": [9, 9],
                "trim_first_frames": 0,
                "fps": 24,
                "steps": 2,
                "guide_scale": 4.0,
                "shift": 5.0,
                "cinema_finish": True,
                "photo_first": False,
                "seed": 42,
                "scheduler": "unipc",
                "output_path": str(out_mp4),
            }
        ),
        encoding="utf-8",
    )

    calls: list[dict[str, object]] = []

    class FakeWanPipe:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.scheduler = types.SimpleNamespace(config={})
            self.vae = types.SimpleNamespace(
                enable_tiling=lambda: None,
                enable_slicing=lambda: None,
            )

        def set_progress_bar_config(self, **_kwargs):
            return None

        def to(self, _device):
            return self

        def __call__(self, **kwargs):
            calls.append({"tag": self.tag, "has_image": "image" in kwargs, "prompt": kwargs["prompt"]})
            cb = kwargs.get("callback_on_step_end")
            if cb:
                for step_i in range(int(kwargs["num_inference_steps"])):
                    cb(self, step_i, 100, {"latents": None})
            n_f = int(kwargs["num_frames"])
            frames = np.full((1, n_f, 256, 256, 3), 0.5, dtype=np.float32)
            return types.SimpleNamespace(frames=frames)

    fake_t2v = FakeWanPipe("t2v")
    fake_i2v = FakeWanPipe("i2v")
    emitted: list[tuple[str, dict]] = []

    with (
        patch("diffusers.WanPipeline.from_pretrained", return_value=fake_t2v),
        patch("diffusers.WanImageToVideoPipeline.from_pipe", return_value=fake_i2v),
        patch.object(video_worker, "_emit", side_effect=lambda p, d: emitted.append((p, d))),
    ):
        rc = video_worker.main([str(spec_path)])

    assert rc == 0
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    assert len(calls) == 2
    assert calls[0]["tag"] == "t2v" and calls[0]["has_image"] is False
    assert calls[1]["tag"] == "i2v" and calls[1]["has_image"] is True
    assert "Seamless continuous continuation" in str(calls[1]["prompt"])
    assert any(p == "PROGRESS" for p, _ in emitted)
    assert any(p == "DONE" for p, _ in emitted)
