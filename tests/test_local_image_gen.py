"""Unit tests for local_image_gen.py with mocked mflux, diffusers, & DownloadManager."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import threading
import time
import types as pytypes
from unittest.mock import MagicMock, patch

from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import download_worker
import local_image_gen


def _sample_png_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    local_image_gen.clear_model_cache()
    yield
    local_image_gen.clear_model_cache()


def test_resolve_seed_and_slugify() -> None:
    assert local_image_gen.resolve_seed(42) == 42
    rand_seed = local_image_gen.resolve_seed(None)
    assert isinstance(rand_seed, int) and 0 <= rand_seed < 2**31

    with pytest.raises(ValueError, match="Seed"):
        local_image_gen.resolve_seed(-1)

    assert local_image_gen.slugify("A Cyber-Cat in Tokyo!!") == "a_cyber_cat_in_tokyo"
    assert local_image_gen.slugify("!!!") == "image"


def test_validate_dimensions() -> None:
    assert local_image_gen.validate_dimensions(1024, 1024) == (1024, 1024)
    assert local_image_gen.validate_dimensions(1005, 725) == (1008, 720)

    with pytest.raises(ValueError, match="Width"):
        local_image_gen.validate_dimensions(128, 512)
    with pytest.raises(ValueError, match="Height"):
        local_image_gen.validate_dimensions(512, 4096)


def test_get_repo_cached_bytes_and_is_model_cached(tmp_path: Path) -> None:
    blobs = tmp_path / "models--filipstrand--Z-Image-Turbo-mflux-4bit" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "completed_blob").write_bytes(b"x" * 1200)
    (blobs / "partial.incomplete").write_bytes(b"y" * 500)
    (blobs / "temp.lock").write_bytes(b"z" * 100)

    assert (
        download_worker.get_repo_cached_bytes(
            "filipstrand/Z-Image-Turbo-mflux-4bit",
            cache_dir=tmp_path,
        )
        == 1200
    )

    assert local_image_gen.is_model_cached("nonexistent", cache_dir=tmp_path) is False
    assert local_image_gen.is_model_cached("z-image-turbo-4bit", cache_dir=tmp_path) is False

    snap = tmp_path / "models--filipstrand--Z-Image-Turbo-mflux-4bit" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    assert local_image_gen.is_model_cached("z-image-turbo-4bit", cache_dir=tmp_path) is False

    (blobs / "partial.incomplete").unlink()
    assert local_image_gen.is_model_cached("z-image-turbo-4bit", cache_dir=tmp_path) is True


def test_format_model_label_reflects_true_states() -> None:
    with patch(
        "local_image_gen.get_model_disk_info",
        return_value={
            "cached": True,
            "disk_bytes": int(5.51 * 1024**3),
            "disk_gb": 5.51,
            "expected_gb": 5.51,
            "status": "completed",
            "percent": 100.0,
        },
    ):
        lbl = local_image_gen.format_model_label("z-image-turbo-4bit")
        assert lbl.startswith("✅") and "Downloaded (5.51 GB)" in lbl

    with patch(
        "local_image_gen.get_model_disk_info",
        return_value={
            "cached": False,
            "disk_bytes": 1000,
            "disk_gb": 2.2,
            "expected_gb": 5.51,
            "status": "downloading",
            "percent": 42.0,
        },
    ):
        assert "Downloading (42%)" in local_image_gen.format_model_label("z-image-turbo-4bit")

    with patch(
        "local_image_gen.get_model_disk_info",
        return_value={
            "cached": False,
            "disk_bytes": 1000,
            "disk_gb": 2.2,
            "expected_gb": 5.51,
            "status": "paused",
            "percent": 40.0,
        },
    ):
        assert "Paused (40%)" in local_image_gen.format_model_label("z-image-turbo-4bit")

    with patch(
        "local_image_gen.get_model_disk_info",
        return_value={
            "cached": False,
            "disk_bytes": 1024**3,
            "disk_gb": 1.0,
            "expected_gb": 5.51,
            "status": "idle",
            "percent": 18.0,
        },
    ):
        assert "Partial (1.00 / 5.5 GB)" in local_image_gen.format_model_label("z-image-turbo-4bit")

    with patch(
        "local_image_gen.get_model_disk_info",
        return_value={
            "cached": False,
            "disk_bytes": 0,
            "disk_gb": 0.0,
            "expected_gb": 8.96,
            "status": "idle",
            "percent": 0.0,
        },
    ):
        assert "Not Downloaded (~9.0 GB)" in local_image_gen.format_model_label("flux-schnell-4bit")


def test_get_system_telemetry_returns_valid_fields() -> None:
    tel = local_image_gen.get_system_telemetry()
    assert {
        "cpu_percent",
        "ram_used_gb",
        "ram_total_gb",
        "ram_percent",
        "low_power_mode",
        "os",
        "accelerator",
        "device_label",
        "memory_label",
        "vram_used_gb",
        "vram_total_gb",
        "vram_percent",
    }.issubset(set(tel.keys()))
    assert isinstance(tel["low_power_mode"], bool)
    assert tel["ram_total_gb"] > 0
    assert tel["device_label"]


def test_download_tracker_does_not_double_count_xet_bars() -> None:
    tracker = local_image_gen._DownloadTracker(total_bytes=1000)
    tqdm_cls = local_image_gen._make_tracker_tqdm(tracker)

    dl_bar = tqdm_cls(desc="Downloading bytes", total=1000, unit="B", unit_scale=True, disable=True)
    rec_bar = tqdm_cls(desc="Reconstructing", total=1000, unit="B", unit_scale=True, disable=True)
    file_bar = tqdm_cls(desc="Fetching 4 files", total=4, disable=True)

    dl_bar.update(400)
    rec_bar.update(250)
    file_bar.update(1)
    snap1 = tracker.snapshot()
    assert snap1.downloaded_bytes == 400
    assert snap1.percent == pytest.approx(40.0)
    assert snap1.files_done == 1
    assert snap1.files_total == 4

    time.sleep(0.08)
    dl_bar.update(350)
    rec_bar.update(500)
    file_bar.update(2)
    snap2 = tracker.snapshot()
    assert snap2.downloaded_bytes == 750
    assert snap2.percent == pytest.approx(75.0)
    assert snap2.speed_mb_s > 0.0
    assert snap2.eta_seconds is not None and snap2.eta_seconds > 0.0
    assert snap2.files_done == 3

    dl_bar.close()
    rec_bar.close()
    file_bar.close()


def test_download_manager_start_pause_and_no_duplicates() -> None:
    manager = local_image_gen.DownloadManager()
    done_gate = threading.Event()

    class FakeProc:
        def __init__(self) -> None:
            self._rc: int | None = None
            self.terminated = False
            self.stdout = self._lines()

        def _lines(self):
            yield 'PROGRESS:{"downloaded_bytes": 250, "total_bytes": 1000, "percent": 25.0, "speed_mb_s": 5.0, "eta_seconds": 12.0, "files_done": 1, "files_total": 4}\n'
            done_gate.wait(timeout=2.0)
            yield 'DONE:{"path": "/tmp/snap", "total_bytes": 1000}\n'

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
        patch("local_image_gen.is_model_cached", return_value=False),
        patch("local_image_gen.get_repo_cached_bytes", return_value=0),
        patch("subprocess.Popen", return_value=fake_proc) as mock_popen,
    ):
        st1 = manager.start("z-image-turbo-4bit")
        st2 = manager.start("z-image-turbo-4bit")
        assert mock_popen.call_count == 1
        assert st1.status == "downloading"
        assert st2.status == "downloading"

        done_gate.set()
        for _ in range(30):
            cur = manager.get_status("z-image-turbo-4bit")
            if cur.status == "completed":
                break
            time.sleep(0.02)

        assert cur.status == "completed"
        assert cur.progress.percent == 100.0

    manager2 = local_image_gen.DownloadManager()

    class BlockingProc(FakeProc):
        def __init__(self) -> None:
            self._done = False
            self._rc = None
            self.terminated = False
            self.stdout = self._gen()

        def _gen(self):
            yield 'PROGRESS:{"downloaded_bytes": 400, "total_bytes": 1000, "percent": 40.0, "speed_mb_s": 4.2, "eta_seconds": 8.0, "files_done": 2, "files_total": 5}\n'
            while not self._done:
                time.sleep(0.02)

        def terminate(self):
            self.terminated = True
            self._done = True
            self._rc = 0

    bproc = BlockingProc()
    with (
        patch("local_image_gen.is_model_cached", return_value=False),
        patch("local_image_gen.get_repo_cached_bytes", return_value=0),
        patch("subprocess.Popen", return_value=bproc),
    ):
        manager2.start("z-image-turbo-4bit")
        for _ in range(30):
            if manager2.get_status("z-image-turbo-4bit").progress.percent == 40.0:
                break
            time.sleep(0.02)
        paused = manager2.pause("z-image-turbo-4bit")
        assert bproc.terminated is True
        assert paused.status == "paused"
        assert paused.progress.percent == 40.0
        assert paused.progress.speed_mb_s == 0.0


def test_load_model_caches_and_reloads_on_switch() -> None:
    m_z = MagicMock(name="model_z")
    m_ds = MagicMock(name="model_ds")
    m_f = MagicMock(name="model_flux")

    with patch(
        "local_image_gen._instantiate_model", side_effect=[m_z, m_ds, m_f]
    ) as mock_init:
        z1 = local_image_gen.load_model("z-image-turbo-4bit")
        z2 = local_image_gen.load_model("z-image-turbo-4bit", quantize=4)
        d1 = local_image_gen.load_model("dreamshaper-8")
        d2 = local_image_gen.load_model("dreamshaper-8")
        f1 = local_image_gen.load_model("flux-schnell-4bit")

    assert z1 is m_z
    assert z2 is m_z
    assert d1 is m_ds
    assert d2 is m_ds
    assert f1 is m_f
    assert mock_init.call_count == 3


def test_generate_image_z_image_turbo_4bit_streaming_batch_and_progress(tmp_path: Path) -> None:
    pil_out = Image.new("RGB", (1024, 1024), color=(255, 100, 50))
    in_loop_list: list = []
    mock_callbacks = MagicMock()
    mock_callbacks.in_loop = in_loop_list
    mock_callbacks.register.side_effect = lambda cb: in_loop_list.append(cb)

    def fake_generate(**kwargs):
        for cb in list(in_loop_list):
            cb.call_in_loop(0, kwargs["seed"], kwargs["prompt"], None, None, None)
        return pytypes.SimpleNamespace(image=pil_out)

    mock_model = MagicMock()
    mock_model.callbacks = mock_callbacks
    mock_model.generate_image.side_effect = fake_generate

    progress_events: list[tuple[int, int, float]] = []
    streamed_images: list[tuple[int, int, Path]] = []
    dl_cb = MagicMock()

    with (
        patch("local_image_gen.is_model_cached", return_value=False),
        patch("local_image_gen.ensure_model_downloaded") as mock_ensure_dl,
        patch("local_image_gen._instantiate_model", return_value=mock_model),
    ):
        result = local_image_gen.generate_image(
            prompt="Photorealistic portrait in Tokyo",
            seed=123,
            batch_size=2,
            progress_callback=lambda s, t, e: progress_events.append((s, t, e)),
            download_callback=dl_cb,
            image_callback=lambda i, tot, p, _b: streamed_images.append((i, tot, p)),
            output_dir=tmp_path,
        )

    mock_ensure_dl.assert_called_once_with("z-image-turbo-4bit", progress_callback=dl_cb)
    assert len(result.images) == 2
    assert len(streamed_images) == 2
    assert streamed_images[0][:2] == (1, 2)
    assert streamed_images[1][:2] == (2, 2)
    assert progress_events[0][:2] == (1, 18)
    assert progress_events[1][:2] == (10, 18)
    assert len(in_loop_list) == 0


def test_generate_image_flux_schnell_4bit_img2img_cleans_temp_file(tmp_path: Path) -> None:
    captured_paths: list[Path] = []
    pil_out = Image.new("RGB", (1024, 1024), color=(10, 200, 120))

    def fake_generate(**kwargs):
        img_path = Path(kwargs["image_path"])
        assert img_path.exists()
        captured_paths.append(img_path)
        return pytypes.SimpleNamespace(image=pil_out)

    mock_model = MagicMock()
    mock_model.callbacks = None
    mock_model.generate_image.side_effect = fake_generate

    with patch("local_image_gen._instantiate_model", return_value=mock_model):
        result = local_image_gen.generate_image(
            prompt="Oil painting style",
            model_key="flux-schnell-4bit",
            width=1024,
            height=1024,
            seed=7,
            source_image_bytes=_sample_png_bytes(),
            image_strength=0.65,
            output_dir=tmp_path,
        )

    assert len(captured_paths) == 1
    assert not captured_paths[0].exists()
    assert mock_model.generate_image.call_args.kwargs["image_strength"] == pytest.approx(0.35)
    assert result.steps == 4
    assert result.quantize == 4
    assert result.path.exists()


def test_to_mflux_image_strength_inverts_transformation_strength() -> None:
    assert local_image_gen.to_mflux_image_strength(0.10) == pytest.approx(0.90)
    assert local_image_gen.to_mflux_image_strength(0.50) == pytest.approx(0.50)
    assert local_image_gen.to_mflux_image_strength(0.65) == pytest.approx(0.35)
    assert local_image_gen.to_mflux_image_strength(0.95) == pytest.approx(0.05)
    assert local_image_gen.to_mflux_image_strength(1.0) == pytest.approx(0.0)


def test_mflux_runs_across_caller_threads_on_single_worker_and_callbacks_on_caller_thread(
    tmp_path: Path,
) -> None:
    pil_out = Image.new("RGB", (512, 512), color=(40, 180, 90))
    in_loop_list: list = []
    mock_callbacks = MagicMock()
    mock_callbacks.in_loop = in_loop_list
    mock_callbacks.register.side_effect = lambda cb: in_loop_list.append(cb)

    mlx_thread_ids: list[int] = []

    def fake_instantiate(_model_key: str, _quantize: int | None):
        mlx_thread_ids.append(threading.get_ident())
        m = MagicMock()
        m.callbacks = mock_callbacks

        def fake_generate(**kwargs):
            mlx_thread_ids.append(threading.get_ident())
            for cb in list(in_loop_list):
                cb.call_in_loop(0, kwargs["seed"], kwargs["prompt"], None, None, None)
            return pytypes.SimpleNamespace(image=pil_out)

        m.generate_image.side_effect = fake_generate
        return m

    with patch("local_image_gen._instantiate_model", side_effect=fake_instantiate):
        t_a = threading.Thread(
            target=lambda: local_image_gen.load_model("z-image-turbo-4bit")
        )
        t_a.start()
        t_a.join()

        t_b = threading.Thread(
            target=lambda: local_image_gen.generate_image(
                prompt="Sunlit coastal lighthouse",
                model_key="z-image-turbo-4bit",
                width=512,
                height=512,
                steps=4,
                seed=11,
                output_dir=tmp_path,
            )
        )
        t_b.start()
        t_b.join()

        caller_c_id: list[int] = []
        progress_threads: list[int] = []
        image_threads: list[int] = []
        progress_events: list[tuple[int, int, float]] = []

        def run_c() -> None:
            caller_c_id.append(threading.get_ident())
            local_image_gen.generate_image(
                prompt="Watercolor beach remix",
                model_key="z-image-turbo-4bit",
                width=512,
                height=512,
                steps=15,
                seed=22,
                source_image_bytes=_sample_png_bytes(),
                image_strength=0.95,
                progress_callback=lambda s, t, e: (
                    progress_threads.append(threading.get_ident()),
                    progress_events.append((s, t, e)),
                ),
                image_callback=lambda *_args: image_threads.append(
                    threading.get_ident()
                ),
                output_dir=tmp_path,
            )

        t_c = threading.Thread(target=run_c)
        t_c.start()
        t_c.join()

    assert len(mlx_thread_ids) == 3
    assert len(set(mlx_thread_ids)) == 1
    assert mlx_thread_ids[0] != caller_c_id[0]
    assert progress_threads == [caller_c_id[0]]
    assert image_threads == [caller_c_id[0]]
    assert progress_events[0][:2] == (1, 14)


def test_generate_image_dreamshaper_batch_and_img2img(tmp_path: Path) -> None:
    pil_1 = Image.new("RGB", (512, 512), color=(80, 160, 240))
    pil_2 = Image.new("RGB", (512, 512), color=(240, 160, 80))

    def fake_pipe(**kwargs):
        cb = kwargs.get("callback_on_step_end")
        if cb:
            cb(None, 0, 999, {"latents": None})
        return pytypes.SimpleNamespace(images=[pil_1, pil_2])

    mock_pipe = MagicMock(side_effect=fake_pipe)
    mock_pipe._base_scheduler_config = {"num_train_timesteps": 1000}
    progress_events: list[tuple[int, int, float]] = []

    with patch("local_image_gen._instantiate_model", return_value=mock_pipe):
        result = local_image_gen.generate_image(
            prompt="A sunny beach portrait",
            model_key="dreamshaper-8",
            width=512,
            height=512,
            steps=18,
            seed=42,
            negative_prompt="blurry",
            guidance_scale=7.0,
            batch_size=2,
            scheduler_key="unipc",
            progress_callback=lambda s, t, e: progress_events.append((s, t, e)),
            output_dir=tmp_path,
        )

    assert len(result.images) == 2
    assert result.quantize is None
    assert progress_events[0][:2] == (1, 18)

    mock_img2img_pipe = MagicMock()
    mock_img2img_pipe.return_value = pytypes.SimpleNamespace(images=[pil_1])
    with (
        patch("local_image_gen._instantiate_model", return_value=mock_pipe),
        patch(
            "diffusers.StableDiffusionImg2ImgPipeline.from_pipe",
            return_value=mock_img2img_pipe,
        ) as mock_from_pipe,
    ):
        res_i2i = local_image_gen.generate_image(
            prompt="Watercolor",
            model_key="dreamshaper-8",
            width=512,
            height=512,
            steps=15,
            seed=9,
            source_image_bytes=_sample_png_bytes(),
            image_strength=0.6,
            output_dir=tmp_path,
        )

    mock_from_pipe.assert_called_once_with(mock_pipe)
    assert res_i2i.path.exists()


def test_generate_image_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        local_image_gen.generate_image(prompt="   ", output_dir=tmp_path)

    with pytest.raises(ValueError, match="Unknown model"):
        local_image_gen.generate_image(prompt="hello", model_key="bad", output_dir=tmp_path)

    with pytest.raises(ValueError, match="batch_size"):
        local_image_gen.generate_image(prompt="hello", batch_size=0, output_dir=tmp_path)

    with pytest.raises(ValueError, match="Unknown scheduler"):
        local_image_gen.generate_image(
            prompt="hello",
            model_key="dreamshaper-8",
            scheduler_key="invalid_sched",
            output_dir=tmp_path,
        )

    with pytest.raises(ValueError, match="image_strength"):
        local_image_gen.generate_image(
            prompt="hello",
            source_image_bytes=_sample_png_bytes(),
            image_strength=1.5,
            output_dir=tmp_path,
        )


def test_encode_sd15_long_prompt_chunks_over_75_tokens(tmp_path: Path) -> None:
    import torch

    class FakeClipTokenizer:
        model_max_length = 77
        bos_token_id = 49406
        eos_token_id = 49407
        pad_token_id = 49407

        def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False):
            words = [w for w in text.split() if w]
            return {"input_ids": [100 + (i % 500) for i in range(len(words))]}

    class FakeTextEncoder:
        device = torch.device("cpu")

        def __call__(self, ids: torch.Tensor):
            return (torch.ones((ids.shape[0], ids.shape[1], 16), dtype=torch.float32),)

    fake_pipe_obj = pytypes.SimpleNamespace(
        tokenizer=FakeClipTokenizer(),
        text_encoder=FakeTextEncoder(),
    )

    # Short prompt stays on standard fast path (returns None)
    assert (
        local_image_gen._encode_sd15_long_prompt(
            fake_pipe_obj, "short prompt of five words", "blurry", "cpu"
        )
        is None
    )

    long_prompt = " ".join(f"word{i}" for i in range(110))
    chunked = local_image_gen._encode_sd15_long_prompt(
        fake_pipe_obj, long_prompt, "blurry low quality", "cpu"
    )
    assert chunked is not None
    pos_emb, neg_emb = chunked
    assert pos_emb.shape == (1, 154, 16)
    assert neg_emb.shape == (1, 154, 16)

    # End-to-end check: generate_image passes prompt_embeds / negative_prompt_embeds to DreamShaper
    captured_kwargs: dict[str, object] = {}
    pil_out = Image.new("RGB", (512, 512), color=(100, 140, 180))

    def fake_ds_call(**kwargs):
        captured_kwargs.update(kwargs)
        return pytypes.SimpleNamespace(images=[pil_out])

    mock_ds = MagicMock(side_effect=fake_ds_call)
    mock_ds._base_scheduler_config = {"num_train_timesteps": 1000}
    mock_ds.tokenizer = FakeClipTokenizer()
    mock_ds.text_encoder = FakeTextEncoder()

    with patch("local_image_gen._instantiate_model", return_value=mock_ds):
        res = local_image_gen.generate_image(
            prompt=long_prompt,
            model_key="dreamshaper-8",
            width=512,
            height=512,
            steps=4,
            seed=7,
            negative_prompt="blurry",
            output_dir=tmp_path,
        )

    assert res.path.exists()
    assert "prompt_embeds" in captured_kwargs
    assert "negative_prompt_embeds" in captured_kwargs
    assert "prompt" not in captured_kwargs
    assert captured_kwargs["prompt_embeds"].shape == (1, 154, 16)


def test_derive_batch_seed_and_aspect_matched_dimensions() -> None:
    assert local_image_gen.derive_batch_seed(42, 0) == 42
    s1 = local_image_gen.derive_batch_seed(42, 1)
    s2 = local_image_gen.derive_batch_seed(42, 2)
    assert len({42, s1, s2}) == 3
    assert s1 != 43  # Non-adjacent hash-mixed seed
    assert local_image_gen.derive_batch_seed(42, 1) == s1

    # Portrait 600x1200 photo stays portrait (width < height) and 16px-snapped
    portrait = Image.new("RGB", (600, 1200), color=(10, 20, 30))
    buf_p = io.BytesIO()
    portrait.save(buf_p, format="PNG")
    pw, ph = local_image_gen.compute_aspect_matched_dimensions(buf_p.getvalue())
    assert pw < ph and pw % 16 == 0 and ph % 16 == 0
    assert abs((pw / ph) - 0.5) < 0.05

    # Landscape 1920x1080 photo stays landscape (width > height) and 16px-snapped
    landscape = Image.new("RGB", (1920, 1080), color=(10, 20, 30))
    buf_l = io.BytesIO()
    landscape.save(buf_l, format="PNG")
    lw, lh = local_image_gen.compute_aspect_matched_dimensions(buf_l.getvalue())
    assert lw > lh and lw % 16 == 0 and lh % 16 == 0
    assert abs((lw / lh) - (16 / 9)) < 0.08


def test_generate_image_face_variety_auto_locked_and_i2i_preservation(tmp_path: Path) -> None:
    pil_out = Image.new("RGB", (512, 512), color=(90, 120, 150))
    seen_calls: list[dict[str, object]] = []

    def fake_generate(**kwargs):
        seen_calls.append(dict(kwargs))
        return pytypes.SimpleNamespace(image=pil_out)

    mock_model = MagicMock()
    mock_model.callbacks = None
    mock_model.generate_image.side_effect = fake_generate

    with patch("local_image_gen._instantiate_model", return_value=mock_model):
        # Auto mode on a batch of 3 gives 3 distinct face prompts & 3 distinct seeds
        res_auto = local_image_gen.generate_image(
            prompt="Photorealistic photograph of a Korean young woman in a cafe. Soft daylight.",
            model_key="z-image-turbo-4bit",
            width=512,
            height=512,
            steps=4,
            seed=100,
            batch_size=3,
            face_variety="auto",
            output_dir=tmp_path,
        )
        assert len(seen_calls) == 3
        prompts = [str(c["prompt"]) for c in seen_calls]
        seeds = [int(c["seed"]) for c in seen_calls]
        assert len(set(prompts)) == 3
        assert all("Distinct individual facial features:" in p for p in prompts)
        assert len(set(seeds)) == 3
        assert len(set(res_auto.face_seeds)) == 3
        assert res_auto.prompts_used == prompts

        # Locked mode reuses identical face descriptor across batch while noise seeds differ
        seen_calls.clear()
        res_locked = local_image_gen.generate_image(
            prompt="Photorealistic photograph of a Korean young woman in a cafe. Soft daylight.",
            model_key="z-image-turbo-4bit",
            width=512,
            height=512,
            steps=4,
            seed=100,
            batch_size=2,
            face_variety="locked",
            face_seed=7777,
            output_dir=tmp_path,
        )
        assert res_locked.face_seeds == [7777, 7777]
        assert seen_calls[0]["prompt"] == seen_calls[1]["prompt"]
        assert "Distinct individual facial features:" in str(seen_calls[0]["prompt"])
        assert seen_calls[0]["seed"] != seen_calls[1]["seed"]

        # Image-to-Image must never inject random face traits even if face_variety='auto'
        seen_calls.clear()
        local_image_gen.generate_image(
            prompt="Portrait of a young woman in watercolor style",
            model_key="z-image-turbo-4bit",
            width=512,
            height=512,
            steps=4,
            seed=100,
            source_image_bytes=_sample_png_bytes(),
            image_strength=0.5,
            face_variety="auto",
            output_dir=tmp_path,
        )
        assert seen_calls[0]["prompt"] == "Portrait of a young woman in watercolor style"

    # Diffusers batch with face_variety='auto' runs distinct prompts per image
    ds_prompts: list[str] = []

    def fake_ds(**kwargs):
        ds_prompts.append(str(kwargs.get("prompt", "")))
        return pytypes.SimpleNamespace(images=[pil_out])

    mock_ds = MagicMock(side_effect=fake_ds)
    mock_ds._base_scheduler_config = {"num_train_timesteps": 1000}
    with patch("local_image_gen._instantiate_model", return_value=mock_ds):
        res_ds = local_image_gen.generate_image(
            prompt="Korean young woman, walking in Seoul, golden hour",
            model_key="dreamshaper-8",
            width=512,
            height=512,
            steps=4,
            seed=55,
            batch_size=2,
            face_variety="auto",
            output_dir=tmp_path,
        )
    assert len(ds_prompts) == 2
    assert len(set(ds_prompts)) == 2
    assert len(res_ds.images) == 2


def test_encode_sd15_weighted_prompt_scales_embeddings_and_strips_for_mflux(tmp_path: Path) -> None:
    import torch

    class FakeClipTokenizer:
        model_max_length = 77
        bos_token_id = 49406
        eos_token_id = 49407
        pad_token_id = 49407

        def __call__(self, text: str, add_special_tokens: bool = False, truncation: bool = False):
            words = [w for w in text.split() if w]
            return {"input_ids": [100 + (i % 500) for i in range(len(words))]}

    class ZeroMeanTextEncoder:
        device = torch.device("cpu")

        def __call__(self, ids: torch.Tensor):
            # Alternating +1 / -1 simulates zero-mean CLIP final_layer_norm output
            pattern = torch.tensor(
                [1.0 if i % 2 == 0 else -1.0 for i in range(16)], dtype=torch.float32
            )
            return (pattern.view(1, 1, 16).expand(ids.shape[0], ids.shape[1], 16).clone(),)

    fake_pipe = pytypes.SimpleNamespace(
        tokenizer=FakeClipTokenizer(),
        text_encoder=ZeroMeanTextEncoder(),
    )

    # Short weighted prompt (<75 tokens) MUST use weighted embedding path
    weighted = local_image_gen._encode_sd15_long_prompt(
        fake_pipe,
        "portrait of woman, (red silk hanfu:1.4), sunlight",
        "blurry",
        "cpu",
    )
    assert weighted is not None
    pos_emb, neg_emb = weighted
    assert pos_emb.shape == (1, 77, 16)
    assert neg_emb.shape == (1, 77, 16)
    # RMS preserved (~1.0), no NaN/Inf, no sign flip on zero-mean embeddings
    assert torch.isfinite(pos_emb).all()
    assert abs(float(pos_emb.float().pow(2).mean().sqrt()) - 1.0) < 1e-4
    # Token 1 ("portrait", weight 1.0) vs token 4 ("red", weight 1.4): exact 1.4x ratio & same sign
    unweighted_norm = float(pos_emb[0, 1].norm())
    emphasized_norm = float(pos_emb[0, 4].norm())
    assert abs((emphasized_norm / unweighted_norm) - 1.4) < 1e-3
    assert float(pos_emb[0, 4, 0]) > 0.0

    # Long weighted prompt (>75 tokens) chunks cleanly across 2 CLIP windows
    long_weighted = " ".join(f"tok{i}" for i in range(80)) + " (golden lantern:1.3)"
    long_res = local_image_gen._encode_sd15_long_prompt(fake_pipe, long_weighted, "", "cpu")
    assert long_res is not None
    assert long_res[0].shape == (1, 154, 16)
    assert long_res[1].shape == (1, 154, 16)

    # End-to-end: DreamShaper uses prompt_embeds for weighted prompt
    ds_kwargs: dict[str, object] = {}
    pil_out = Image.new("RGB", (512, 512), color=(90, 130, 170))

    def fake_ds_call(**kwargs):
        ds_kwargs.update(kwargs)
        return pytypes.SimpleNamespace(images=[pil_out])

    mock_ds = MagicMock(side_effect=fake_ds_call)
    mock_ds._base_scheduler_config = {"num_train_timesteps": 1000}
    mock_ds.tokenizer = FakeClipTokenizer()
    mock_ds.text_encoder = ZeroMeanTextEncoder()

    with patch("local_image_gen._instantiate_model", return_value=mock_ds):
        local_image_gen.generate_image(
            prompt="portrait, (red silk hanfu:1.3)",
            model_key="dreamshaper-8",
            width=512,
            height=512,
            steps=4,
            seed=11,
            negative_prompt="blurry",
            output_dir=tmp_path,
        )
    assert "prompt_embeds" in ds_kwargs
    assert "prompt" not in ds_kwargs

    # End-to-end: MLX/Z-Image strips (term:1.3) syntax cleanly before model.generate_image
    seen_mflux_prompts: list[str] = []

    class FakeMflux:
        def generate_image(self, **kwargs):
            seen_mflux_prompts.append(str(kwargs["prompt"]))
            return pytypes.SimpleNamespace(image=pil_out)

    with patch("local_image_gen._instantiate_model", return_value=FakeMflux()):
        local_image_gen.generate_image(
            prompt="portrait, (red silk hanfu:1.3)",
            model_key="z-image-turbo-4bit",
            width=512,
            height=512,
            steps=4,
            seed=11,
            face_variety="off",
            output_dir=tmp_path,
        )
    assert seen_mflux_prompts == ["portrait, red silk hanfu"]


def test_windows_platform_models_telemetry_and_diffusers_zimage_flux(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(local_image_gen, "_HARDWARE_PROFILE_CACHE", None)
    with (
        patch("local_image_gen.is_mlx_supported", return_value=False),
        patch.object(local_image_gen.sys, "platform", "win32"),
    ):
        avail = local_image_gen.get_available_model_keys()
        assert avail == ["dreamshaper-8", "z-image-turbo-diffusers", "flux-schnell-diffusers"]

        with patch("subprocess.run") as mock_sub:
            tel = local_image_gen.get_system_telemetry()
            # Must never invoke macOS pmset on Windows
            assert all(
                (call.args[0][0] if call.args else "") != "pmset"
                for call in mock_sub.call_args_list
            )
            assert tel["os"] == "windows"
            assert tel["memory_label"] == "System RAM"
            assert tel["low_power_mode"] is False

        with pytest.raises(RuntimeError, match="Apple Silicon MLX"):
            local_image_gen._instantiate_model("z-image-turbo-4bit", 4)

    monkeypatch.setattr(local_image_gen, "_HARDWARE_PROFILE_CACHE", None)

    # End-to-end Diffusers Z-Image Turbo T2I + I2I + FLUX Schnell T2I
    pil_out = Image.new("RGB", (512, 512), color=(110, 180, 130))
    captured: list[dict[str, object]] = []

    def fake_pipe(**kwargs):
        captured.append(dict(kwargs))
        cb = kwargs.get("callback_on_step_end")
        if cb:
            cb(None, 0, 100, {"latents": None})
        return pytypes.SimpleNamespace(images=[pil_out])

    mock_z = MagicMock(side_effect=fake_pipe)
    with patch("local_image_gen._instantiate_model", return_value=mock_z):
        res_z = local_image_gen.generate_image(
            prompt="portrait of woman, (red silk hanfu:1.3)",
            model_key="z-image-turbo-diffusers",
            width=512,
            height=512,
            steps=4,
            seed=7,
            face_variety="off",
            output_dir=tmp_path,
        )
    assert res_z.path.exists()
    # Weight syntax stripped for Qwen3 / Z-Image Diffusers
    assert captured[-1]["prompt"] == "portrait of woman, red silk hanfu"
    assert captured[-1]["guidance_scale"] == 0.0
    assert "negative_prompt" not in captured[-1]

    mock_z_i2i = MagicMock(side_effect=fake_pipe)
    with (
        patch("local_image_gen._instantiate_model", return_value=mock_z),
        patch("diffusers.ZImageImg2ImgPipeline.from_pipe", return_value=mock_z_i2i),
    ):
        res_zi2i = local_image_gen.generate_image(
            prompt="watercolor remix",
            model_key="z-image-turbo-diffusers",
            width=512,
            height=512,
            steps=4,
            seed=8,
            source_image_bytes=_sample_png_bytes(),
            image_strength=0.6,
            output_dir=tmp_path,
        )
    assert res_zi2i.path.exists()
    assert captured[-1]["width"] == 512 and captured[-1]["height"] == 512

    mock_flux = MagicMock(side_effect=fake_pipe)
    with patch("local_image_gen._instantiate_model", return_value=mock_flux):
        res_f = local_image_gen.generate_image(
            prompt="neon cyberpunk street",
            model_key="flux-schnell-diffusers",
            width=512,
            height=512,
            steps=4,
            seed=9,
            face_variety="off",
            output_dir=tmp_path,
        )
    assert res_f.path.exists()
    assert captured[-1]["prompt"] == "neon cyberpunk street"
