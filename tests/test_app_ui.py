"""UI smoke & interaction tests for Streamlit app.py."""

from __future__ import annotations

import io
from pathlib import Path
import sys
import types as pytypes
from unittest.mock import patch

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import local_image_gen
import local_video_gen
import prompt_builder

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


@pytest.fixture(autouse=True)
def _isolated_saved_prompts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    saved_path = tmp_path / "saved_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))
    return saved_path


def test_app_loads_and_builder_random_preset_and_clear() -> None:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    assert not at.exception
    assert len(at.title) == 1
    assert at.title[0].value == "Local AI Image Studio"
    assert at.session_state["active_page"] == "Text-to-Image"

    # Click Random Preset button
    rand_btn = [b for b in at.button if b.key == "t2i_random_preset_btn"][0]
    rand_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["last_preset_name"]
    for field_key in ("art_style", "nation", "subject", "face", "clothes", "pose", "action", "background", "style"):
        assert at.session_state[f"t2i_field_{field_key}"]

    # Click Clear Fields button
    clear_btn = [b for b in at.button if b.key == "t2i_clear_fields_btn"][0]
    clear_btn.click().run(timeout=15)
    assert not at.exception
    for field_key in ("art_style", "nation", "subject", "face", "clothes", "pose", "action", "background", "style"):
        assert not at.session_state[f"t2i_field_{field_key}"]


def test_send_to_image_to_image_auto_switches_page() -> None:
    img = Image.new("RGB", (64, 64), color=(100, 180, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)

    # Simulate clicking Send to Image-to-Image when a generated result is present
    import types as pytypes

    at.session_state["last_t2i_result"] = pytypes.SimpleNamespace(
        path=Path("outputs/images/test_sample.png"),
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=5.0,
        images=[(Path("outputs/images/test_sample.png"), png_bytes)],
    )
    at.run(timeout=15)
    assert not at.exception

    send_btn = [b for b in at.button if b.key == "t2i_send_to_i2i"][0]
    send_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["active_page"] == "Image-to-Image"
    assert at.session_state["i2i_source_mode"] == "Sent from Text-to-Image / Gallery"
    assert at.session_state["i2i_source_image"]["name"] == "test_sample.png"


def test_prompts_persist_after_generate_across_reopen_and_page_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "custom_saved_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    img = Image.new("RGB", (64, 64), color=(100, 180, 220))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fake_result = local_image_gen.LocalImageResult(
        path=tmp_path / "out.png",
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=1.2,
        images=[(tmp_path / "out.png", png_bytes)],
    )
    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )

    with (
        patch.object(local_image_gen.download_manager, "get_status", return_value=fake_done_status),
        patch("local_image_gen.generate_image", return_value=fake_result),
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)

        face_opt = "celestial donghua goddess face, flawless luminous jade skin, long upturned phoenix eyes, delicate crimson lip tint, serene majesty"
        [w for w in at.selectbox if w.key == "t2i_field_art_style"][0].set_value("Donghua (3D Chinese Animation)").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_nation"][0].set_value("Chinese").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_subject"][0].set_value("martial arts heroine").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_face"][0].set_value(face_opt).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_action"][0].set_value("standing gracefully").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_background"][0].set_value("misty floating mountain peaks and ancient Chinese pavilion above a sea of clouds").run(timeout=15)
        [w for w in at.text_area if w.key == "t2i_prompt"][0].input("golden hour rim light").run(timeout=15)

        gen_btn = [b for b in at.button if b.key == "t2i_generate_btn"][0]
        gen_btn.click().run(timeout=15)
        assert not at.exception
        assert saved_path.exists()

        # Switch away to Image-to-Image and back to Text-to-Image
        at.segmented_control[0].set_value("Image-to-Image").run(timeout=15)
        assert not at.exception
        at.segmented_control[0].set_value("Text-to-Image").run(timeout=15)
        assert not at.exception
        assert [w for w in at.selectbox if w.key == "t2i_field_art_style"][0].value == "Donghua (3D Chinese Animation)"
        assert [w for w in at.selectbox if w.key == "t2i_field_nation"][0].value == "Chinese"
        assert [w for w in at.selectbox if w.key == "t2i_field_subject"][0].value == "martial arts heroine"
        assert [w for w in at.selectbox if w.key == "t2i_field_face"][0].value == face_opt
        assert [w for w in at.selectbox if w.key == "t2i_field_action"][0].value == "standing gracefully"
        assert [w for w in at.selectbox if w.key == "t2i_field_background"][0].value == "misty floating mountain peaks and ancient Chinese pavilion above a sea of clouds"
        assert [w for w in at.text_area if w.key == "t2i_prompt"][0].value == "golden hour rim light"

    # Reopen a brand-new AppTest session (simulates closing & reopening the app)
    reopened = AppTest.from_file(APP_PATH)
    reopened.run(timeout=15)
    assert not reopened.exception
    assert [w for w in reopened.selectbox if w.key == "t2i_field_art_style"][0].value == "Donghua (3D Chinese Animation)"
    assert [w for w in reopened.selectbox if w.key == "t2i_field_nation"][0].value == "Chinese"
    assert [w for w in reopened.selectbox if w.key == "t2i_field_subject"][0].value == "martial arts heroine"
    assert [w for w in reopened.selectbox if w.key == "t2i_field_face"][0].value == face_opt
    assert [w for w in reopened.selectbox if w.key == "t2i_field_action"][0].value == "standing gracefully"
    assert [w for w in reopened.selectbox if w.key == "t2i_field_background"][0].value == "misty floating mountain peaks and ancient Chinese pavilion above a sea of clouds"
    assert [w for w in reopened.text_area if w.key == "t2i_prompt"][0].value == "golden hour rim light"


def test_text_to_video_page_loads_and_persists_prompt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "video_saved_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )
    idle_video_status = local_video_gen.VideoJobStatus(
        status="idle",
        model_key="wan2.2-ti2v-5b-q8",
    )

    with (
        patch.object(local_video_gen.video_download_manager, "get_status", return_value=fake_done_status),
        patch.object(local_video_gen.video_job_manager, "get_status", return_value=idle_video_status),
        patch.object(local_video_gen.video_job_manager, "start", return_value=idle_video_status) as mock_vstart,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        at.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
        assert not at.exception

        v_model_sel = [w for w in at.selectbox if w.key == "t2v_model_key"][0]
        assert v_model_sel.value == "wan2.2-ti2v-5b-q8"

        [w for w in at.text_area if w.key == "t2v_prompt"][0].input("A young woman walking on a sunset beach").run(timeout=15)
        [b for b in at.button if b.key == "t2v_random_preset_btn"][0].click().run(timeout=15)
        assert not at.exception
        assert at.session_state["last_video_preset_name"]
        [b for b in at.button if b.key == "t2v_clear_fields_btn"][0].click().run(timeout=15)
        assert not at.exception
        assert not at.session_state["t2v_field_camera_movement"]

        cam_opt = "smooth slow dolly-in toward subject"
        mot_opt = "walking forward slowly and turning head toward camera"
        [w for w in at.selectbox if w.key == "t2v_field_camera_movement"][0].set_value(cam_opt).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2v_field_subject_motion"][0].set_value(mot_opt).run(timeout=15)
        [b for b in at.button if b.key == "t2v_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_vstart.assert_called_once()
        assert saved_path.exists()

    reopened = AppTest.from_file(APP_PATH)
    reopened.run(timeout=15)
    reopened.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
    assert not reopened.exception
    assert [w for w in reopened.selectbox if w.key == "t2v_field_camera_movement"][0].value == cam_opt
    assert [w for w in reopened.selectbox if w.key == "t2v_field_subject_motion"][0].value == mot_opt
    assert [w for w in reopened.text_area if w.key == "t2v_prompt"][0].value == "A young woman walking on a sunset beach"


def test_i2i_saved_gallery_uses_visual_picker_without_filename_selectbox(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gallery_dir = tmp_path / "gallery"
    gallery_dir.mkdir(parents=True)
    img1 = gallery_dir / "first.png"
    img2 = gallery_dir / "second.png"
    Image.new("RGB", (64, 64), color=(220, 40, 40)).save(img1, format="PNG")
    Image.new("RGB", (64, 64), color=(40, 220, 80)).save(img2, format="PNG")

    monkeypatch.setattr(local_image_gen, "OUTPUT_IMAGES_DIR", gallery_dir)

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    at.segmented_control[0].set_value("Image-to-Image").run(timeout=15)
    assert not at.exception

    at.segmented_control(key="i2i_source_mode").set_value("Saved Gallery Image").run(timeout=15)
    assert not at.exception
    assert not [w for w in at.selectbox if w.key == "i2i_gallery_pick"]

    pick_buttons = [b for b in at.button if (b.key or "").startswith("i2i_pick_")]
    assert len(pick_buttons) == 2

    target_btn = [b for b in pick_buttons if b.label == "Select"][0]
    expected_path = (
        str(img1) if target_btn.key.endswith("first.png") else str(img2)
    )
    target_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["i2i_selected_gallery_path"] == expected_path


def test_t2i_direct_custom_prompt_mode_ignores_builder_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "direct_mode_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(120, 180, 220)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fake_result = local_image_gen.LocalImageResult(
        path=tmp_path / "out.png",
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=1.0,
        images=[(tmp_path / "out.png", png_bytes)],
    )
    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )

    with (
        patch.object(local_image_gen.download_manager, "get_status", return_value=fake_done_status),
        patch("local_image_gen.generate_image", return_value=fake_result) as mock_gen,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)

        [w for w in at.selectbox if w.key == "t2i_field_nation"][0].set_value("Korean").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_subject"][0].set_value("fashion model").run(timeout=15)

        at.segmented_control(key="t2i_prompt_mode").set_value("Direct Custom Prompt").run(timeout=15)
        assert not at.exception

        exact_prompt = "A sleek red sports car parked under Tokyo neon lights in rain"
        [w for w in at.text_area if w.key == "t2i_prompt"][0].input(exact_prompt).run(timeout=15)
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_gen.assert_called_once()
        assert mock_gen.call_args.kwargs["prompt"] == exact_prompt

        # Switching back to Prompt Builder preserves earlier saved builder selections
        at.segmented_control(key="t2i_prompt_mode").set_value("Prompt Builder").run(timeout=15)
        assert not at.exception
        assert [w for w in at.selectbox if w.key == "t2i_field_nation"][0].value == "Korean"
        assert [w for w in at.selectbox if w.key == "t2i_field_subject"][0].value == "fashion model"


def test_t2i_face_identity_auto_and_lock_face_button(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "face_id_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(80, 140, 210)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fake_result = local_image_gen.LocalImageResult(
        path=tmp_path / "portrait.png",
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=1.1,
        images=[(tmp_path / "portrait.png", png_bytes)],
        face_seeds=[987654],
        prompts_used=["Korean young woman. Distinct individual facial features: heart-shaped face."],
    )
    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )

    with (
        patch.object(local_image_gen.download_manager, "get_status", return_value=fake_done_status),
        patch("local_image_gen.generate_image", return_value=fake_result) as mock_gen,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        assert at.session_state["t2i_face_variety"] == "auto"

        [w for w in at.text_area if w.key == "t2i_prompt"][0].input("Korean young woman smiling").run(timeout=15)
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_gen.assert_called_once()
        assert mock_gen.call_args.kwargs["face_variety"] == "auto"

        lock_btn = [b for b in at.button if b.key == "t2i_lock_face_0"][0]
        lock_btn.click().run(timeout=15)
        assert not at.exception
        assert at.session_state["t2i_face_variety"] == "locked"
        assert at.session_state["t2i_locked_face_seed"] == 987654


def test_t2v_direct_custom_prompt_mode_ignores_builder_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "video_direct_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )
    idle_video_status = local_video_gen.VideoJobStatus(
        status="idle",
        model_key="wan2.2-ti2v-5b-q8",
    )

    with (
        patch.object(local_video_gen.video_download_manager, "get_status", return_value=fake_done_status),
        patch.object(local_video_gen.video_job_manager, "get_status", return_value=idle_video_status),
        patch.object(local_video_gen.video_job_manager, "start", return_value=idle_video_status) as mock_vstart,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        at.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
        assert not at.exception

        # Populate a builder dropdown first, then switch to Direct Custom Prompt
        [w for w in at.selectbox if w.key == "t2v_field_video_subject"][0].set_value(
            "cute young Korean woman in a cream linen blazer"
        ).run(timeout=15)
        at.segmented_control(key="t2v_prompt_mode").set_value("Direct Custom Prompt").run(timeout=15)
        assert not at.exception

        exact_v_prompt = "A golden retriever running across a snowy mountain meadow at sunrise"
        [w for w in at.text_area if w.key == "t2v_prompt"][0].input(exact_v_prompt).run(timeout=15)
        [b for b in at.button if b.key == "t2v_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_vstart.assert_called_once()
        assert mock_vstart.call_args.kwargs["prompt"] == exact_v_prompt
        assert mock_vstart.call_args.kwargs["face_variety"] == "auto"


def test_t2i_body_type_dropdown_applies_full_and_half_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "body_type_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(110, 150, 200)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fake_result = local_image_gen.LocalImageResult(
        path=tmp_path / "out.png",
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=1.0,
        images=[(tmp_path / "out.png", png_bytes)],
    )
    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )

    with (
        patch.object(local_image_gen.download_manager, "get_status", return_value=fake_done_status),
        patch("local_image_gen.generate_image", return_value=fake_result) as mock_gen,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)

        body_sel = [w for w in at.selectbox if w.key == "t2i_body_type"][0]
        assert body_sel.value == "auto"

        [w for w in at.text_area if w.key == "t2i_prompt"][0].input("Korean woman in navy blazer").run(timeout=15)
        body_sel.set_value("full_body").run(timeout=15)
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        assert mock_gen.call_args.kwargs["prompt"].startswith("Full-body wide shot from head to toe")

        [w for w in at.selectbox if w.key == "t2i_body_type"][0].set_value("half_body").run(timeout=15)
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        assert mock_gen.call_args.kwargs["prompt"].startswith("Half-body medium portrait shot framed from the waist up")


def test_video_gallery_page_gallery_tabs_and_completed_video_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import imageio
    import numpy as np

    vid_dir = tmp_path / "videos"
    img_dir = tmp_path / "images"
    vid_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)

    sample_img = img_dir / "sample.png"
    Image.new("RGB", (64, 64), color=(50, 120, 200)).save(sample_img, format="PNG")

    sample_mp4 = vid_dir / "clip_test.mp4"
    with imageio.get_writer(str(sample_mp4), fps=24, codec="libx264", pixelformat="yuv420p") as w:
        for i in range(4):
            w.append_data(np.full((64, 64, 3), 40 + i * 20, dtype=np.uint8))

    monkeypatch.setattr(local_image_gen, "OUTPUT_IMAGES_DIR", img_dir)
    monkeypatch.setattr(local_video_gen, "OUTPUT_VIDEOS_DIR", vid_dir)

    completed_status = local_video_gen.VideoJobStatus(
        status="completed",
        model_key="wan2.2-ti2v-5b-q8",
        stage="Complete",
        step=24,
        total_steps=24,
        percent=100.0,
        elapsed_seconds=42.5,
        output_path=sample_mp4,
        seed=123,
        face_seed=445566,
        prompt_used="A Korean woman walking along a sunlit shoreline.",
        width=832,
        height=480,
        num_frames=73,
        steps=24,
    )

    with patch.object(local_video_gen.video_job_manager, "get_status", return_value=completed_status):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)

        # Open dedicated Video Gallery page next to Gallery
        at.segmented_control[0].set_value("Video Gallery").run(timeout=15)
        assert not at.exception
        cont_btns = [b for b in at.button if (b.key or "").startswith("vgal_vcont_")]
        assert len(cont_btns) == 1

        # Clicking Continue extracts final frame and jumps straight to Text-to-Video I2V
        cont_btns[0].click().run(timeout=15)
        assert not at.exception
        assert at.session_state["active_page"] == "Text-to-Video"
        assert at.session_state["t2v_use_source_image"] is True
        assert at.session_state["t2v_source_image"]["name"] == "clip_test_last_frame.png"

        # Completed video output panel exposes Lock This Face & Continue Video
        lock_btn = [b for b in at.button if b.key == "t2v_lock_face_btn"][0]
        lock_btn.click().run(timeout=15)
        assert not at.exception
        assert at.session_state["t2v_face_variety"] == "locked"
        assert at.session_state["t2v_locked_face_seed"] == 445566
        assert at.session_state["t2i_locked_face_seed"] == 445566

        # Gallery page renders Generated Images & Generated Videos tabs cleanly
        at.segmented_control[0].set_value("Gallery").run(timeout=15)
        assert not at.exception


def test_t2i_high_priority_picker_dreamshaper_zimage_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "prio_t2i_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(140, 120, 200)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    fake_result = local_image_gen.LocalImageResult(
        path=tmp_path / "prio_out.png",
        image_bytes=png_bytes,
        seed=42,
        width=512,
        height=512,
        steps=9,
        model_key="z-image-turbo-4bit",
        quantize=4,
        elapsed_seconds=1.0,
        images=[(tmp_path / "prio_out.png", png_bytes)],
    )
    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )

    with (
        patch.object(local_image_gen.download_manager, "get_status", return_value=fake_done_status),
        patch("local_image_gen.generate_image", return_value=fake_result) as mock_gen,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        assert not at.exception

        clothes_opt = prompt_builder.FIELD_OPTIONS["clothes"][0]
        bg_opt = prompt_builder.FIELD_OPTIONS["background"][0]
        [w for w in at.selectbox if w.key == "t2i_field_subject"][0].set_value("young woman").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_clothes"][0].set_value(clothes_opt).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_field_background"][0].set_value(bg_opt).run(timeout=15)

        [w for w in at.multiselect if w.key == "t2i_priority_fields"][0].select("clothes").select("background").run(timeout=15)
        [w for w in at.selectbox if w.key == "t2i_priority_level"][0].set_value("max").run(timeout=15)
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_gen.assert_called_once()
        z_prompt = mock_gen.call_args.kwargs["prompt"]
        assert "Most importantly:" in z_prompt
        assert "Must clearly show:" in z_prompt

        # Switch sidebar model to DreamShaper 8 -> weighted (clause:1.45) + auto priority negatives
        [w for w in at.sidebar.selectbox if w.key == "sidebar_model_key"][0].set_value("dreamshaper-8").run(timeout=15)
        assert not at.exception
        [b for b in at.button if b.key == "t2i_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        ds_prompt = mock_gen.call_args.kwargs["prompt"]
        ds_neg = mock_gen.call_args.kwargs["negative_prompt"]
        assert ":1.45)" in ds_prompt
        assert "wrong outfit" in ds_neg
        assert "wrong location" in ds_neg

    # Reopen app: High Priority selections & strength persist from saved_prompts.json
    reopened = AppTest.from_file(APP_PATH)
    reopened.run(timeout=15)
    assert not reopened.exception
    assert [w for w in reopened.multiselect if w.key == "t2i_priority_fields"][0].value == [
        "clothes",
        "background",
    ]
    assert [w for w in reopened.selectbox if w.key == "t2i_priority_level"][0].value == "max"


def test_t2v_and_i2i_high_priority_pickers_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "prio_t2v_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    fake_done_status = pytypes.SimpleNamespace(
        status="completed",
        progress=pytypes.SimpleNamespace(
            downloaded_bytes=100,
            total_bytes=100,
            percent=100.0,
            speed_mb_s=0.0,
            eta_seconds=0.0,
            files_done=1,
            files_total=1,
            status="Complete",
        ),
        error=None,
    )
    idle_video_status = local_video_gen.VideoJobStatus(
        status="idle",
        model_key="wan2.2-ti2v-5b-q8",
    )

    with (
        patch.object(local_video_gen.video_download_manager, "get_status", return_value=fake_done_status),
        patch.object(local_video_gen.video_job_manager, "get_status", return_value=idle_video_status),
        patch.object(local_video_gen.video_job_manager, "start", return_value=idle_video_status) as mock_vstart,
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        at.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
        assert not at.exception

        [w for w in at.selectbox if w.key == "t2v_field_video_subject"][0].set_value(
            "cute young Korean woman in a cream linen blazer"
        ).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2v_field_camera_movement"][0].set_value(
            "smooth slow dolly-in toward subject"
        ).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2v_field_video_lighting"][0].set_value(
            "warm golden hour sunlight casting soft halo rim glow"
        ).run(timeout=15)
        [w for w in at.multiselect if w.key == "t2v_priority_fields"][0].select("video_lighting").select(
            "camera_movement"
        ).run(timeout=15)
        [w for w in at.selectbox if w.key == "t2v_priority_level"][0].set_value("strong").run(timeout=15)
        [b for b in at.button if b.key == "t2v_generate_btn"][0].click().run(timeout=15)
        assert not at.exception
        mock_vstart.assert_called_once()
        v_prompt = mock_vstart.call_args.kwargs["prompt"]
        v_neg = mock_vstart.call_args.kwargs["negative_prompt"]
        assert "Lighting: warm golden hour sunlight" in v_prompt
        assert "Accurately render the exact specified lighting mood and camera movement." in v_prompt
        assert "static camera" in v_neg
        assert "flickering light" in v_neg

        # Image-to-Image High Priority Focus controls load and update cleanly
        at.segmented_control[0].set_value("Image-to-Image").run(timeout=15)
        assert not at.exception
        [w for w in at.text_area if w.key == "i2i_prompt"][0].input("oil painting remix").run(timeout=15)
        [w for w in at.multiselect if w.key == "i2i_priority_fields"][0].select("preserve_face").select(
            "strong_remix"
        ).run(timeout=15)
        assert not at.exception

    reopened = AppTest.from_file(APP_PATH)
    reopened.run(timeout=15)
    reopened.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
    assert not reopened.exception
    assert [w for w in reopened.multiselect if w.key == "t2v_priority_fields"][0].value == [
        "video_lighting",
        "camera_movement",
    ]
    assert [w for w in reopened.selectbox if w.key == "t2v_priority_level"][0].value == "strong"


def test_windows_ui_loads_with_diffusers_models_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "win_ui_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    win_hw = {
        "os": "windows",
        "accelerator": "cuda",
        "device_label": "NVIDIA GEFORCE RTX 4080 · 16 GB VRAM",
        "gpu_name": "NVIDIA GeForce RTX 4080",
        "vram_total_gb": 16.0,
        "memory_label": "System RAM",
        "mlx_available": False,
        "cuda_available": True,
        "mps_available": False,
    }
    win_tel = {
        "cpu_percent": 18.0,
        "ram_used_gb": 12.0,
        "ram_total_gb": 32.0,
        "ram_percent": 37.5,
        "low_power_mode": False,
        "os": "windows",
        "accelerator": "cuda",
        "device_label": win_hw["device_label"],
        "memory_label": "System RAM",
        "vram_used_gb": 2.4,
        "vram_total_gb": 16.0,
        "vram_percent": 15.0,
    }

    with (
        patch("local_image_gen.is_mlx_supported", return_value=False),
        patch("local_image_gen.is_mlx_video_supported", return_value=False),
        patch("local_video_gen.is_mlx_video_supported", return_value=False),
        patch("local_image_gen.get_hardware_profile", return_value=win_hw),
        patch("local_image_gen.get_system_telemetry", return_value=win_tel),
    ):
        at = AppTest.from_file(APP_PATH)
        at.run(timeout=15)
        assert not at.exception

        model_sel = [w for w in at.sidebar.selectbox if w.key == "sidebar_model_key"][0]
        assert model_sel.value == "dreamshaper-8"
        assert len(model_sel.options) == 3
        assert any("DreamShaper 8" in o for o in model_sel.options)
        assert any("Z-Image Turbo (CUDA / CPU)" in o for o in model_sel.options)
        assert any("FLUX.1 Schnell (CUDA / CPU)" in o for o in model_sel.options)
        assert not any("MLX" in o for o in model_sel.options)

        at.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
        assert not at.exception
        v_sel = [w for w in at.selectbox if w.key == "t2v_model_key"][0]
        assert v_sel.value == "wan2.2-ti2v-5b-diffusers"


def test_t2i_and_t2v_conflict_resolver_buttons_fix_conflicts_in_one_click(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "conflict_fix_prompts.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception

    # Trigger 2 simultaneous T2I conflicts: Pose vs Action + Photoreal vs Stylized CGI
    pose_stand = next(o for o in prompt_builder.FIELD_OPTIONS["pose"] if "standing" in o.lower())
    action_walk = next(o for o in prompt_builder.FIELD_OPTIONS["action"] if "walking" in o.lower())
    cgi_style = next(
        o
        for o in prompt_builder.FIELD_OPTIONS["style"]
        if any(m in o.lower() for m in ("unreal engine", "3d render", "cgi", "anime"))
    )
    [w for w in at.selectbox if w.key == "t2i_field_art_style"][0].set_value(
        "Realistic (Photorealistic)"
    ).run(timeout=15)
    [w for w in at.selectbox if w.key == "t2i_field_pose"][0].set_value(pose_stand).run(timeout=15)
    [w for w in at.selectbox if w.key == "t2i_field_action"][0].set_value(action_walk).run(timeout=15)
    [w for w in at.selectbox if w.key == "t2i_field_style"][0].set_value(cgi_style).run(timeout=15)

    assert len(at.warning) >= 2
    fix_all_btn = [b for b in at.button if b.key == "t2i_fix_all_conflicts"][0]
    fix_all_btn.click().run(timeout=15)
    assert not at.exception
    assert not [b for b in at.button if (b.key or "").startswith("t2i_fix_")]
    assert at.session_state["t2i_field_pose"] is None
    assert at.session_state["t2i_field_action"] == action_walk

    # Video conflict single-click fix: stylized video + live-action camera
    at.segmented_control[0].set_value("Text-to-Video").run(timeout=15)
    live_cam = next(
        o for o in prompt_builder.VIDEO_FIELD_OPTIONS["video_camera"] if "kodak" in o.lower()
    )
    [w for w in at.selectbox if w.key == "t2v_field_video_style"][0].set_value(
        "Japanese 2D Anime"
    ).run(timeout=15)
    [w for w in at.selectbox if w.key == "t2v_field_video_camera"][0].set_value(live_cam).run(
        timeout=15
    )
    v_fix_btns = [b for b in at.button if (b.key or "").startswith("t2v_fix_")]
    assert len(v_fix_btns) >= 2
    v_fix_btns[0].click().run(timeout=15)
    assert not at.exception
    assert not [b for b in at.button if (b.key or "").startswith("t2v_fix_")]
    assert at.session_state["t2v_field_video_camera"] is None


def test_t2i_full_body_conflicts_auto_fix_switches_pose_camera_priority_and_aspect(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_path = tmp_path / "full_body_fix.json"
    monkeypatch.setenv("STUDIO_SAVED_PROMPTS_PATH", str(saved_path))

    at = AppTest.from_file(APP_PATH)
    at.run(timeout=15)
    assert not at.exception

    table_pose = next(o for o in prompt_builder.FIELD_OPTIONS["pose"] if "cafe table" in o.lower())
    portrait_style = next(
        o for o in prompt_builder.FIELD_OPTIONS["style"] if "portrait photography" in o.lower()
    )
    [w for w in at.selectbox if w.key == "t2i_body_type"][0].set_value("full_body").run(timeout=15)
    [w for w in at.selectbox if w.key == "t2i_field_pose"][0].set_value(table_pose).run(timeout=15)
    [w for w in at.selectbox if w.key == "t2i_field_style"][0].set_value(portrait_style).run(timeout=15)
    [w for w in at.multiselect if w.key == "t2i_priority_fields"][0].select("face").run(timeout=15)

    fix_all = [b for b in at.button if b.key == "t2i_fix_all_conflicts"][0]
    fix_all.click().run(timeout=15)
    assert not at.exception
    assert not [b for b in at.button if (b.key or "").startswith("t2i_fix_")]
    assert "full-body" in (at.session_state["t2i_field_pose"] or "").lower()
    assert "28mm" in (at.session_state["t2i_field_style"] or "").lower()
    assert "face" not in (at.session_state["t2i_priority_fields"] or [])
    assert at.session_state["t2i_preset_z-image-turbo-4bit"] == "3:4 Portrait (768x1024)"
