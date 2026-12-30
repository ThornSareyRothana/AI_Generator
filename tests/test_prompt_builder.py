"""Unit tests for prompt_builder.py."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import prompt_builder


def test_build_combined_prompt_combines_fields_and_extra() -> None:
    prompt = prompt_builder.build_combined_prompt(
        {
            "nation": "Korean",
            "subject": "young woman",
            "appearance": "short dark hair",
            "clothes": "white linen dress",
            "pose": "full-body walking candidly",
            "background": "sunlit Seoul street",
            "lighting": "golden hour sunlight",
            "style": "35mm film photography",
        },
        extra_prompt="shallow depth of field",
    )
    assert prompt == (
        "Korean young woman, short dark hair, wearing white linen dress, "
        "full-body walking candidly, in sunlit Seoul street, golden hour sunlight, "
        "35mm film photography, shallow depth of field"
    )


def test_build_combined_prompt_handles_partial_and_empty() -> None:
    assert prompt_builder.build_combined_prompt({}, "") == ""
    assert prompt_builder.build_combined_prompt({"nation": "Japanese"}, "sunset") == "Japanese, sunset"


def test_pick_random_preset_avoids_repeat() -> None:
    first = prompt_builder.pick_random_preset()
    assert "name" in first
    for key, _title, _ph in prompt_builder.BUILDER_FIELDS:
        assert first.get(key)

    for _ in range(10):
        nxt = prompt_builder.pick_random_preset(exclude_name=first["name"])
        assert nxt["name"] != first["name"]


def test_save_and_load_saved_prompts_roundtrip_and_partial_updates(
    tmp_path: Path,
) -> None:
    target = tmp_path / "saved_prompts.json"

    empty = prompt_builder.load_saved_prompts(path=target)
    assert empty["t2i_prompt"] == ""
    assert empty["i2i_prompt"] == ""
    assert all(empty["t2i_fields"][k] == "" for k, _t, _p in prompt_builder.BUILDER_FIELDS)

    prompt_builder.save_saved_prompts(
        t2i_fields={
            "nation": "Japanese",
            "subject": "traveler",
            "background": "Kyoto garden",
        },
        t2i_prompt="35mm film grain",
        path=target,
    )
    loaded = prompt_builder.load_saved_prompts(path=target)
    assert loaded["t2i_fields"]["nation"] == "Japanese"
    assert loaded["t2i_fields"]["subject"] == "traveler"
    assert loaded["t2i_fields"]["background"] == "Kyoto garden"
    assert loaded["t2i_fields"]["clothes"] == ""
    assert loaded["t2i_prompt"] == "35mm film grain"
    assert loaded["i2i_prompt"] == ""

    prompt_builder.save_saved_prompts(
        i2i_prompt="watercolor oil painting remix",
        path=target,
    )
    prompt_builder.save_saved_prompts(
        t2v_prompt="slow cinematic camera pan over sunset beach",
        path=target,
    )
    merged = prompt_builder.load_saved_prompts(path=target)
    assert merged["t2i_fields"]["nation"] == "Japanese"
    assert merged["t2i_prompt"] == "35mm film grain"
    assert merged["i2i_prompt"] == "watercolor oil painting remix"
    assert merged["t2v_prompt"] == "slow cinematic camera pan over sunset beach"

    target.write_text("{corrupt json", encoding="utf-8")
    fallback = prompt_builder.load_saved_prompts(path=target)
    assert fallback["t2i_prompt"] == ""
    assert fallback["i2i_prompt"] == ""


def test_art_style_expansion_and_field_options() -> None:
    for key, _title, _ph in prompt_builder.BUILDER_FIELDS:
        options = prompt_builder.FIELD_OPTIONS.get(key)
        assert options and len(options) >= 15, f"{key} should have >= 15 options"

    for required_style in (
        "Realistic (Photorealistic)",
        "Donghua (3D Chinese Animation)",
        "Anime (Japanese 2D)",
        "Cartoon (Western 2D)",
    ):
        assert required_style in prompt_builder.ART_STYLE_OPTIONS

    donghua_prompt = prompt_builder.build_combined_prompt(
        {
            "art_style": "Donghua (3D Chinese Animation)",
            "nation": "Chinese",
            "subject": "martial arts heroine",
            "face": "cute doll-like face with bright doe eyes",
            "appearance": "long silver-white hair",
            "action": "holding a coffee cup",
        }
    )
    assert donghua_prompt.startswith("Chinese 3D donghua CG animation style")
    assert (
        "Chinese martial arts heroine, cute doll-like face with bright doe eyes, long silver-white hair"
        in donghua_prompt
    )
    assert "holding a coffee cup" in donghua_prompt

    custom_prompt = prompt_builder.build_combined_prompt(
        {
            "art_style": "Retro 1990s Cel Anime",
            "nation": "Japanese",
        }
    )
    assert custom_prompt == "Retro 1990s Cel Anime, Japanese"


def test_video_prompt_builder_options_presets_and_persistence(tmp_path: Path) -> None:
    for key, _title, _ph in prompt_builder.VIDEO_BUILDER_FIELDS:
        options = prompt_builder.VIDEO_FIELD_OPTIONS.get(key)
        assert options and len(options) >= 12, f"{key} should have >= 12 options"

    p1 = prompt_builder.pick_random_video_preset()
    for key, _title, _ph in prompt_builder.VIDEO_BUILDER_FIELDS:
        assert p1.get(key)
    for _ in range(5):
        p2 = prompt_builder.pick_random_video_preset(exclude_name=p1["name"])
        assert p2["name"] != p1["name"]

    combined = prompt_builder.build_combined_video_prompt(
        {
            "video_style": "Donghua (3D Chinese Animation)",
            "camera_movement": "slow graceful orbit arc around subject",
            "subject_motion": "twirling gently so silk dress and hair flow through the air",
        },
        extra_prompt="golden hour mist",
    )
    assert combined.startswith("Chinese 3D donghua CG animation video")
    assert "slow graceful orbit arc around subject" in combined
    assert combined.endswith("golden hour mist")

    target = tmp_path / "video_fields.json"
    prompt_builder.save_saved_prompts(
        t2v_fields={
            "video_style": "Cinematic Realistic Film",
            "camera_movement": "smooth slow dolly-in toward subject",
        },
        t2v_prompt="warm sunset rays",
        path=target,
    )
    loaded = prompt_builder.load_saved_prompts(path=target)
    assert loaded["t2v_fields"]["video_style"] == "Cinematic Realistic Film"
    assert loaded["t2v_fields"]["camera_movement"] == "smooth slow dolly-in toward subject"
    assert loaded["t2v_prompt"] == "warm sunset rays"


def test_build_accurate_prompt_natural_and_clip_modes() -> None:
    fields = {
        "art_style": "Realistic (Photorealistic)",
        "nation": "Japanese",
        "subject": "young woman",
        "face": "cute gentle face with bright expressive eyes",
        "appearance": "long wavy dark hair",
        "clothes": "wearing a cream knitted sweater",
        "pose": "full-body candid walking shot",
        "action": "sitting at a wooden cafe table holding a ceramic latte cup",
        "background": "on a sunlit Tokyo terrace",
        "lighting": "warm golden hour sunlight",
        "style": "35mm film photography, warm golden hour sunlight",
    }
    nat = prompt_builder.build_accurate_prompt(
        fields,
        extra_prompt="wearing vintage round glasses, subtle smile",
        model_key="z-image-turbo-4bit",
    )
    assert nat.startswith("Photorealistic photograph of a Japanese young woman")
    assert "sitting at a wooden cafe table holding a ceramic latte cup" in nat
    # Conflicting walking pose dropped automatically in favor of sitting action
    assert "walking shot" not in nat
    # Custom extra details front-loaded before lighting/camera
    assert nat.index("vintage round glasses") < nat.index("warm golden hour sunlight")
    # Smart prepositions prevent double "wearing wearing" and "in on"
    assert "wearing wearing" not in nat.lower()
    assert "in on a sunlit" not in nat.lower()
    # Deduplicated lighting clause appears only once
    assert nat.lower().count("warm golden hour sunlight") == 1

    clip = prompt_builder.build_accurate_prompt(
        fields,
        extra_prompt="wearing vintage round glasses",
        model_key="dreamshaper-8",
    )
    assert clip.startswith("Japanese young woman, sitting at a wooden cafe table")
    assert clip.index("vintage round glasses") < clip.index("35mm film photography")
    assert "walking shot" not in clip


def test_detect_prompt_conflicts_and_token_estimate() -> None:
    conflicts = prompt_builder.detect_prompt_conflicts(
        {
            "art_style": "Realistic (Photorealistic)",
            "pose": "full-body candid walking shot",
            "action": "sitting cross-legged on a sofa",
            "style": "Unreal Engine 5 8K cinematic render",
        }
    )
    assert any("Pose (walking) conflicts with Action (sitting)" in w for w in conflicts)
    assert any("photorealistic" in w.lower() for w in conflicts)

    anime_conflicts = prompt_builder.detect_prompt_conflicts(
        {
            "art_style": "Anime (Japanese 2D)",
            "style": "candid 35mm film photography, Leica M6",
        }
    )
    assert len(anime_conflicts) == 1

    clean_conflicts = prompt_builder.detect_prompt_conflicts(
        {
            "art_style": "Realistic (Photorealistic)",
            "pose": "sitting gracefully on wooden steps",
            "action": "reading an open hardcover book",
            "style": "candid 35mm film photography, Leica M6",
        }
    )
    assert clean_conflicts == []
    assert prompt_builder.estimate_prompt_tokens("") == 0
    assert prompt_builder.estimate_prompt_tokens("one two three four five") >= 6


def test_face_diversity_engine_varies_faces_and_skips_non_humans() -> None:
    # Non-human scenes must never get human faces injected
    for non_human in (
        "A tabby cat sleeping on a sunlit windowsill",
        "Ocean waves crashing onto golden sand at sunset",
        "Minimalist futuristic Tokyo skyline at dusk",
        "Simple candle flame glowing in the dark",
    ):
        assert prompt_builder.detect_human_subject_gender(non_human) is None
        assert (
            prompt_builder.apply_face_diversity_to_prompt(
                non_human, face_seed=12345, mode="auto"
            )
            == non_human
        )

    assert prompt_builder.detect_human_subject_gender("Korean young woman in Seoul") == "female"
    assert prompt_builder.detect_human_subject_gender("A rugged Scottish fisherman") == "male"
    assert prompt_builder.detect_human_subject_gender("A barista pouring latte art") == "neutral"
    assert prompt_builder.detect_human_subject_gender("A man and a woman smiling") == "neutral"

    base = "Photorealistic photograph of a Korean young woman walking in Seoul. Warm golden hour sunlight."
    s0 = prompt_builder.derive_face_seed(42, 0)
    s1 = prompt_builder.derive_face_seed(42, 1)
    s2 = prompt_builder.derive_face_seed(42, 2)
    assert len({s0, s1, s2}) == 3

    out0 = prompt_builder.apply_face_diversity_to_prompt(base, face_seed=s0, mode="auto")
    out1 = prompt_builder.apply_face_diversity_to_prompt(base, face_seed=s1, mode="auto")
    out2 = prompt_builder.apply_face_diversity_to_prompt(base, face_seed=s2, mode="auto")
    assert len({out0, out1, out2}) == 3
    # Deterministic lock for same seed
    assert out0 == prompt_builder.apply_face_diversity_to_prompt(base, face_seed=s0, mode="locked")
    # Off mode leaves prompt unchanged
    assert prompt_builder.apply_face_diversity_to_prompt(base, face_seed=s0, mode="off") == base
    # Injected right after Sentence 1 so subject stays front-loaded
    assert out0.startswith("Photorealistic photograph of a Korean young woman walking in Seoul. Distinct individual facial features:")

    # Conflict-aware: respects user's explicit nose and eye geometry
    explicit = "A Japanese woman with monolid eyes and a petite button nose"
    desc = prompt_builder.build_unique_face_descriptor(
        s0, gender="female", existing_prompt=explicit, stylized=False
    )
    assert "nose" not in desc.lower()
    assert "eyes" not in desc.lower()

    # Stylized prompts skip photoreal skin-pore jargon
    anime_desc = prompt_builder.build_unique_face_descriptor(
        s0, gender="female", existing_prompt="Anime illustration of a Japanese girl", stylized=True
    )
    assert "pores" not in anime_desc.lower()
    assert "unretouched" not in anime_desc.lower()

    # CLIP compact mode injects concise clauses without LLM sentence wrapper
    clip_out = prompt_builder.apply_face_diversity_to_prompt(
        "Korean young woman, walking in Seoul, golden hour, 35mm film",
        face_seed=s0,
        mode="auto",
        model_key="dreamshaper-8",
    )
    assert "Distinct individual facial features:" not in clip_out
    assert clip_out.startswith("Korean young woman, walking in Seoul, ")


def test_accurate_video_prompt_conflicts_and_keyframe_strip() -> None:
    fields = {
        "video_style": "Cinematic Realistic Film",
        "video_subject": "cute young Korean woman in a cream linen blazer",
        "subject_motion": "walking forward slowly and turning head toward camera",
        "facial_expression": "warm gentle smile brightening into soft eye contact",
        "camera_movement": "smooth slow dolly-in toward subject",
        "motion_pace": "smooth natural 24fps lifelike pacing",
        "environment_motion": "delicate pink cherry blossom petals drifting slowly through air",
        "video_lighting": "warm golden hour sunlight casting soft halo rim glow",
        "video_camera": "85mm f/1.4 cinema prime lens, shallow creamy bokeh",
    }

    t2v = prompt_builder.build_accurate_video_prompt(
        fields,
        extra_prompt="carrying a vintage canvas tote bag",
        is_i2v=False,
    )
    assert t2v.startswith("A cute young Korean woman in a cream linen blazer")
    assert t2v.lower().index("vintage canvas tote bag") < t2v.lower().index("warm golden hour sunlight")

    # I2V mode drops stale video_subject so reference face/clothes aren't overwritten
    i2v = prompt_builder.build_accurate_video_prompt(
        fields,
        extra_prompt="gentle breeze moving hair",
        is_i2v=True,
    )
    assert "cream linen blazer" not in i2v
    assert i2v.startswith("Gentle breeze moving hair.")

    v_conflicts = prompt_builder.detect_video_prompt_conflicts(
        {
            "video_style": "Japanese 2D Anime",
            "video_subject": "cute young Korean woman",
            "camera_movement": "locked-off tripod shot keeping composition steady",
            "video_camera": "Kodak Vision3 500T 35mm motion picture film look",
        },
        extra_prompt="sweeping drone pan across the valley",
        is_i2v=True,
    )
    assert len(v_conflicts) == 3

    stripped = prompt_builder.strip_video_motion_for_keyframe(t2v)
    assert "dolly-in" not in stripped.lower()
    assert "24fps" not in stripped.lower()
    assert "cream linen blazer" in stripped
    assert "vintage canvas tote bag" in stripped

    cont = prompt_builder.build_video_continuation_prompt(t2v, is_stylized=False)
    assert "exact same person" in cont.lower()
    cont_anime = prompt_builder.build_video_continuation_prompt(t2v, is_stylized=True)
    assert "exact same character design" in cont_anime.lower()


def test_apply_body_type_to_prompt_full_half_and_conflict_stripping() -> None:
    base = "Photorealistic photograph of a Korean woman, relaxed half-body portrait looking at lens."
    assert prompt_builder.apply_body_type_to_prompt(base, "auto") == base

    full = prompt_builder.apply_body_type_to_prompt(base, "full_body", model_key="z-image-turbo-4bit")
    assert full.startswith("Full-body wide shot from head to toe")
    assert "half-body" not in full.lower()

    base_full = "Photorealistic photograph of a Japanese woman, full-body candid walking shot."
    half = prompt_builder.apply_body_type_to_prompt(base_full, "half_body", model_key="z-image-turbo-4bit")
    assert half.startswith("Half-body medium portrait shot framed from the waist up")
    assert "full-body" not in half.lower()

    clip_full = prompt_builder.apply_body_type_to_prompt(base, "full_body", model_key="dreamshaper-8")
    assert clip_full.startswith("full body wide shot, head to toe")
    clip_half = prompt_builder.apply_body_type_to_prompt(base_full, "half_body", model_key="dreamshaper-8")
    assert clip_half.startswith("half body portrait, waist up medium shot")


def test_every_image_and_video_builder_section_has_at_least_100_unique_options() -> None:
    for key, _title, _ph in prompt_builder.BUILDER_FIELDS:
        opts = prompt_builder.FIELD_OPTIONS.get(key) or []
        norm = [o.strip().lower() for o in opts if o.strip()]
        assert len(opts) >= 100, f"Image section {key!r} has only {len(opts)} options (<100)"
        assert len(set(norm)) == len(opts), f"Image section {key!r} contains duplicate options"

    for style_name in prompt_builder.FIELD_OPTIONS["art_style"]:
        assert prompt_builder.ART_STYLE_OPTIONS.get(style_name)

    for key, _title, _ph in prompt_builder.VIDEO_BUILDER_FIELDS:
        opts = prompt_builder.VIDEO_FIELD_OPTIONS.get(key) or []
        norm = [o.strip().lower() for o in opts if o.strip()]
        assert len(opts) >= 100, f"Video section {key!r} has only {len(opts)} options (<100)"
        assert len(set(norm)) == len(opts), f"Video section {key!r} contains duplicate options"

    for v_style_name in prompt_builder.VIDEO_FIELD_OPTIONS["video_style"]:
        assert prompt_builder.VIDEO_STYLE_OPTIONS.get(v_style_name)


def test_prompt_weight_parsing_and_stripping() -> None:
    assert not prompt_builder.has_prompt_weights("plain prompt (35mm film)")
    assert prompt_builder.has_prompt_weights("a (red silk dress:1.3) in rain")

    parsed = prompt_builder.parse_prompt_weights(
        "a (cat:1.3), [dog], ((bird)), \\(literal\\), Camera: 35mm"
    )
    assert parsed == [
        ("a ", 1.0),
        ("cat", 1.3),
        (", ", 1.0),
        ("dog", 0.9091),
        (", ", 1.0),
        ("bird", 1.21),
        (", (literal), Camera: 35mm", 1.0),
    ]
    assert (
        prompt_builder.strip_prompt_weights("portrait, (wearing red hanfu:1.3), \\(35mm\\)")
        == "portrait, wearing red hanfu, (35mm)"
    )


def test_high_priority_image_prompt_dreamshaper_llm_and_edge_cases() -> None:
    fields = {
        "art_style": "Realistic (Photorealistic)",
        "nation": "Korean",
        "subject": "young woman",
        "face": "cute gentle face",
        "appearance": "long wavy black hair",
        "clothes": "red silk hanfu, gold embroidery",
        "pose": "sitting gracefully on wooden steps",
        "action": "walking briskly across a bridge",
        "background": "bamboo forest at night",
        "lighting": "soft moonlight",
        "style": "35mm film (Kodak Portra)",
    }

    # DreamShaper 8: weighted & front-loaded right after subject, preserving user weights
    ds = prompt_builder.build_accurate_prompt(
        fields,
        extra_prompt="gold (hairpin:1.5)",
        model_key="dreamshaper-8",
        priority_fields=["clothes", "background", "extra"],
        priority_level="strong",
    )
    assert ds.startswith(
        "Korean young woman, (wearing red silk hanfu, gold embroidery:1.3), "
        "(in bamboo forest at night:1.3), (gold (hairpin:1.5):1.3)"
    )
    assert "35mm film \\(Kodak Portra\\)" in ds

    # Face diversity on DreamShaper 8 must NOT split inside a weighted group containing a comma
    ds_faced = prompt_builder.apply_face_diversity_to_prompt(
        ds, face_seed=104729, mode="auto", model_key="dreamshaper-8"
    )
    assert "(wearing red silk hanfu, gold embroidery:1.3)" in ds_faced

    # Body type stripping must keep weighted parentheses syntactically valid
    ds_body = prompt_builder.apply_body_type_to_prompt(
        "Korean woman, (close-up portrait, red hanfu:1.3), (close-up:1.3), golden hour",
        body_type="full_body",
        model_key="dreamshaper-8",
    )
    assert "(:1.3)" not in ds_body
    assert "(, " not in ds_body
    assert "(red hanfu:1.3)" in ds_body
    assert "cropped feet" in prompt_builder.build_body_type_negative_prompt("full_body")
    assert "feet visible" in prompt_builder.build_body_type_negative_prompt("half_body")

    # Z-Image / FLUX: natural emphasis + reinforcement + repeated must-haves on max
    llm_max = prompt_builder.build_accurate_prompt(
        fields,
        extra_prompt="holding a paper lantern",
        model_key="z-image-turbo-4bit",
        priority_fields=["clothes", "background"],
        priority_level="max",
    )
    assert "Most importantly: wearing red silk hanfu, gold embroidery, set in bamboo forest at night." in llm_max
    assert "Accurately render the exact specified outfit and background setting." in llm_max
    assert "Must clearly show: wearing red silk hanfu, gold embroidery; set in bamboo forest at night." in llm_max

    # Pose vs Action conflict honors Pose when Pose is explicitly marked High Priority
    pose_prio = prompt_builder.build_accurate_prompt(
        fields,
        model_key="z-image-turbo-4bit",
        priority_fields=["pose"],
        priority_level="normal",
    )
    assert "sitting gracefully on wooden steps" in pose_prio
    assert "walking briskly" not in pose_prio
    pose_warnings = prompt_builder.detect_prompt_conflicts(
        fields, priority_fields=["pose"]
    )
    assert any("prioritizes Pose (High Priority)" in w for w in pose_warnings)


def test_high_priority_video_prompt_and_keyframe_strip() -> None:
    v_fields = {
        "video_style": "Cinematic Realistic Film",
        "video_subject": "young woman in a red silk dress",
        "subject_motion": "turns head slowly and smiles",
        "facial_expression": "warm gentle smile",
        "camera_movement": "smooth slow dolly-in toward subject",
        "motion_pace": "gentle slow motion",
        "environment_motion": "cherry blossom petals drifting in the breeze",
        "video_lighting": "warm golden hour sunlight",
        "video_camera": "85mm f/1.4 cinema prime lens",
    }

    t2v_prio = prompt_builder.build_accurate_video_prompt(
        v_fields,
        extra_prompt="holding a silk fan",
        is_i2v=False,
        priority_fields=["video_lighting", "camera_movement"],
        priority_level="max",
    )
    # Prioritized lighting & camera move ahead of non-prioritized extra details & expression
    assert t2v_prio.index("Lighting: warm golden hour sunlight") < t2v_prio.index("Holding a silk fan")
    assert t2v_prio.index("Camera: smooth slow dolly-in toward subject") < t2v_prio.index("Holding a silk fan")
    assert "Accurately render the exact specified lighting mood and camera movement." in t2v_prio
    assert "Must clearly show: warm golden hour sunlight; smooth slow dolly-in toward subject." in t2v_prio

    # Keyframe stripping drops temporal motion priorities while keeping visual still-frame priorities
    kf = prompt_builder.strip_video_motion_for_keyframe(t2v_prio)
    assert "dolly-in" not in kf.lower()
    assert "camera movement" not in kf.lower()
    assert "lighting mood" in kf.lower()
    assert "warm golden hour sunlight" in kf.lower()

    # I2V ignores video_subject even if selected in priority_fields
    i2v_prio = prompt_builder.build_accurate_video_prompt(
        v_fields,
        extra_prompt="soft wind through hair",
        is_i2v=True,
        priority_fields=["video_subject", "video_lighting"],
        priority_level="strong",
    )
    assert "red silk dress" not in i2v_prio
    assert "Lighting: warm golden hour sunlight" in i2v_prio


def test_priority_negatives_i2i_priority_and_persistence(tmp_path: Path) -> None:
    img_neg = prompt_builder.build_priority_negative_prompt(
        {
            "art_style": "Realistic (Photorealistic)",
            "clothes": "red silk hanfu",
            "background": "bamboo forest at night",
            "lighting": "soft moonlight",
        },
        ["art_style", "clothes", "background", "lighting"],
    )
    assert "wrong outfit" in img_neg
    assert "wrong location" in img_neg
    assert "cartoon, anime" in img_neg
    assert "daylight, bright midday sun" in img_neg

    anime_neg = prompt_builder.build_priority_negative_prompt(
        {"art_style": "Anime (Japanese 2D)"}, ["art_style"]
    )
    assert "photorealistic" in anime_neg

    vid_neg = prompt_builder.build_priority_negative_prompt(
        {
            "video_style": "Cinematic Realistic Film",
            "camera_movement": "locked-off tripod shot",
            "motion_pace": "gentle slow motion",
            "video_subject": "woman in red dress",
        },
        ["video_style", "camera_movement", "motion_pace", "video_subject"],
        mode="video",
        is_i2v=True,
    )
    assert "camera shake" in vid_neg
    assert "fast motion" in vid_neg
    assert "identity change" not in vid_neg  # video_subject skipped in I2V

    # Image-to-Image High Priority Focus
    i2i_ds = prompt_builder.apply_i2i_priority_to_prompt(
        "watercolor painting, warm sunset",
        ["preserve_face", "strong_remix"],
        priority_level="strong",
        model_key="dreamshaper-8",
    )
    assert "(watercolor painting, warm sunset:1.3)" in i2i_ds
    assert "(preserve the exact same face, facial structure, and identity:1.3)" in i2i_ds

    i2i_llm = prompt_builder.apply_i2i_priority_to_prompt(
        "watercolor painting, warm sunset",
        ["preserve_face", "preserve_clothes"],
        priority_level="max",
        model_key="z-image-turbo-4bit",
    )
    assert "Strictly preserve the exact same face" in i2i_llm
    assert "Must strictly honor:" in i2i_llm
    assert "changed identity" in prompt_builder.build_i2i_priority_negative_prompt(["preserve_face"])

    # Persistence round-trip for priority fields & levels
    target = tmp_path / "prio_saved.json"
    prompt_builder.save_saved_prompts(
        t2i_priority_fields=["clothes", "background", "invalid_key"],
        t2i_priority_level="max",
        t2v_priority_fields=["camera_movement", "video_lighting"],
        t2v_priority_level="normal",
        path=target,
    )
    loaded = prompt_builder.load_saved_prompts(path=target)
    assert loaded["t2i_priority_fields"] == ["clothes", "background"]
    assert loaded["t2i_priority_level"] == "max"
    assert loaded["t2v_priority_fields"] == ["camera_movement", "video_lighting"]
    assert loaded["t2v_priority_level"] == "normal"


def test_detailed_prompt_conflict_resolvers_image_and_video() -> None:
    fields = {
        "art_style": "Realistic (Photorealistic)",
        "pose": "full-body candid walking shot",
        "action": "sitting cross-legged on a sofa",
        "background": "bamboo forest at midnight",
        "lighting": "bright noon direct sunlight",
        "style": "Unreal Engine 5 8K cinematic render",
    }
    conflicts = prompt_builder.detect_prompt_conflicts_detailed(fields, "3d render, red lantern")
    assert len(conflicts) == 3

    # Applying the primary recommended fix for every conflict eliminates all 3 conflicts
    cur_fields = dict(fields)
    cur_extra = "3d render, red lantern"
    for c in conflicts:
        cur_fields, cur_extra = prompt_builder.apply_conflict_fix_to_values(
            cur_fields, cur_extra, c["fixes"][0]
        )
    assert prompt_builder.detect_prompt_conflicts_detailed(cur_fields, cur_extra) == []
    assert cur_fields["pose"] == ""
    assert "3d render" not in cur_extra.lower()
    assert "red lantern" in cur_extra.lower()
    assert cur_fields["lighting"] in prompt_builder.FIELD_OPTIONS["lighting"]
    assert cur_fields["style"] in prompt_builder.FIELD_OPTIONS["style"]

    # Video conflicts resolve cleanly too
    v_fields = {
        "video_style": "Japanese 2D Anime",
        "video_subject": "cute young Korean woman",
        "camera_movement": "locked-off tripod shot keeping composition steady",
        "video_camera": "Kodak Vision3 500T 35mm motion picture film look",
    }
    v_extra = "sweeping drone pan across the valley, golden leaves"
    v_conflicts = prompt_builder.detect_video_prompt_conflicts_detailed(
        v_fields, v_extra, is_i2v=True
    )
    assert len(v_conflicts) == 3
    cur_v = dict(v_fields)
    cur_v_extra = v_extra
    for c in v_conflicts:
        cur_v, cur_v_extra = prompt_builder.apply_conflict_fix_to_values(
            cur_v, cur_v_extra, c["fixes"][0]
        )
    assert (
        prompt_builder.detect_video_prompt_conflicts_detailed(cur_v, cur_v_extra, is_i2v=True)
        == []
    )
    assert cur_v["video_subject"] == ""
    assert cur_v["video_camera"] == ""
    assert cur_v["camera_movement"] in prompt_builder.VIDEO_FIELD_OPTIONS["camera_movement"]


def test_full_body_framing_accuracy_rewrites_portraits_and_detects_conflicts() -> None:
    raw = (
        "Photorealistic photograph of a Japanese university student, resting chin lightly in one hand at a cafe table. "
        "Japanese magazine Vivi/Non-no soft airy pastel portrait photography, 85mm f/1.4."
    )
    full = prompt_builder.apply_body_type_to_prompt(
        raw, body_type="full_body", model_key="z-image-turbo-4bit"
    )
    assert full.startswith("Full-body wide shot from head to toe")
    assert "28mm lens" in full
    assert "shoes resting on the ground" in full
    assert "footwear completely visible" in full
    assert "portrait photography" not in full.lower()
    assert "85mm" not in full.lower()

    # Face diversity MUST inject AFTER the subject sentence, NOT between framing lead and subject
    faced = prompt_builder.apply_face_diversity_to_prompt(
        full, face_seed=104729, mode="auto", model_key="z-image-turbo-4bit"
    )
    assert faced.index("Japanese university student") < faced.index("Distinct individual facial features:")

    # DreamShaper 8 Full Body uses weighted wide-angle head-to-toe clause
    ds_full = prompt_builder.apply_body_type_to_prompt(
        raw, body_type="full_body", model_key="dreamshaper-8"
    )
    assert ds_full.startswith("full body wide shot, head to toe")
    assert ":1.35)" in ds_full

    # Detects all 4 Full Body conflicts (table pose, portrait camera, face priority, square canvas)
    fb_conflicts = prompt_builder.detect_prompt_conflicts_detailed(
        {
            "art_style": "Realistic (Photorealistic)",
            "pose": "resting chin lightly in one hand at a cafe table",
            "style": "Japanese magazine Vivi/Non-no soft airy pastel portrait photography",
        },
        priority_fields=["face"],
        body_type="full_body",
        width=1024,
        height=1024,
    )
    conflict_ids = {c["id"] for c in fb_conflicts}
    assert {
        "full_body_vs_closeup_pose",
        "full_body_vs_portrait_camera",
        "full_body_vs_face_priority",
        "full_body_vs_aspect_ratio",
    }.issubset(conflict_ids)
