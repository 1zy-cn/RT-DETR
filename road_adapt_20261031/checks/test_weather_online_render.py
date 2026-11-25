"""CPU contracts for scene-preserving RGB weather rendering.

The tests catch channel swaps, source mutation, worker-dependent randomness,
excessive low-light compression, missing rain streaks and invalid input acceptance.
"""
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def renderer():
    try:
        return importlib.import_module("weather_online_render")
    except ModuleNotFoundError as error:
        if error.name == "weather_online_render":
            pytest.fail("RGB weather renderer API has not been implemented")
        raise


def fixture_rgb():
    y, x = np.mgrid[:96, :128]
    return np.stack((30 + x, 25 + y, 60 + x // 2), axis=-1).astype(np.uint8)


@pytest.mark.parametrize("condition", ("fog", "rain", "lowlight"))
@pytest.mark.parametrize("severity", (1, 2, 3))
def test_shape_dtype_and_input_ownership_are_preserved(condition, severity):
    source = fixture_rgb()
    before = source.copy()
    source.setflags(write=False)
    output, params = renderer().render_weather(source, condition, severity, 123)
    assert output.shape == source.shape
    assert output.dtype == np.uint8
    assert output.flags.c_contiguous
    assert not np.shares_memory(source, output)
    np.testing.assert_array_equal(source, before)
    assert params["condition"] == condition
    assert params["severity"] == severity
    assert params["seed"] == 123
    assert params["input_color_order"] == "RGB"
    assert params["renderer_version"]
    json.dumps(params, allow_nan=False)


def test_clear_is_an_exact_independent_rgb_copy():
    image = fixture_rgb()[::2, ::2]
    output, params = renderer().render_weather(image, "clear", 0, 0)
    np.testing.assert_array_equal(output, image)
    assert not np.shares_memory(output, image)
    assert params["condition"] == "clear"


@pytest.mark.parametrize("condition", ("fog", "rain", "lowlight"))
def test_seed_is_order_independent_and_does_not_consume_global_rng(condition):
    module = renderer()
    image = fixture_rgb()
    np.random.seed(84)
    expected_next = np.random.random(5)
    np.random.seed(84)
    first, first_params = module.render_weather(image, condition, 2, 491)
    np.testing.assert_array_equal(np.random.random(5), expected_next)
    module.render_weather(image, condition, 3, 947)
    second, second_params = module.render_weather(image, condition, 2, 491)
    np.testing.assert_array_equal(first, second)
    assert first_params == second_params
    changed, _ = module.render_weather(image, condition, 2, 492)
    assert not np.array_equal(first, changed)


@pytest.mark.parametrize("condition", ("fog", "rain", "lowlight"))
def test_rgb_red_stays_red_without_implicit_bgr_swapping(condition):
    image = np.empty((128, 192, 3), np.uint8)
    image[:] = (220, 30, 15)
    output, _ = renderer().render_weather(image, condition, 2, 765)
    channel_means = output.mean(axis=(0, 1))
    assert channel_means[0] > channel_means[1] + 40
    assert channel_means[0] > channel_means[2] + 40


def test_fog_has_bounded_contrast_and_never_becomes_a_white_screen():
    image = np.full((64, 256, 3), 30, np.uint8)
    image[:, 128:] = 220
    module = renderer()
    for level in (1, 2, 3):
        output, params = module.render_weather(image, "fog", level, 9)
        contrast = float(output[:, 128:].mean() - output[:, :128].mean())
        assert contrast > 110
        assert 0.60 <= params["realized"]["transmittance_min"] <= 1
        assert params["realized"]["transmittance_max"] <= 1


def test_lowlight_is_conservative_monotonic_exposure_with_independent_rgb_noise():
    image = np.full((256, 256, 3), 128, np.uint8)
    means = []
    for severity, lower, upper in ((1, 95, 120), (2, 68, 100), (3, 45, 80)):
        output, params = renderer().render_weather(image, "lowlight", severity, 201)
        means.append(float(output.mean()))
        assert lower < output.mean() < upper
        assert 0 < output.std() < 8
        difference = output[..., 0].astype(float) - output[..., 1].astype(float)
        assert difference.std() > 0.15
        assert params["realized"]["encoding"] == "sRGB"
        assert params["realized"]["exposure_linear"] > 0
    assert means[0] > means[1] > means[2]


def test_rain_has_local_streaks_and_preserves_background():
    image = np.full((384, 512, 3), 96, np.uint8)
    output, params = renderer().render_weather(image, "rain", 2, 109)
    median = float(np.median(output))
    assert 84 < median < 96
    assert output.max() > median + 3
    assert params["realized"]["streak_count"] > 20
    assert len(params["realized"]["scale_counts"]) == 3


@pytest.mark.parametrize("bad", (
    np.zeros((3, 3), np.uint8),
    np.zeros((3, 3, 4), np.uint8),
    np.zeros((0, 3, 3), np.uint8),
    np.zeros((3, 3, 3), np.float32),
))
def test_invalid_image_contract_is_rejected(bad):
    with pytest.raises(ValueError):
        renderer().render_weather(bad, "fog", 1, 0)


@pytest.mark.parametrize("condition,severity,seed", (
    ("rainy", 1, 0), ("fog", 0, 0), ("clear", 1, 0),
    ("fog", 1, -1), ("fog", 1, 1.2), ("fog", True, 0),
    ("fog", 1, True), ("lowlight", 4, 0),
))
def test_invalid_condition_severity_or_seed_is_rejected(condition, severity, seed):
    with pytest.raises(ValueError):
        renderer().render_weather(fixture_rgb(), condition, severity, seed)


def test_pilot_is_source_grouped_reproducible_and_keeps_gt_untouched(tmp_path):
    import hashlib
    import cv2
    try:
        pilot = importlib.import_module("scripts.prepare_weather_online_pilot")
    except ModuleNotFoundError as error:
        if "prepare_weather_online_pilot" in error.name:
            pytest.fail("train-source pilot preparation has not been implemented")
        raise
    source = tmp_path / "train"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    hashes_before = {}
    for index, class_id in enumerate((0, 1, 6)):
        image = fixture_rgb()
        path = source / "images" / f"source{index}.png"
        assert cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        label = source / "labels" / f"source{index}.txt"
        label.write_text(f"{class_id} 0.5 0.5 0.04 0.5\n", encoding="utf8")
        for item in (path, label):
            hashes_before[item] = hashlib.sha256(item.read_bytes()).hexdigest()
    first_dir, second_dir = tmp_path / "first", tmp_path / "second"
    summary = pilot.prepare_pilot(source, first_dir, source_count=3, base_seed=23)
    repeated = pilot.prepare_pilot(source, second_dir, source_count=3, base_seed=23)
    assert summary["source_count"] == 3
    assert summary["views"] == 30
    assert summary["test_pixels_read"] is False
    assert summary["human_review"]["completed"] is False
    assert summary["manifest_sha256"] == repeated["manifest_sha256"]
    records = [json.loads(line) for line in (first_dir / "pilot_manifest.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(records) == 30
    assert {row["source_split"] for row in records} == {"train"}
    assert len(list((first_dir / "contact_sheets").glob("*.png"))) > 0
    assert len(list((first_dir / "roi_sheets").glob("*.png"))) > 0
    for source_id in ("source0", "source1", "source2"):
        group = [row for row in records if row["source_id"] == source_id]
        assert len(group) == 10
        assert {(row["condition"], row["severity"]) for row in group} == {
            ("clear", 0), ("fog", 1), ("fog", 2), ("fog", 3),
            ("rain", 1), ("rain", 2), ("rain", 3),
            ("lowlight", 1), ("lowlight", 2), ("lowlight", 3)}
        original_label = (source / "labels" / f"{source_id}.txt").read_bytes()
        for row in group:
            assert (first_dir / row["output_label"]).read_bytes() == original_label
            rendered = cv2.imread(str(first_dir / row["output_image"]))
            assert rendered.shape == fixture_rgb().shape
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in hashes_before.items())
    with pytest.raises(ValueError, match="train"):
        pilot.prepare_pilot(tmp_path / "valid", tmp_path / "forbidden", source_count=3)


def test_contextual_roi_expands_thin_box_without_rewriting_rendered_views(tmp_path):
    import cv2
    import hashlib
    pilot = importlib.import_module("scripts.prepare_weather_online_pilot")
    source = tmp_path / "train"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    assert cv2.imwrite(str(source / "images" / "thin.png"), cv2.cvtColor(fixture_rgb(), cv2.COLOR_RGB2BGR))
    (source / "labels" / "thin.txt").write_text("0 0.5 0.5 0.04 0.5\n", encoding="utf8")
    destination = tmp_path / "pilot"
    pilot.prepare_pilot(source, destination, source_count=1, base_seed=9)
    before = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (destination / "images").glob("*.png")}
    prepare = getattr(pilot, "prepare_context_roi_sheets", None)
    assert callable(prepare), "contextual ROI review has not been implemented"
    report = prepare(destination, padding=16, min_size=64)
    assert report["sources"] == 1
    assert report["views"] == 10
    rows = json.loads((destination / "context_roi_manifest.json").read_text(encoding="utf8"))
    assert rows[0]["crop_xyxy"] == [32, 8, 96, 88]
    assert rows[0]["target_box_xyxy"] == [61, 24, 67, 72]
    assert len(list((destination / "context_roi_sheets").glob("*.png"))) == 1
    after = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in (destination / "images").glob("*.png")}
    assert before == after



