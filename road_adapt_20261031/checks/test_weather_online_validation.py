"""Source-first fixed validation construction, CPU only."""
import importlib
from pathlib import Path
import sys
from collections import Counter

import cv2
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))


def subject():
    return importlib.import_module("prepare_weather_online_validation")


def test_severity_table_is_balanced_local_rng_and_condition_specific():
    module = subject()
    rows = [{"original_id": f"valid_{i:04d}"} for i in range(1000)]
    np.random.seed(21)
    before = np.random.get_state()
    fog = module.severity_table(rows, "fog", 20261126)
    rain = module.severity_table(rows, "rain", 20261126)
    after = np.random.get_state()
    assert Counter(fog.values()) == {1: 500, 2: 500}
    assert fog == module.severity_table(list(reversed(rows)), "fog", 20261126)
    assert fog != rain
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]


def test_duplicate_identity_is_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        subject().severity_table([{"original_id": "a"}, {"original_id": "a"}], "fog", 1)


def test_source_first_builder_preserves_inputs_and_uses_no_test(tmp_path, monkeypatch):
    module = subject()
    original = tmp_path / "original"
    expected = {}
    for split in ("train", "valid"):
        for index in range(2):
            stem = f"{split}_{index}"
            image = original / split / "images" / f"{stem}.png"
            label = original / split / "labels" / f"{stem}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            intensity = 50 + index * 30 + (100 if split == "valid" else 0)
            cv2.imwrite(str(image), np.full((16, 16, 3), intensity, dtype=np.uint8))
            label.write_text("0 .5 .5 .2 .2\n" if index == 0 else "", encoding="utf-8")
            expected[image] = image.read_bytes()
            expected[label] = label.read_bytes()
    # A corrupt test image must never be decoded by development preparation.
    (original / "test/images").mkdir(parents=True)
    (original / "test/images/do_not_open.jpg").write_bytes(b"not an image")
    monkeypatch.setattr(module, "render_candidate", lambda image, condition, severity, seed:
                        (np.clip(image.astype(np.int16) + severity, 0, 255).astype(np.uint8), {"level": severity}))
    monkeypatch.setattr(module, "renderer_version", lambda: "fixture-renderer")
    out = tmp_path / "development"
    result = module.prepare(original, out, expected_counts={"train": 2, "valid": 2}, seed=3)
    assert result["counts"] == {"train_clear": 2, "valid_clear": 2, "valid_weather": 6, "validation_total": 8}
    assert len((out / "train_sources.txt").read_text().splitlines()) == 2
    assert len((out / "val_selection.txt").read_text().splitlines()) == 8
    assert "test:" not in (out / "dataset.yaml").read_text(encoding="utf-8")
    rows = [__import__("json").loads(x) for x in (out / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    assert Counter(x["condition"] for x in rows if x["split"] == "valid") == {"clear": 2, "fog": 2, "rain": 2, "lowlight": 2}
    for row in rows:
        assert Path(row["output_label"]).read_bytes() == Path(row["source_label"]).read_bytes()
    assert all(path.read_bytes() == data for path, data in expected.items())
    with pytest.raises(FileExistsError):
        module.prepare(original, out, expected_counts={"train": 2, "valid": 2}, seed=3)


def test_rejects_cross_split_source_id_before_rendering(tmp_path):
    module = subject()
    for split in ("train", "valid"):
        image = tmp_path / split / "images/shared.png"
        label = tmp_path / split / "labels/shared.txt"
        image.parent.mkdir(parents=True)
        label.parent.mkdir(parents=True)
        cv2.imwrite(str(image), np.full((16, 16, 3), 100, dtype=np.uint8))
        label.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        module.prepare(tmp_path, tmp_path / "out", expected_counts={"train": 1, "valid": 1}, seed=3)


def test_changed_source_does_not_publish_consumable_entries(tmp_path, monkeypatch):
    module = subject()
    original = tmp_path / "original"
    for split, count in (("train", 1), ("valid", 2)):
        for i in range(count):
            image = original / split / "images" / f"{split}_{i}.png"
            label = original / split / "labels" / f"{split}_{i}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(image), np.full((16, 16, 3), 40 + i + (80 if split == "valid" else 0), dtype=np.uint8))
            label.write_text("", encoding="utf-8")
    source_to_change = original / "train/images/train_0.png"
    def changing_renderer(image, condition, severity, seed):
        cv2.imwrite(str(source_to_change), np.full((16, 16, 3), 250, dtype=np.uint8))
        return image.copy(), {}
    monkeypatch.setattr(module, "render_candidate", changing_renderer)
    monkeypatch.setattr(module, "renderer_version", lambda: "fixture")
    destination = tmp_path / "failed_build"
    with pytest.raises(RuntimeError, match="source changed"):
        module.prepare(original, destination, expected_counts={"train": 1, "valid": 2})
    for name in ("manifest.jsonl", "dataset.yaml", "train_sources.txt", "val_selection.txt", "preparation_summary.json"):
        assert not (destination / name).exists(), f"Failed preparation published {name}"
