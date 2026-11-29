"""Contracts for fixed r1 test data, never a model evaluation."""
from pathlib import Path
import hashlib
import importlib
import json
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def component(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name == name:
            pytest.fail(f"{name} has not been implemented")
        raise


@pytest.fixture
def setup_data(tmp_path):
    source = tmp_path / "test"
    (source / "images").mkdir(parents=True)
    (source / "labels").mkdir()
    for index, cls in enumerate((0, 6)):
        image = np.full((24, 32, 3), (120 + index, 85, 50), np.uint8)
        assert cv2.imwrite(str(source / "images" / f"test{index}.png"), image)
        (source / "labels" / f"test{index}.txt").write_text(f"{cls} 0.5 0.5 0.1 0.5\n", encoding="utf8")
    dev = tmp_path / "dev"
    dev.mkdir()
    manifest = dev / "manifest.jsonl"
    manifest.write_text(
        json.dumps({"split": "train", "original_id": "dev_train", "source_sha256": "0" * 64}) + "\n" +
        json.dumps({"split": "valid", "original_id": "dev_valid", "source_sha256": "1" * 64}) + "\n",
        encoding="utf8")
    (dev / "train_sources.txt").write_text("not_read_as_pixels_train.jpg\n", encoding="utf8")
    (dev / "val_selection.txt").write_text("not_read_as_pixels_valid.jpg\n", encoding="utf8")
    return source, manifest, tmp_path / "new_test"


def prepare(setup_data):
    source, dev, destination = setup_data
    builder = component("scripts.prepare_weather_online_test")
    summary = builder.prepare(source, dev, destination, expected_sources=2, expected_shape=(24, 32))
    return builder, source, dev, destination, summary


def test_rejects_existing_destination_before_writing(setup_data):
    source, dev, destination = setup_data
    destination.mkdir()
    (destination / "sentinel").write_text("keep", encoding="utf8")
    with pytest.raises(FileExistsError):
        component("scripts.prepare_weather_online_test").prepare(source, dev, destination)
    assert (destination / "sentinel").read_text(encoding="utf8") == "keep"


def test_default_requires_one_thousand_test_sources(setup_data):
    source, dev, destination = setup_data
    with pytest.raises(ValueError, match="1000"):
        component("scripts.prepare_weather_online_test").prepare(source, dev, destination)
    assert not destination.exists()


def test_builds_same_source_seven_views_and_copies_gt(setup_data):
    builder, source, dev, destination, summary = prepare(setup_data)
    rows = [json.loads(x) for x in (destination / "manifest.jsonl").read_text(encoding="utf8").splitlines()]
    assert len(rows) == 14
    assert {row["split"] for row in rows} == {"test"}
    assert summary["counts"] == dict(test_sources=2, test_clear=2, test_weather=12, test_total=14, test_all=14, fog=4, rain=4, lowlight=4)
    assert summary["status"] == "completed"
    assert summary["model_metrics_evaluated"] is False
    assert summary["source_bytes_unchanged"] is True
    assert summary["seed_namespace"] == "formal-test-r1-20261126"
    assert summary["renderer_version"] == "svrdd-online-rgb-20261126-r1"
    assert summary["renderer_sha256"] == "ee606fb44e3d82b8edf6e6ececec3ce8fd64abecd95fe6e9492ed44b84c99444"
    for source_id in ("test0", "test1"):
        group = [r for r in rows if r["original_id"] == source_id]
        assert {(r["condition"], r["severity"]) for r in group} == {
            ("clear", 0), ("fog", 1), ("fog", 2), ("rain", 1), ("rain", 2), ("lowlight", 1), ("lowlight", 2)}
        clear = next(r for r in group if r["condition"] == "clear")
        assert Path(clear["output_image"]).parent == source / "images"
        expected_gt = (source / "labels" / f"{source_id}.txt").read_bytes()
        for row in group:
            assert row["source_image"] == clear["output_image"]
            assert Path(row["output_label"]).read_bytes() == expected_gt
            assert cv2.imread(row["output_image"]).shape == (24, 32, 3)
            if row["condition"] != "clear":
                assert Path(row["output_image"]).suffix == ".png"
                assert row["parameters"]["seed"] == row["seed"]
                dev_seed = int.from_bytes(hashlib.sha256(
                    f"fixed-valid|svrdd-online-rgb-20261126-r1|20261126|{source_id}|{row['condition']}|{row['severity']}".encode()).digest()[:8], "big")
                assert row["seed"] != dev_seed
    for group, count in (("primary", 12), ("clear", 2), ("fog", 4), ("rain", 4), ("lowlight", 4), ("all", 14)):
        config = yaml.safe_load((destination / "configs" / f"test_{group}.yaml").read_text(encoding="utf8"))
        assert len(Path(config["test"]).read_text(encoding="utf8").splitlines()) == count
        assert config["nc"] == 7 and len(config["names"]) == 7
        assert Path(config["train"]).parent == dev.parent
        assert Path(config["val"]).parent == dev.parent
    assert not (destination / "configs" / "test_severe.yaml").exists()


@pytest.mark.parametrize("overlap", ("id", "hash", "invalid_split"))
def test_rejects_development_overlap_or_non_development_manifest(setup_data, overlap):
    source, dev, destination = setup_data
    rows = [json.loads(x) for x in dev.read_text(encoding="utf8").splitlines()]
    if overlap == "id":
        rows[0]["original_id"] = "test0"
    elif overlap == "hash":
        rows[0]["source_sha256"] = hashlib.sha256((source / "images" / "test0.png").read_bytes()).hexdigest()
    else:
        rows[0]["split"] = "test"
    dev.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        component("scripts.prepare_weather_online_test").prepare(source, dev, destination, expected_sources=2, expected_shape=(24, 32))
    assert not destination.exists()


def test_refuses_renderer_that_differs_from_locked_sha(setup_data, monkeypatch):
    source, dev, destination = setup_data
    builder = component("scripts.prepare_weather_online_test")
    monkeypatch.setattr(builder, "LOCKED_RENDERER_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="renderer"):
        builder.prepare(source, dev, destination, expected_sources=2, expected_shape=(24, 32))
    assert not destination.exists()


@pytest.mark.parametrize("failure", ("source_changes", "bad_geometry", "bad_provenance"))
def test_failure_never_publishes_manifest_configs_or_completed_marker(setup_data, monkeypatch, failure):
    source, dev, destination = setup_data
    builder = component("scripts.prepare_weather_online_test")
    real_render = builder.render_weather
    changed = False

    def failing_render(image, condition, severity, seed):
        nonlocal changed
        output, params = real_render(image, condition, severity, seed)
        if failure == "bad_geometry":
            return output[:, :-1], params
        if failure == "bad_provenance":
            params["renderer_version"] = "unfrozen-version"
            return output, params
        if not changed:
            (source / "labels" / "test0.txt").write_text("0 0.4 0.4 0.1 0.1\n", encoding="utf8")
            changed = True
        return output, params

    monkeypatch.setattr(builder, "render_weather", failing_render)
    with pytest.raises((RuntimeError, ValueError)):
        builder.prepare(source, dev, destination, expected_sources=2, expected_shape=(24, 32))
    assert not (destination / "manifest.jsonl").exists()
    assert not (destination / "preparation_summary.json").exists()
    assert not (destination / "configs").exists()
    assert not list(destination.glob("test_*.txt"))


def test_partial_publication_io_failure_rolls_back_entrypoints(setup_data, monkeypatch):
    source, dev, destination = setup_data
    builder = component("scripts.prepare_weather_online_test")
    real_replace = builder.os.replace
    calls = 0

    def fail_third_promotion(src, dst):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise OSError("fixture publication failure")
        return real_replace(src, dst)

    monkeypatch.setattr(builder.os, "replace", fail_third_promotion)
    with pytest.raises(OSError, match="fixture publication"):
        builder.prepare(source, dev, destination, expected_sources=2, expected_shape=(24, 32))
    assert not (destination / "manifest.jsonl").exists()
    assert not (destination / "preparation_summary.json").exists()
    assert not (destination / "configs").exists()
    assert not list(destination.glob("test_*.txt"))


def test_independent_audit_checks_all_artifacts_and_detects_split_mix(setup_data):
    builder, source, dev, destination, summary = prepare(setup_data)
    auditor = component("scripts.audit_weather_online_test")
    report = auditor.audit(destination, expected_sources=2, expected_shape=(24, 32))
    assert report["status"] == "passed"
    assert report["manifest_entries"] == 14
    assert report["unique_files_checked"] == 28
    assert report["source_count"] == 2
    assert report["model_metrics_evaluated"] is False
    assert report["images_decoded"] == 0
    path = destination / "manifest.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf8").splitlines()]
    rows[0]["split"] = "valid"
    path.write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf8")
    report = auditor.audit(destination, expected_sources=2, expected_shape=(24, 32))
    assert report["status"] == "failed"
    assert "non_test_rows" in report["errors"]


def test_independent_audit_rejects_post_build_source_mutation(setup_data):
    builder, source, dev, destination, summary = prepare(setup_data)
    auditor = component("scripts.audit_weather_online_test")
    (source / "labels" / "test0.txt").write_text("0 0.4 0.5 0.1 0.5\n", encoding="utf8")
    report = auditor.audit(destination, expected_sources=2, expected_shape=(24, 32))
    assert report["status"] == "failed"
    assert "file_hash_mismatch" in report["errors"]

