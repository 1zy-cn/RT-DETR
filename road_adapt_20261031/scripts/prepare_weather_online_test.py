"""Build fixed r1 S1/S2 test views; never imports a model or evaluates metrics."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from weather_online_render import PARAMETER_RANGES, RENDERER_VERSION, render_weather

LOCKED_RENDERER_SHA256 = "ee606fb44e3d82b8edf6e6ececec3ce8fd64abecd95fe6e9492ed44b84c99444"
LOCKED_RENDERER_VERSION = "svrdd-online-rgb-20261126-r1"
SEED_NAMESPACE = "formal-test-r1-20261126"
CONDITIONS = ("fog", "rain", "lowlight")
NAMES = {0:"D00-纵向裂缝",1:"D10-横向裂缝",2:"D20-网状裂缝",3:"D40-坑槽",
         4:"井盖",5:"纵向修补",6:"横向修补"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def encoded_json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf8")


def stable_seed(source_id, condition, severity, seed):
    key = f"{SEED_NAMESPACE}|{LOCKED_RENDERER_VERSION}|{seed}|{source_id}|{condition}|{severity}".encode("utf8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def development_identities(manifest):
    identities, hashes, split_by_id = set(), set(), {}
    for line in Path(manifest).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("split") not in ("train", "valid"):
            raise ValueError("development manifest contains a non train/valid split")
        identity, digest = row["original_id"], row["source_sha256"]
        if len(digest) != 64:
            raise ValueError("development source hash is malformed")
        if identity in split_by_id and split_by_id[identity] != row["split"]:
            raise ValueError("development source identity crosses splits")
        split_by_id[identity] = row["split"]
        identities.add(identity)
        hashes.add(digest)
    if set(split_by_id.values()) != {"train", "valid"}:
        raise ValueError("development manifest must establish train and valid identities")
    return identities, hashes


def label_counts(raw):
    counts = Counter()
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not np.isfinite(values).all():
            raise ValueError("malformed YOLO target")
        category, x, y, width, height = values
        if category != int(category) or int(category) not in NAMES:
            raise ValueError("invalid target class")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError("invalid normalized target")
        counts[int(category)] += 1
    return dict(counts)


def publish_entries(destination, artifacts):
    """Rollback every canonical consumer entry if any promotion fails."""
    staging = destination / "_pending_entries"
    staging.mkdir()
    for name, raw in artifacts.items():
        path = staging / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    promoted = []
    try:
        # The completed marker is deliberately inserted last by the caller.
        for name in artifacts:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / name, target)
            promoted.append(target)
    except BaseException:
        for path in reversed(promoted):
            if path.is_file():
                path.unlink()
        config_dir = destination / "configs"
        if config_dir.exists() and not any(config_dir.iterdir()):
            config_dir.rmdir()
        raise


def prepare(source_test, dev_manifest, destination, *, expected_sources=1000,
            expected_shape=(1024, 1024), seed=20261126):
    source_test, dev_manifest, destination = map(lambda p: Path(p).resolve(), (source_test, dev_manifest, destination))
    if destination.exists():
        raise FileExistsError(f"refusing existing destination: {destination}")
    if source_test.name.lower() != "test":
        raise ValueError("source must be the explicitly named test directory")
    if source_test == destination or source_test in destination.parents or destination in source_test.parents:
        raise ValueError("source and destination must be separate")
    renderer_path = PROJECT / "weather_online_render.py"
    if sha(renderer_path) != LOCKED_RENDERER_SHA256 or RENDERER_VERSION != LOCKED_RENDERER_VERSION:
        raise ValueError("renderer differs from frozen r1 version/SHA")
    images = sorted(p for p in (source_test / "images").iterdir()
                    if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(images) != expected_sources:
        raise ValueError(f"test sources expected {expected_sources}, found {len(images)}")
    if len({p.stem for p in images}) != len(images):
        raise ValueError("duplicate test source identity")
    dev_ids, dev_hashes = development_identities(dev_manifest)
    dev_sha = sha(dev_manifest)
    for name in ("train_sources.txt", "val_selection.txt"):
        if not (dev_manifest.parent / name).is_file():
            raise FileNotFoundError(f"frozen development list missing: {name}")
    sources = []
    label_bytes = {}
    for path in images:
        label_path = source_test / "labels" / (path.stem + ".txt")
        raw_label = label_path.read_bytes()
        digest = sha(path)
        if path.stem in dev_ids or digest in dev_hashes:
            raise ValueError(f"test source overlaps development: {path.stem}")
        counts = label_counts(raw_label)
        label_bytes[path.stem] = raw_label
        sources.append(dict(original_id=path.stem, source_image=str(path), source_label=str(label_path),
                            source_sha256=digest, label_sha256=hashlib.sha256(raw_label).hexdigest(),
                            source_class_counts=counts))
    frozen_ranges = {c:{str(s):PARAMETER_RANGES[c][s] for s in (1, 2)} for c in CONDITIONS}
    lock = dict(status="building_not_consumable", renderer_version=LOCKED_RENDERER_VERSION,
                renderer_sha256=LOCKED_RENDERER_SHA256, parameter_ranges=frozen_ranges,
                seed_namespace=SEED_NAMESPACE, seed=seed, expected_sources=expected_sources,
                expected_shape=list(expected_shape), dev_manifest=str(dev_manifest), dev_manifest_sha256=dev_sha,
                builder_sha256=sha(__file__), no_severe=True, model_metrics_evaluated=False)
    destination.mkdir(parents=True)
    (destination / "generation_lock.json").write_bytes(encoded_json(lock))
    (destination / "source_snapshot.json").write_bytes(encoded_json(sources))
    (destination / "test/images").mkdir(parents=True)
    (destination / "test/labels").mkdir(parents=True)
    started = time.monotonic()
    rows = []
    try:
        for index, source in enumerate(sources, 1):
            path = Path(source["source_image"])
            raw_image = path.read_bytes()
            if hashlib.sha256(raw_image).hexdigest() != source["source_sha256"]:
                raise RuntimeError("source image changed before rendering")
            bgr = cv2.imdecode(np.frombuffer(raw_image, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != tuple(expected_shape) or bgr.dtype != np.uint8:
                raise ValueError("test source geometry/dtype differs from frozen configuration")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            clear = dict(source, split="test", condition="clear", severity=0, seed=0,
                         width=width, height=height, parameters={}, renderer_version=LOCKED_RENDERER_VERSION,
                         output_image=str(path), output_label=source["source_label"],
                         output_sha256=source["source_sha256"])
            rows.append(clear)
            for condition in CONDITIONS:
                for severity in (1, 2):
                    render_seed = stable_seed(source["original_id"], condition, severity, seed)
                    transformed, parameters = render_weather(rgb, condition, severity, render_seed)
                    if transformed.shape != rgb.shape or transformed.dtype != np.uint8:
                        raise ValueError("renderer changed geometry/dtype")
                    if (parameters.get("renderer_version") != LOCKED_RENDERER_VERSION or
                        parameters.get("condition") != condition or parameters.get("severity") != severity or
                        parameters.get("seed") != render_seed or
                        parameters.get("configured_range") != PARAMETER_RANGES[condition][severity]):
                        raise ValueError("renderer provenance differs from frozen configuration")
                    stem = f"{source['original_id']}__{condition}_s{severity}"
                    image_path = destination / "test/images" / (stem + ".png")
                    label_path = destination / "test/labels" / (stem + ".txt")
                    ok, encoded = cv2.imencode(".png", cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR),
                                               [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    if not ok:
                        raise OSError("PNG encoding failed")
                    output_raw = encoded.tobytes()
                    image_path.write_bytes(output_raw)
                    label_path.write_bytes(label_bytes[source["original_id"]])
                    rows.append(dict(clear, condition=condition, severity=severity, seed=render_seed,
                                     parameters=parameters, output_image=str(image_path), output_label=str(label_path),
                                     output_sha256=hashlib.sha256(output_raw).hexdigest()))
            if index % 50 == 0 or index == len(sources):
                print(f"TEST_BUILD sources={index}/{len(sources)} weather_png={index * 6} seconds={time.monotonic()-started:.1f}",
                      flush=True)

        # No canonical manifest, lists, YAML or completion marker exists before these checks.
        for source in sources:
            if sha(source["source_image"]) != source["source_sha256"] or sha(source["source_label"]) != source["label_sha256"]:
                raise RuntimeError("test source bytes changed during generation")
        if sha(renderer_path) != LOCKED_RENDERER_SHA256 or sha(dev_manifest) != dev_sha:
            raise RuntimeError("renderer or development manifest changed during generation")
        if {r["split"] for r in rows} != {"test"} or len(rows) != expected_sources * 7:
            raise RuntimeError("test manifest group contract failed")
        source_groups = Counter(r["original_id"] for r in rows)
        if set(source_groups.values()) != {7}:
            raise RuntimeError("test source pairing count failed")
        manifest_raw = ("".join(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                                for row in rows)).encode("utf8")
        groups = {
            "primary":[r for r in rows if r["condition"] != "clear"],
            "clear":[r for r in rows if r["condition"] == "clear"],
            **{condition:[r for r in rows if r["condition"] == condition] for condition in CONDITIONS},
            "all":rows,
        }
        artifacts = {"manifest.jsonl":manifest_raw}
        list_paths, config_hashes, list_hashes = {}, {}, {}
        for group, selected in groups.items():
            list_name = f"test_{group}_{len(selected)}.txt"
            list_path = destination / list_name
            list_raw = ("".join(row["output_image"] + "\n" for row in selected)).encode("utf8")
            artifacts[list_name] = list_raw
            config = dict(path=str(destination), train=str(dev_manifest.parent/"train_sources.txt"),
                          val=str(dev_manifest.parent/"val_selection.txt"), test=str(list_path), nc=7, names=NAMES)
            config_raw = yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode("utf8")
            config_name = f"configs/test_{group}.yaml"
            artifacts[config_name] = config_raw
            list_paths[group] = str(list_path)
            list_hashes[group] = hashlib.sha256(list_raw).hexdigest()
            config_hashes[group] = hashlib.sha256(config_raw).hexdigest()
        summary = dict(status="completed", renderer_version=LOCKED_RENDERER_VERSION,
                       renderer_sha256=LOCKED_RENDERER_SHA256, builder_sha256=lock["builder_sha256"],
                       seed=seed, seed_namespace=SEED_NAMESPACE, source_test=str(source_test),
                       dev_manifest=str(dev_manifest), dev_manifest_sha256=dev_sha,
                       manifest_sha256=hashlib.sha256(manifest_raw).hexdigest(),
                       generation_lock_sha256=sha(destination/"generation_lock.json"),
                       source_snapshot_sha256=sha(destination/"source_snapshot.json"),
                       counts=dict(test_sources=expected_sources, test_clear=expected_sources,
                                   test_weather=expected_sources*6, test_total=expected_sources*7, test_all=expected_sources*7,
                                   fog=expected_sources*2, rain=expected_sources*2, lowlight=expected_sources*2),
                       severity_counts=dict(Counter(f"{r['condition']}_s{r['severity']}" for r in rows if r["condition"]!="clear")),
                       lists=list_paths, list_sha256=list_hashes, config_sha256=config_hashes,
                       source_bytes_unchanged=True, test_manifest_only=True, development_source_overlap=False,
                       model_metrics_evaluated=False, predictions_read=False, no_severe=True,
                       geometry="original RGB resolution; no resize; model-side640 is a separate evaluation setting",
                       encoding="weather lossless RGB8 PNG; clear external original references",
                       expected_shape=list(expected_shape), source_pixels_decoded_for_generation=expected_sources,
                       elapsed_seconds=time.monotonic()-started)
        artifacts["preparation_summary.json"] = encoded_json(summary)
        publish_entries(destination, artifacts)
        return summary
    except BaseException as error:
        (destination/"failure.json").write_bytes(encoded_json(dict(status="failed_unpublished",
             error_type=type(error).__name__, error=str(error), model_metrics_evaluated=False)))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-test", type=Path, default=Path("D:/Users/86186/ResearchData/SVRDD-official-split/test"))
    parser.add_argument("--dev-manifest", type=Path, default=Path("D:/Users/86186/ResearchData/SVRDD-weather-online-v2-dev-20261126/manifest.jsonl"))
    parser.add_argument("--destination", type=Path, default=Path("D:/Users/86186/ResearchData/SVRDD-weather-online-v2-test-r1"))
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_test, args.dev_manifest, args.destination, seed=args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

