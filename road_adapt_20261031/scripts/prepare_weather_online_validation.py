"""Prepare source-only training mapping and fixed validation; never reads test images."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
CONDITIONS = ("fog", "rain", "lowlight")
NAMES = {0: "D00-纵向裂缝", 1: "D10-横向裂缝", 2: "D20-网状裂缝", 3: "D40-坑槽",
         4: "井盖", 5: "纵向修补", 6: "横向修补"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).digest()[:8], "big")


def renderer_version():
    from weather_online_render import RENDERER_VERSION
    return RENDERER_VERSION


def render_candidate(image, condition, severity, seed):
    from weather_online_render import render_weather
    return render_weather(image, condition, severity, seed)


def severity_table(rows, condition, seed):
    """Exact half mild/medium, deterministic and independent of input ordering.

    This random source allocation is not a full paired severity comparison.
    """
    if condition not in CONDITIONS:
        raise ValueError("Unknown weather condition")
    identities = [row["original_id"] for row in rows]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate source identity")
    if len(identities) % 2:
        raise ValueError("Validation sources must be even for exact half severity allocation")
    order = sorted(identities, key=lambda source: (stable_seed("valid-severity", seed, condition, source), source))
    return {identity: 1 if index < len(order) // 2 else 2 for index, identity in enumerate(order)}


def source_rows(original, split, expected):
    images = sorted(path for path in (original / split / "images").iterdir()
                    if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(images) != expected:
        raise ValueError(f"{split} sources: expected {expected}, found {len(images)}")
    rows = []
    for image_path in images:
        label_path = original / split / "labels" / (image_path.stem + ".txt")
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing original label: {label_path}")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot decode source: {image_path}")
        height, width = image.shape[:2]
        class_counts = Counter()
        small_boxes = 0
        for line in label_path.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            if len(fields) != 5:
                raise ValueError(f"Malformed YOLO label: {label_path}")
            values = list(map(float, fields))
            category = int(values[0])
            if category not in NAMES or values[0] != category or not all(0 <= x <= 1 for x in values[1:]):
                raise ValueError(f"Invalid YOLO target: {label_path}")
            class_counts[category] += 1
            small_boxes += values[3] * width * values[4] * height < 32 ** 2
        rows.append(dict(original_id=image_path.stem, split=split, condition="clear", severity=0,
                         source_image=str(image_path.resolve()), source_label=str(label_path.resolve()),
                         output_image=str(image_path.resolve()), output_label=str(label_path.resolve()),
                         width=width, height=height, source_sha256=sha(image_path), output_sha256=sha(image_path),
                         label_sha256=sha(label_path), seed=0, parameters={},
                         source_class_counts=dict(class_counts), source_small_boxes=int(small_boxes)))
    return rows


def prepare(original, destination, *, expected_counts=None, seed=20261126):
    original, destination = Path(original).resolve(), Path(destination).resolve()
    expected_counts = expected_counts or {"train": 6000, "valid": 1000}
    if destination.exists():
        raise FileExistsError(f"Use a new destination, never overwrite existing development data: {destination}")
    started = time.monotonic()
    train = source_rows(original, "train", expected_counts["train"])
    valid = source_rows(original, "valid", expected_counts["valid"])
    if {r["original_id"] for r in train} & {r["original_id"] for r in valid}:
        raise ValueError("Source identity crosses train/valid split")
    if {r["source_sha256"] for r in train} & {r["source_sha256"] for r in valid}:
        raise ValueError("Identical source bytes cross train/valid split")
    version = renderer_version()
    tables = {condition: severity_table(valid, condition, seed) for condition in CONDITIONS}
    destination.mkdir(parents=True)
    (destination / "valid/images").mkdir(parents=True)
    (destination / "valid/labels").mkdir(parents=True)
    generated = []
    for source_index, clear in enumerate(valid, 1):
        bgr = cv2.imread(clear["source_image"])
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for condition in CONDITIONS:
            severity = tables[condition][clear["original_id"]]
            render_seed = stable_seed("fixed-valid", version, seed, clear["original_id"], condition, severity)
            transformed, parameters = render_candidate(rgb, condition, severity, render_seed)
            if transformed.shape != rgb.shape or transformed.dtype != np.uint8:
                raise ValueError("Renderer changed image geometry or dtype")
            stem = f"{clear['original_id']}__{condition}_s{severity}"
            image_path = destination / "valid/images" / (stem + ".png")
            label_path = destination / "valid/labels" / (stem + ".txt")
            if not cv2.imwrite(str(image_path), cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Cannot save transformed validation image: {image_path}")
            shutil.copyfile(clear["source_label"], label_path)
            if sha(label_path) != clear["label_sha256"]:
                raise ValueError("Copied target bytes changed")
            generated.append({**clear, "condition": condition, "severity": severity,
                              "output_image": str(image_path), "output_label": str(label_path),
                              "output_sha256": sha(image_path), "seed": render_seed, "parameters": parameters,
                              "renderer_version": version})
        if source_index % 100 == 0:
            print("VALIDATION_BUILD", json.dumps(dict(sources=source_index, weather_files=len(generated),
                  seconds=round(time.monotonic() - started, 2))), flush=True)
    all_rows = train + valid + generated
    # Publish consumable entry points only after source invariance succeeds.
    # Consumers additionally require the completed preparation_summary marker.
    for row in train + valid:
        if sha(row["source_image"]) != row["source_sha256"] or sha(row["source_label"]) != row["label_sha256"]:
            raise RuntimeError("Original source changed while preparing data")
    manifest = destination / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in all_rows), encoding="utf-8")
    (destination / "train_sources.txt").write_text("".join(r["output_image"] + "\n" for r in train), encoding="utf-8")
    (destination / "val_selection.txt").write_text("".join(r["output_image"] + "\n" for r in valid + generated), encoding="utf-8")
    data = dict(path=str(destination), train=str(destination / "train_sources.txt"),
                val=str(destination / "val_selection.txt"), nc=7, names=NAMES)
    (destination / "dataset.yaml").write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    summary = dict(status="completed", renderer_version=version, seed=seed,
                   counts=dict(train_clear=len(train), valid_clear=len(valid), valid_weather=len(generated),
                               validation_total=len(valid) + len(generated)),
                   severity_counts=dict(Counter(f"{r['condition']}_s{r['severity']}" for r in generated)),
                   source_split_disjoint=True, original_source_bytes_unchanged=True,
                   test_images_accessed=False, geometry="render at original resolution, native square resize at read time",
                   encoding="weather PNG, clear original bytes; no extra weather-only lossy JPEG re-encoding",
                   manifest_sha256=sha(manifest), builder_sha256=sha(__file__),
                   renderer_sha256=sha(PROJECT / "weather_online_render.py") if (PROJECT / "weather_online_render.py").exists() else None,
                   elapsed_seconds=time.monotonic() - started)
    (destination / "preparation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("VALIDATION_READY", json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=20261126, type=int)
    args = parser.parse_args()
    prepare(args.original, args.output, seed=args.seed)
