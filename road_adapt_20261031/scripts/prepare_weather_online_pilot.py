"""Prepare a deterministic train-only weather pilot and paired ROI contact sheets.

Default: 60 train sources x (clear + 3 weather x 3 severity) = 600 lossless PNGs.
All original YOLO labels are copied byte-for-byte. QC metrics never remove labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from weather_online_render import PARAMETER_RANGES, RENDERER_VERSION, render_weather

DEFAULT_TRAIN = Path(r"D:/Users/86186/ResearchData/SVRDD-official-split/train")
CONDITIONS = [("clear", 0)] + [(weather, severity) for weather in ("fog", "rain", "lowlight") for severity in (1, 2, 3)]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _seed(source_id: str, condition: str, severity: int, base_seed: int) -> int:
    key = f"{base_seed}|train|{source_id}|{condition}|{severity}".encode("utf8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def _labels(raw: bytes) -> list[list[float]]:
    boxes = []
    for line in raw.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not np.isfinite(values).all():
            raise ValueError("invalid YOLO annotation")
        class_id, x, y, width, height = values
        if class_id != int(class_id) or not 0 <= class_id < 7:
            raise ValueError("invalid YOLO class")
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError("invalid normalized YOLO geometry")
        boxes.append(values)
    return boxes


def _select(source_train: Path, count: int, base_seed: int) -> list[dict]:
    images = [p for p in (source_train / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    candidates, seen = [], set()
    for path in sorted(images):
        if path.stem in seen:
            raise ValueError(f"duplicate image stem: {path.stem}")
        seen.add(path.stem)
        label_path = source_train / "labels" / (path.stem + ".txt")
        raw = label_path.read_bytes()
        boxes = _labels(raw)
        candidates.append({"image": path, "label": label_path, "label_bytes": raw, "boxes": boxes,
                           "classes": {int(box[0]) for box in boxes}})
    if len(candidates) < count:
        raise ValueError(f"requested {count} train sources, only {len(candidates)} available")
    candidates.sort(key=lambda row: _seed(row["image"].stem, "selection", 0, base_seed))
    selected, selected_stems = [], set()

    def add(row, reason):
        if row["image"].stem in selected_stems or len(selected) >= count:
            return False
        row = dict(row, selection_reason=reason)
        selected.append(row)
        selected_stems.add(row["image"].stem)
        return True

    # The quota controls preview coverage, not the later training distribution.
    quota = min(5, max(1, count // 10))
    for class_id in range(7):
        picked = 0
        for row in candidates:
            if class_id in row["classes"] and add(row, f"class_{class_id}"):
                picked += 1
                if picked >= quota:
                    break
    for name, predicate in (
        ("thin_normalized_proxy", lambda box: min(box[3:]) <= 0.018 or max(box[3:]) / min(box[3:]) >= 5),
        ("small_area_normalized_proxy", lambda box: box[3] * box[4] <= 0.0025),
    ):
        picked = 0
        for row in candidates:
            if any(predicate(box) for box in row["boxes"]) and add(row, name):
                picked += 1
                if picked >= min(10, count):
                    break
    for row in candidates:
        add(row, "deterministic_fill")
    return selected


def _roi(boxes: list[list[float]], width: int, height: int) -> dict:
    if not boxes:
        side = min(width, height, 256)
        x0, y0 = (width - side) // 2, (height - side) // 2
        return {"kind": "unannotated_center", "class_id": None, "box_index": None,
                "crop_xyxy": [x0, y0, x0 + side, y0 + side], "target_box_xyxy": None}
    index, box = min(enumerate(boxes), key=lambda item: (
        min(item[1][3] * width, item[1][4] * height), item[1][3] * item[1][4]))
    class_id, x, y, normalized_width, normalized_height = box
    box_width, box_height = normalized_width * width, normalized_height * height
    x0, y0 = max(0, int(np.floor(x * width - box_width / 2))), max(0, int(np.floor(y * height - box_height / 2)))
    x1, y1 = min(width, int(np.ceil(x * width + box_width / 2))), min(height, int(np.ceil(y * height + box_height / 2)))
    padding = max(6, round(min(box_width, box_height) * 0.08))
    crop = [max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)]
    return {"kind": "thinnest_bbox_with_context", "class_id": int(class_id), "box_index": index,
            "target_box_xyxy": [x0, y0, x1, y1], "crop_xyxy": crop,
            "box_width_pixels": box_width, "box_height_pixels": box_height}


def _stats(rgb: np.ndarray) -> dict:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {"mean_luma_bt601_srgb": float(gray.mean()), "std_luma_bt601_srgb": float(gray.std()),
            "near_black_fraction_luma_le_5": float((gray <= 5).mean()),
            "near_white_fraction_luma_ge_250": float((gray >= 250).mean()),
            "full_black": not bool(np.any(rgb))}


def _panel(rgb: np.ndarray, title: str, roi: bool = False) -> np.ndarray:
    target_width, target_height, caption_height = 256, 192, 28
    panel = np.full((target_height + caption_height, target_width, 3), 24, np.uint8)
    scale = min(target_width / rgb.shape[1], target_height / rgb.shape[0])
    size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
    interpolation = cv2.INTER_NEAREST if roi and scale > 1 else cv2.INTER_AREA
    resized = cv2.resize(rgb, size, interpolation=interpolation)
    x, y = (target_width - size[0]) // 2, (target_height - size[1]) // 2
    panel[y:y + size[1], x:x + size[0]] = resized
    cv2.putText(panel, title[:45], (5, target_height + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (235, 235, 235), 1, cv2.LINE_AA)
    return panel


def _write_png(path: Path, rgb: np.ndarray) -> bytes:
    encoded_ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not encoded_ok:
        raise ValueError(f"PNG encoding failed: {path}")
    raw = encoded.tobytes()
    path.write_bytes(raw)
    return raw


def prepare_pilot(source_train: Path, destination: Path, source_count: int = 60, base_seed: int = 20261126) -> dict:
    source_train, destination = Path(source_train).resolve(), Path(destination).resolve()
    if source_train.name.lower() != "train":
        raise ValueError("pilot can read only an explicitly named train directory")
    if source_count < 1:
        raise ValueError("source_count must be positive")
    if source_train == destination or source_train in destination.parents or destination in source_train.parents:
        raise ValueError("source train and destination must be separate")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("pilot destination must be empty; create a new versioned directory")
    selected = _select(source_train, source_count, base_seed)
    for directory in ("images", "labels", "contact_sheets", "roi_sheets"):
        (destination / directory).mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    records, selected_records, contact_rows, roi_rows = [], [], [], []
    source_checks, source_classes = [], Counter()
    for index, source in enumerate(selected):
        path, label_raw = source["image"], source["label_bytes"]
        image_raw = path.read_bytes()
        bgr = cv2.imdecode(np.frombuffer(image_raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"unreadable train image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        roi = _roi(source["boxes"], width, height)
        x0, y0, x1, y1 = roi["crop_xyxy"]
        source_stats, source_roi_stats = _stats(rgb), _stats(rgb[y0:y1, x0:x1])
        image_sha, label_sha = _sha(image_raw), _sha(label_raw)
        source_classes.update(source["classes"])
        source_checks.append((path, image_sha, source["label"], label_sha))
        selected_records.append({"source_id": path.stem, "source_image": str(path),
                                 "source_label": str(source["label"]), "source_sha256": image_sha,
                                 "label_sha256": label_sha, "selection_reason": source["selection_reason"],
                                 "classes": sorted(source["classes"]), "width": width, "height": height,
                                 "annotation_count": len(source["boxes"]), "roi": roi})
        full_panels, roi_panels = [], []
        for condition, severity in CONDITIONS:
            seed = _seed(path.stem, condition, severity, base_seed)
            output, parameters = render_weather(rgb, condition, severity, seed)
            suffix = "clear" if condition == "clear" else f"{condition}_s{severity}"
            stem = f"{path.stem}__{suffix}"
            relative_image, relative_label = f"images/{stem}.png", f"labels/{stem}.txt"
            output_raw = _write_png(destination / relative_image, output)
            (destination / relative_label).write_bytes(label_raw)
            output_stats, roi_stats = _stats(output), _stats(output[y0:y1, x0:x1])
            frame_denominator = source_stats["mean_luma_bt601_srgb"]
            roi_denominator = source_roi_stats["mean_luma_bt601_srgb"]
            quality = {"frame": output_stats, "roi": roi_stats,
                       "frame_mean_ratio_to_clear": output_stats["mean_luma_bt601_srgb"] / frame_denominator if frame_denominator else None,
                       "roi_mean_ratio_to_clear": roi_stats["mean_luma_bt601_srgb"] / roi_denominator if roi_denominator else None}
            records.append({"source_split": "train", "source_id": path.stem, "source_image": str(path),
                            "source_label": str(source["label"]), "source_sha256": image_sha,
                            "label_sha256": label_sha, "condition": condition, "severity": severity,
                            "seed": seed, "parameters": parameters, "width": width, "height": height,
                            "output_image": relative_image, "output_sha256": _sha(output_raw),
                            "output_label": relative_label, "roi": roi, "quality": quality})
            title = f"{index + 1:02d} {path.stem[-15:]} {suffix}"
            full_panels.append(_panel(output, title))
            roi_panels.append(_panel(output[y0:y1, x0:x1], f"{index + 1:02d} C{roi['class_id']} {suffix}", roi=True))
        contact_rows.append(np.hstack(full_panels))
        roi_rows.append(np.hstack(roi_panels))
        if len(contact_rows) == 5 or index == len(selected) - 1:
            group = index // 5 + 1
            _write_png(destination / "contact_sheets" / f"contact_{group:02d}.png", np.vstack(contact_rows))
            _write_png(destination / "roi_sheets" / f"roi_{group:02d}.png", np.vstack(roi_rows))
            contact_rows.clear()
            roi_rows.clear()
        if (index + 1) % 10 == 0 or index == len(selected) - 1:
            print(f"pilot train sources {index + 1}/{len(selected)}; views {len(records)}", flush=True)

    source_unchanged = all(_sha(image.read_bytes()) == image_sha and _sha(label.read_bytes()) == label_sha
                           for image, image_sha, label, label_sha in source_checks)
    if not source_unchanged:
        raise ValueError("source bytes changed during pilot preparation")
    manifest_raw = ("\n".join(json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False) for row in records) + "\n").encode("utf8")
    (destination / "pilot_manifest.jsonl").write_bytes(manifest_raw)
    (destination / "selected_sources.json").write_text(json.dumps(selected_records, ensure_ascii=False, indent=2), encoding="utf8")
    counts = Counter(f"{row['condition']}/s{row['severity']}" for row in records)
    quality_summary = {}
    for condition, severity in CONDITIONS:
        rows = [row for row in records if row["condition"] == condition and row["severity"] == severity]
        ratios = [row["quality"]["roi_mean_ratio_to_clear"] for row in rows if row["quality"]["roi_mean_ratio_to_clear"] is not None]
        quality_summary[f"{condition}/s{severity}"] = {
            "views": len(rows), "full_black_views": sum(row["quality"]["frame"]["full_black"] for row in rows),
            "roi_mean_ratio_min": min(ratios) if ratios else None,
            "roi_mean_ratio_median": float(np.median(ratios)) if ratios else None,
            "roi_mean_ratio_max": max(ratios) if ratios else None}
    snapshot = {"renderer_version": RENDERER_VERSION, "parameter_ranges": PARAMETER_RANGES,
                "renderer_code_sha256": _sha((ROOT / "weather_online_render.py").read_bytes()),
                "numpy_version": np.__version__, "opencv_version": cv2.__version__,
                "base_seed": base_seed, "source_split": "train",
                "selection_policy": "class coverage -> thin normalized proxy -> small normalized area -> hash-order fill",
                "encoding": "all views including clear saved as lossless PNG; no JPEG asymmetry"}
    snapshot_raw = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, indent=2).encode("utf8")
    (destination / "renderer_snapshot.json").write_bytes(snapshot_raw)
    summary = {"source_count": len(selected), "views": len(records), "by_condition": dict(counts),
               "source_class_presence_counts": {str(key): value for key, value in sorted(source_classes.items())},
               "manifest_sha256": _sha(manifest_raw), "renderer_snapshot_sha256": _sha(snapshot_raw),
               "source_bytes_unchanged": source_unchanged, "test_pixels_read": False,
               "human_review": {"completed": False, "owner": "root",
                                "must_inspect": ["mild/medium full frames", "thin and small ROI retention",
                                                 "strong views only as pilot candidates"],
                                "training_release_approved": False},
               "quality_statistics_only_no_gt_deletion": True, "quality_summary": quality_summary,
               "render_elapsed_seconds": time.monotonic() - started}
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    (destination / "REVIEW_PENDING.md").write_text(
        "# Pilot review pending\n\n60-source default pilot: clear + fog/rain/lowlight S1/S2/S3, same source and crop coordinates.\n"
        "Source selection is preview coverage, not a training distribution. All labels are copied unchanged.\n"
        "ROI rows prioritize the thinnest annotated box; no brightness threshold removes GT.\n"
        "Inspect contact_sheets and roi_sheets, especially fine cracks, before freezing renderer or training.\n"
        "Severity3 is not automatically approved for training or stress evaluation.\n", encoding="utf8")
    return summary



def prepare_context_roi_sheets(pilot_dir: Path, padding: int = 16, min_size: int = 64) -> dict:
    """Review existing pilot PNGs with shared context; never call the renderer.

    Expand each GT box by >=16px, with >=64px dimensions where image bounds allow.
    Additional context caps the crop aspect ratio at3:1 to avoid thin display strips.
    Green outline is2px outside the true GT boundary so fine target pixels remain visible.
    """
    pilot_dir = Path(pilot_dir).resolve()
    rows = [json.loads(line) for line in (pilot_dir / "pilot_manifest.jsonl").read_text(encoding="utf8").splitlines()]
    grouped = {}
    for row in rows:
        if row["source_split"] != "train":
            raise ValueError("context review accepts only train-source pilot records")
        grouped.setdefault(row["source_id"], []).append(row)
    output_dir = pilot_dir / "context_roi_sheets"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("context review directory is nonempty")
    output_dir.mkdir(parents=True, exist_ok=True)
    padding, min_size = max(16, int(padding)), max(64, int(min_size))
    panels_by_source, context_records = [], []
    for index, (source_id, variants) in enumerate(grouped.items()):
        if {(row["condition"], row["severity"]) for row in variants} != set(CONDITIONS) or len(variants) != 10:
            raise ValueError("context review requires ten paired views per train source")
        width, height = variants[0]["width"], variants[0]["height"]
        target = variants[0]["roi"]["target_box_xyxy"]
        if target is None:
            center_x, center_y = width / 2, height / 2
            crop_width, crop_height = min(width, min_size), min(height, min_size)
        else:
            x0, y0, x1, y1 = target
            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
            crop_width = min(width, max(min_size, x1 - x0 + 2 * padding))
            crop_height = min(height, max(min_size, y1 - y0 + 2 * padding))
            crop_width = min(width, max(crop_width, int(np.ceil(crop_height / 3))))
            crop_height = min(height, max(crop_height, int(np.ceil(crop_width / 3))))
        left = max(0, min(width - crop_width, int(np.floor(center_x - crop_width / 2))))
        top = max(0, min(height - crop_height, int(np.floor(center_y - crop_height / 2))))
        crop = [left, top, left + crop_width, top + crop_height]
        context_records.append({"source_id": source_id, "crop_xyxy": crop,
                                "target_box_xyxy": target, "width": width, "height": height,
                                "padding_minimum_requested": padding, "minimum_dimension_requested": min_size,
                                "display_max_aspect_ratio": 3, "bbox_outline_outset_pixels": 2,
                                "class_id": variants[0]["roi"]["class_id"],
                                "shared_crop_for_all_ten_views": True})
        source_panels = []
        by_condition = {(row["condition"], row["severity"]): row for row in variants}
        for condition, severity in CONDITIONS:
            row = by_condition[(condition, severity)]
            path = (pilot_dir / row["output_image"]).resolve()
            if pilot_dir not in path.parents:
                raise ValueError("pilot image path escapes the pilot directory")
            bgr = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None or bgr.shape[:2] != (height, width):
                raise ValueError(f"invalid pilot image geometry: {path}")
            roi_image = cv2.cvtColor(bgr[top:top + crop_height, left:left + crop_width], cv2.COLOR_BGR2RGB)
            if target is not None:
                outline_start = (max(0, target[0] - left - 2), max(0, target[1] - top - 2))
                outline_end = (min(crop_width - 1, target[2] - left + 1), min(crop_height - 1, target[3] - top + 1))
                cv2.rectangle(roi_image, outline_start, outline_end, (50, 230, 80), 1)
            suffix = "clear" if condition == "clear" else f"{condition}_s{severity}"
            title = f"{index + 1:02d} C{row['roi']['class_id']} {suffix}"
            source_panels.append(_panel(roi_image, title, roi=True))
        panels_by_source.append(np.hstack(source_panels))
        if len(panels_by_source) == 5 or index == len(grouped) - 1:
            _write_png(output_dir / f"context_roi_{index // 5 + 1:02d}.png", np.vstack(panels_by_source))
            panels_by_source.clear()
    (pilot_dir / "context_roi_manifest.json").write_text(json.dumps(context_records, indent=2), encoding="utf8")
    summary = {"sources": len(grouped), "views": len(rows), "sheets": (len(grouped) + 4) // 5,
               "padding_minimum": padding, "minimum_dimension": min_size, "max_crop_aspect_ratio": 3,
               "existing_renderer_and_contact_sheets_unchanged": True,
               "bbox_display": "green outline2px outside unchanged GT boundary",
               "human_review_completed": False, "source_images_read": False,
               "review_note": "A target already ambiguous in the clear image is not automatically a weather-rendering failure."}
    (pilot_dir / "context_roi_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--source-count", type=int, default=60)
    parser.add_argument("--base-seed", type=int, default=20261126)
    parser.add_argument("--context-only", action="store_true", help="review existing pilot views without rendering")
    args = parser.parse_args()
    summary = (prepare_context_roi_sheets(args.destination) if args.context_only else
               prepare_pilot(args.source_train, args.destination, args.source_count, args.base_seed))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

