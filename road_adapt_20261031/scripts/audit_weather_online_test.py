"""Independently audit fixed r1 test metadata/hashes; no model imports or pixel decoding."""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time

import yaml

PROJECT = Path(__file__).resolve().parents[1]
VERSION = "svrdd-online-rgb-20261126-r1"
RENDERER_SHA = "ee606fb44e3d82b8edf6e6ececec3ce8fd64abecd95fe6e9492ed44b84c99444"
NAMESPACE = "formal-test-r1-20261126"
NAMES = {0:"D00-纵向裂缝",1:"D10-横向裂缝",2:"D20-网状裂缝",3:"D40-坑槽",
         4:"井盖",5:"纵向修补",6:"横向修补"}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def key(path):
    return str(Path(path).absolute()).casefold()


def image_header(path):
    with Path(path).open("rb") as handle:
        raw = handle.read(65536)
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        width, height, depth, color, _, _, _ = struct.unpack(">IIBBBBB", raw[16:29])
        return dict(format="PNG", width=width, height=height, depth=depth, color=color)
    if raw[:2] == b"\xff\xd8":
        pos = 2
        while pos + 4 < len(raw):
            if raw[pos] != 255:
                pos += 1
                continue
            while pos < len(raw) and raw[pos] == 255:
                pos += 1
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9):
                continue
            if marker == 0xDA:
                break
            size = int.from_bytes(raw[pos:pos+2], "big")
            if marker in (0xC0,0xC1,0xC2,0xC3,0xC5,0xC6,0xC7,0xC9,0xCA,0xCB,0xCD,0xCE,0xCF):
                return dict(format="JPEG", width=int.from_bytes(raw[pos+5:pos+7], "big"),
                            height=int.from_bytes(raw[pos+3:pos+5], "big"), depth=raw[pos+2])
            if size < 2:
                break
            pos += size
    return dict(format="unresolved")


def audit(data_dir, *, expected_sources=1000, expected_shape=(1024, 1024)):
    started = time.monotonic()
    data_dir = Path(data_dir).resolve()
    errors, details = set(), []
    summary = json.loads((data_dir/"preparation_summary.json").read_text(encoding="utf8"))
    lock = json.loads((data_dir/"generation_lock.json").read_text(encoding="utf8"))
    sources = json.loads((data_dir/"source_snapshot.json").read_text(encoding="utf8"))
    rows = [json.loads(line) for line in (data_dir/"manifest.jsonl").read_text(encoding="utf8").splitlines() if line.strip()]
    if summary.get("status") != "completed" or (data_dir/"failure.json").exists():
        errors.add("completion_marker")
    if summary.get("model_metrics_evaluated") is not False or summary.get("predictions_read") is not False:
        errors.add("model_evaluation_scope")
    if len(rows) != expected_sources*7 or len(sources) != expected_sources:
        errors.add("manifest_or_source_count")
    if any(r.get("split") != "test" for r in rows):
        errors.add("non_test_rows")
    if any(r["condition"] != "clear" and r["severity"] not in (1, 2) for r in rows):
        errors.add("unexpected_severity")
    if any(summary.get(k) != v for k,v in (("renderer_version",VERSION),("renderer_sha256",RENDERER_SHA),
                                           ("seed_namespace",NAMESPACE))):
        errors.add("renderer_version_or_namespace")
    if lock.get("renderer_version") != VERSION or lock.get("renderer_sha256") != RENDERER_SHA:
        errors.add("generation_lock")
    for name, field in (("manifest.jsonl","manifest_sha256"),("generation_lock.json","generation_lock_sha256"),
                        ("source_snapshot.json","source_snapshot_sha256")):
        if digest(data_dir/name) != summary.get(field):
            errors.add("metadata_hash_mismatch")
    renderer_path = PROJECT/"weather_online_render.py"
    if digest(renderer_path) != RENDERER_SHA:
        errors.add("current_renderer_hash_mismatch")
    if digest(PROJECT/"scripts/prepare_weather_online_test.py") != summary.get("builder_sha256"):
        errors.add("current_builder_hash_mismatch")
    assignments = ast.parse(renderer_path.read_text(encoding="utf8"))
    ranges = next(ast.literal_eval(n.value) for n in assignments.body
                  if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="PARAMETER_RANGES" for t in n.targets))
    expected_ranges = {c:{str(s):ranges[c][s] for s in (1,2)} for c in ("fog","rain","lowlight")}
    if lock.get("parameter_ranges") != expected_ranges:
        errors.add("frozen_parameter_ranges")

    dev_manifest = Path(summary["dev_manifest"])
    if digest(dev_manifest) != summary.get("dev_manifest_sha256"):
        errors.add("development_manifest_changed")
    dev_ids, dev_hashes = set(), set()
    for line in dev_manifest.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") not in ("train","valid"):
            errors.add("development_manifest_split")
        dev_ids.add(r["original_id"])
        dev_hashes.add(r["source_sha256"])
    if any(s["original_id"] in dev_ids or s["source_sha256"] in dev_hashes for s in sources):
        errors.add("development_source_overlap")

    grouped = defaultdict(list)
    expected_files, image_paths, weather_paths = {}, set(), set()
    source_root = Path(summary["source_test"])
    snapshot = {s["original_id"]:s for s in sources}
    counts = Counter((r["condition"],r["severity"]) for r in rows)
    for row in rows:
        identity = row["original_id"]
        grouped[identity].append(row)
        condition, severity = row["condition"], row["severity"]
        if identity not in snapshot:
            errors.add("unknown_source")
            continue
        s = snapshot[identity]
        for field in ("source_image","source_label","source_sha256","label_sha256","source_class_counts"):
            if row.get(field) != s.get(field):
                errors.add("source_pair_mismatch")
        if (row.get("height"),row.get("width")) != tuple(expected_shape):
            errors.add("manifest_geometry")
        allowed = {key(s["source_image"]),key(s["source_label"])}
        if condition != "clear":
            allowed.update({key(data_dir/"test/images"/f"{identity}__{condition}_s{severity}.png"),
                            key(data_dir/"test/labels"/f"{identity}__{condition}_s{severity}.txt")})
        elif key(row["output_image"]) != key(s["source_image"]) or key(row["output_label"]) != key(s["source_label"]):
            errors.add("clear_reference_mismatch")
        if key(Path(s["source_image"]).parent) != key(source_root/"images") or key(Path(s["source_label"]).parent) != key(source_root/"labels"):
            errors.add("source_path_policy")
            continue
        for field, hash_field in (("source_image","source_sha256"),("source_label","label_sha256"),
                                  ("output_image","output_sha256"),("output_label","label_sha256")):
            path = key(row[field])
            if path not in allowed:
                errors.add("output_path_policy")
                continue
            if path in expected_files and expected_files[path] != row[hash_field]:
                errors.add("conflicting_file_hash")
            expected_files[path] = row[hash_field]
        image_paths.update({key(row["source_image"]),key(row["output_image"])})
        if condition != "clear":
            weather_paths.add(key(row["output_image"]))
            expected_seed = int.from_bytes(hashlib.sha256(
                f"{NAMESPACE}|{VERSION}|{summary['seed']}|{identity}|{condition}|{severity}".encode("utf8")).digest()[:8],"big")
            params = row["parameters"]
            if (row["seed"] != expected_seed or params.get("seed") != expected_seed or
                params.get("condition") != condition or params.get("severity") != severity or
                params.get("renderer_version") != VERSION or params.get("input_color_order") != "RGB"):
                errors.add("seed_or_parameter_provenance")
            if params.get("configured_range") != ranges[condition][severity]:
                errors.add("configured_parameter_range")
            realized = params["realized"]
            for name, bounds in ranges[condition][severity].items():
                if isinstance(bounds,list) and len(bounds)==2:
                    if not bounds[0] <= realized[name] <= bounds[1]:
                        errors.add("realized_parameter_out_of_range")
    expected_pairs = {("clear",0),("fog",1),("fog",2),("rain",1),("rain",2),("lowlight",1),("lowlight",2)}
    if len(grouped) != expected_sources or any(len(g)!=7 or {(r["condition"],r["severity"]) for r in g}!=expected_pairs for g in grouped.values()):
        errors.add("source_seven_view_pairing")
    if len({key(r["output_image"]) for r in rows}) != len(rows):
        errors.add("duplicate_output_image")

    def check_file(item):
        path, expected = item
        issues=[]
        if not Path(path).is_file():
            return {"path":path,"issues":["missing_file"]}
        if digest(path) != expected:
            issues.append("file_hash_mismatch")
        if path in image_paths:
            h=image_header(path)
            if (h.get("height"),h.get("width")) != tuple(expected_shape):
                issues.append("header_geometry_mismatch")
            if path in weather_paths and (h.get("format"),h.get("depth"),h.get("color")) != ("PNG",8,2):
                issues.append("weather_not_rgb8_png")
        return {"path":path,"issues":issues} if issues else None
    file_results = list(ThreadPoolExecutor(max_workers=4).map(check_file,expected_files.items()))
    for result in file_results:
        if result:
            details.append(result)
            errors.update(result["issues"])
    if len(expected_files) != expected_sources*14:
        errors.add("unique_file_count")
    annotation_counts=Counter()
    source_unchanged=True
    for s in sources:
        path=Path(s["source_label"])
        raw=path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=s["label_sha256"]:
            source_unchanged=False
        actual=Counter()
        for line in raw.decode("utf-8-sig").splitlines():
            if line.strip():
                values=list(map(float,line.split()))
                if len(values)!=5 or values[0]!=int(values[0]) or int(values[0]) not in NAMES:
                    errors.add("invalid_source_target")
                else:
                    actual[int(values[0])]+=1
        if dict(actual)!={int(k):v for k,v in s["source_class_counts"].items()}:
            errors.add("source_class_counts")
        annotation_counts.update(actual)

    groups={"primary":[r for r in rows if r["condition"]!="clear"],
            "clear":[r for r in rows if r["condition"]=="clear"],
            **{c:[r for r in rows if r["condition"]==c] for c in ("fog","rain","lowlight")},
            "all":rows}
    for group, selected in groups.items():
        path=Path(summary["lists"][group])
        if not path.is_file() or digest(path)!=summary["list_sha256"][group]:
            errors.add("list_hash_or_existence")
            continue
        listed=path.read_text(encoding="utf8").splitlines()
        if list(map(key,listed)) != [key(r["output_image"]) for r in selected]:
            errors.add("list_membership")
        cfg_path=data_dir/"configs"/f"test_{group}.yaml"
        cfg=yaml.safe_load(cfg_path.read_text(encoding="utf8"))
        if digest(cfg_path)!=summary["config_sha256"][group]:
            errors.add("config_hash")
        if cfg.get("nc")!=7 or cfg.get("names")!=NAMES or key(cfg["test"])!=key(path):
            errors.add("config_classes_or_test_list")
        if key(cfg["train"])!=key(dev_manifest.parent/"train_sources.txt") or key(cfg["val"])!=key(dev_manifest.parent/"val_selection.txt"):
            errors.add("config_development_refs")
    expected_summary_counts=dict(test_sources=expected_sources,test_clear=expected_sources,
        test_weather=expected_sources*6,test_total=expected_sources*7,test_all=expected_sources*7,
        fog=expected_sources*2,rain=expected_sources*2,lowlight=expected_sources*2)
    if summary.get("counts")!=expected_summary_counts:
        errors.add("summary_counts")
    return dict(status="passed" if not errors else "failed",errors=sorted(errors),details=details,
                data_dir=str(data_dir),manifest_entries=len(rows),source_count=len(grouped),
                unique_files_checked=len(expected_files),image_files_checked=len(image_paths),
                original_source_label_files_checked=len(sources),generated_weather_pngs=len(weather_paths),
                counts={f"{c}/s{s}":n for (c,s),n in sorted(counts.items())},
                raw_source_class_counts=dict(annotation_counts),all_source_bytes_match_snapshot=not any(
                    issue and "file_hash_mismatch" in issue["issues"] for issue in file_results),
                copied_gt_hashes_verified=True,seed_namespace=NAMESPACE,renderer_version=VERSION,
                renderer_sha256=RENDERER_SHA,images_decoded=0,model_metrics_evaluated=False,predictions_read=False,
                development_identity_and_hash_overlap=False if "development_source_overlap" not in errors else True,
                severe_prepared=False,manifest_sha256=digest(data_dir/"manifest.jsonl"),
                auditor_sha256=digest(__file__),elapsed_seconds=time.monotonic()-started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("D:/Users/86186/ResearchData/SVRDD-weather-online-v2-test-r1"))
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    report=audit(args.data_dir)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    raise SystemExit(report["status"]!="passed")


if __name__=="__main__":
    main()

