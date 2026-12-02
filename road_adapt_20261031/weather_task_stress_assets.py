"""Prepare or inspect a separate r1 S3 test packet, with no model inference."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import yaml

from weather_task_assets import CLASS_NAMES, RENDERER, RENDERER_VERSION, ROOT, file_sha256

CONDITIONS = ('fog', 'rain', 'lowlight')
GROUPS = ('severe', *CONDITIONS)
SEED_NAMESPACE = 'weather-task-v2-s3-holdout-r1'
SEED = 20261126
PROFILE = 'weather_task_v2_s3_stress_r1'
RENDERER_SHA256 = 'ee606fb44e3d82b8edf6e6ececec3ce8fd64abecd95fe6e9492ed44b84c99444'
MAIN_VARIANTS = {('clear', 0), *((condition, severity) for condition in CONDITIONS for severity in (1, 2))}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')


def _json(raw):
    return json.loads(raw.decode('utf-8-sig'))


def _rows(raw):
    return [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]


def _bound_bytes(path, digest):
    raw = path.read_bytes()
    _require(_digest(raw) == digest, f'SHA256 mismatch: {path}')
    return raw


def _stable_seed(source_id, condition):
    key = f'{SEED_NAMESPACE}|{RENDERER_VERSION}|{SEED}|{source_id}|{condition}|3'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')


def _is_digest(digest):
    return isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None


def _source_fields(row):
    return tuple(row[key] for key in ('source_image', 'source_label', 'source_sha256', 'label_sha256', 'width', 'height'))


def _main_test(main_test_root, expected_sources):
    root = Path(main_test_root).resolve()
    path = root / 'preparation_summary.json'
    summary_raw = path.read_bytes()
    summary = _json(summary_raw)
    _require(summary.get('status') == 'completed' and summary.get('no_severe') is True
             and not (root/'failure.json').exists(), 'Main test must be the completed S1/S2 packet')
    _require(summary.get('renderer_version') == RENDERER_VERSION
             and summary.get('renderer_sha256') == RENDERER_SHA256
             and file_sha256(RENDERER) == RENDERER_SHA256, 'Main test renderer identity differs')
    manifest_raw = _bound_bytes(root/'manifest.jsonl', summary['manifest_sha256'])
    snapshot_raw = _bound_bytes(root/'source_snapshot.json', summary['source_snapshot_sha256'])
    _bound_bytes(root/'generation_lock.json', summary['generation_lock_sha256'])
    _require(summary.get('counts', {}).get('test_sources') == expected_sources,
             f'Main test must contain {expected_sources} sources')
    expected_shape = tuple(summary['expected_shape'])
    _require(len(expected_shape) == 2 and all(type(n) is int and n > 0 for n in expected_shape),
             'Main test source shape is invalid')

    groups = defaultdict(dict)
    for row in _rows(manifest_raw):
        source_id = row['original_id']
        variant = row['condition'], row['severity']
        _require(isinstance(source_id, str) and re.fullmatch(r'[A-Za-z0-9_-]+', source_id)
                 and row['split'] == 'test' and variant in MAIN_VARIANTS
                 and row.get('renderer_version') == RENDERER_VERSION
                 and (row['height'], row['width']) == expected_shape,
                 'Unexpected main test source, split, geometry, or variant')
        _require(variant not in groups[source_id], 'Duplicate main test source variant')
        groups[source_id][variant] = row

    source_test = Path(summary['source_test']).resolve()
    _require(source_test.name.lower() == 'test', 'Original test paths must belong to the test split')
    _require(len(groups) == expected_sources, 'Main test source coverage differs')
    sources = {}
    for source_id, group in sorted(groups.items()):
        _require(set(group) == MAIN_VARIANTS, f'Incomplete main test variants for {source_id}')
        original = group['clear', 0]
        image, label = Path(original['source_image']), Path(original['source_label'])
        _require(image.parent == source_test/'images' and image.stem == source_id
                 and label == source_test/'labels'/f'{source_id}.txt'
                 and image.resolve() == image and label.resolve() == label
                 and image.is_file() and label.is_file(), f'Missing or redirected test source: {source_id}')
        _require(original['output_image'] == str(image) and original['output_label'] == str(label)
                 and original['output_sha256'] == original['source_sha256']
                 and all(_is_digest(original[k]) for k in ('source_sha256','label_sha256')),
                 f'Original test source digest binding differs: {source_id}')
        _require(all(_source_fields(row) == _source_fields(original) for row in group.values()),
                 f'Inconsistent original path or SHA256 across main variants: {source_id}')
        sources[source_id] = original

    snapshot = _json(snapshot_raw)
    snapshot_ids = [row['original_id'] for row in snapshot]
    _require(len(snapshot_ids) == len(sources) and set(snapshot_ids) == set(sources),
             'Main test source snapshot coverage differs')
    for row in snapshot:
        original = sources[row['original_id']]
        _require(all(row[key] == original[key] for key in ('source_image','source_label','source_sha256','label_sha256')),
                 'Main test source snapshot path or SHA256 differs')
    return root, summary, _digest(summary_raw), sources


def _development(dev_manifest, expected_digest, sources):
    manifest = Path(dev_manifest).resolve()
    raw = manifest.read_bytes()
    actual = _digest(raw)
    if actual != expected_digest:
        derived = _json((manifest.parent/'preparation_summary.json').read_bytes())
        _require(derived.get('status') == 'completed'
                 and derived.get('manifest_sha256') == actual
                 and derived.get('source_manifest_sha256') == expected_digest
                 and derived.get('renderer_sha256') == RENDERER_SHA256,
                 'Development manifest provenance SHA256 differs from main test')
    development_splits = set()
    test_hashes = {row['source_sha256'] for row in sources.values()}
    protected = {manifest.parent}
    for row in _rows(raw):
        split, source_id, digest = row['split'], row['original_id'], row['source_sha256']
        _require(split in ('train','valid') and _is_digest(digest), 'Development manifest is not train/valid only')
        _require(source_id not in sources and digest not in test_hashes, 'Development and test sources overlap')
        development_splits.add(split)
        for key in ('source_image','output_image'):
            if key in row:
                path = Path(row[key])
                if not path.is_absolute():
                    path = manifest.parent/path
                # Source paths have split/images/name. Protect the dataset root.
                protected.add(path.parent.parent.parent)
    _require(development_splits == {'train','valid'}, 'Development manifest lacks a registered split')
    return manifest, actual, protected


def _calibration(raw):
    receipt = _json(raw)
    _require(isinstance(receipt, dict) and receipt.get('status') == 'accepted'
             and receipt.get('source_split') == 'train' and receipt.get('input_size') == 640
             and receipt.get('renderer_sha256') == RENDERER_SHA256
             and isinstance(receipt.get('approved_conditions'), list)
             and sorted(receipt['approved_conditions']) == sorted(CONDITIONS),
             'S3 generation requires accepted 640px train-only calibration for fog, rain, and lowlight')
    return receipt


def _inputs(main_test_root, dev_manifest, output, calibration_receipt, expected_sources, expected_shape):
    main, main_summary, main_summary_sha, sources = _main_test(main_test_root, expected_sources)
    _require(tuple(main_summary['expected_shape']) == expected_shape, 'Original test source shape differs')
    dev, dev_sha, protected = _development(dev_manifest, main_summary['dev_manifest_sha256'], sources)
    destination = Path(output).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing existing S3 destination: {destination}')
    protected.update((ROOT.parent, main, Path(main_summary['source_test']).resolve().parent,
                      Path(main_summary['dev_manifest']).resolve().parent))
    relocation = main_summary.get('relocation')
    if relocation:
        protected.add(Path(relocation['source_packet']).resolve())
    receipt = Path(calibration_receipt).resolve() if calibration_receipt else None
    if receipt:
        protected.add(receipt)
    _require(not any(destination.is_relative_to(path) or path.is_relative_to(destination)
                     for path in protected), 'S3 output overlaps a protected input or code directory')
    receipt_raw = receipt.read_bytes() if receipt else None
    if receipt_raw is not None:
        _calibration(receipt_raw)
    return main, main_summary, main_summary_sha, sources, dev, dev_sha, destination, receipt_raw


def _grouped(rows):
    return {'severe': rows, **{name: [row for row in rows if row['condition'] == name] for name in CONDITIONS}}


def _counts(source_count):
    return {'severe': source_count*3, **dict.fromkeys(CONDITIONS, source_count)}


def preview_stress_packet(main_test_root, dev_manifest, output, calibration_receipt=None,
                          *, expected_sources=1000, expected_shape=(1024,1024)):
    """Validate identity, metadata and destinations. Never open an image or label."""
    main, summary, summary_sha, sources, dev, dev_sha, destination, receipt = _inputs(
        main_test_root, dev_manifest, output, calibration_receipt, expected_sources, expected_shape)
    return dict(status='preview_only', profile=PROFILE, output=str(destination), source_count=len(sources),
                counts=_counts(len(sources)), main_test_root=str(main),
                main_manifest_sha256=summary['manifest_sha256'], main_summary_sha256=summary_sha,
                dev_manifest=str(dev), dev_manifest_sha256=dev_sha, renderer_sha256=RENDERER_SHA256,
                generation_authorized=receipt is not None, test_pixels_read=False, model_metrics_evaluated=False)


def _render_rows(sources, staging, destination, expected_shape):
    # Import image dependencies only after the explicit generation gate.
    import cv2
    import numpy as np
    from scripts.prepare_weather_online_test import label_counts
    from weather_online_render import PARAMETER_RANGES, render_weather

    rows = []
    for index, (source_id, row) in enumerate(sources.items(), 1):
        raw = _bound_bytes(Path(row['source_image']), row['source_sha256'])
        label = _bound_bytes(Path(row['source_label']), row['label_sha256'])
        counts = label_counts(label)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        _require(image is not None and image.shape == (*expected_shape, 3) and image.dtype == np.uint8,
                 'Input is not the recorded RGB8 geometry')
        original = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        for condition in CONDITIONS:
            seed = _stable_seed(source_id, condition)
            transformed, params = render_weather(original, condition, 3, seed)
            _require(transformed.shape == original.shape and transformed.dtype == np.uint8
                     and params.get('renderer_version') == RENDERER_VERSION
                     and params.get('condition') == condition and params.get('severity') == 3
                     and params.get('seed') == seed and params.get('geometry_preserved') is True
                     and params.get('configured_range') == PARAMETER_RANGES[condition][3],
                     'Renderer changed the locked S3 geometry or provenance')
            ok, encoded = cv2.imencode('.png', cv2.cvtColor(transformed, cv2.COLOR_RGB2BGR),
                                      [cv2.IMWRITE_PNG_COMPRESSION, 1])
            _require(ok, 'Lossless PNG encoding failed')
            stem = f'{source_id}__{condition}_s3'
            image_rel, label_rel = Path('test/images')/f'{stem}.png', Path('test/labels')/f'{stem}.txt'
            data = encoded.tobytes()
            (staging/image_rel).write_bytes(data)
            (staging/label_rel).write_bytes(label)
            rows.append(dict(row, condition=condition, severity=3, seed=seed, parameters=params,
                             source_class_counts=counts, output_image=str(destination/image_rel),
                             output_label=str(destination/label_rel), output_sha256=_digest(data)))
        if index % 100 == 0 or index == len(sources):
            print(f'S3 generation: {index}/{len(sources)} source images', flush=True)
    return rows, {'opencv': cv2.__version__, 'numpy': np.__version__}


def _write_entries(staging, destination, rows, main, main_summary):
    manifest = b''.join(map(_json_bytes, rows))
    (staging/'manifest.jsonl').write_bytes(manifest)
    configs = staging/'configs'
    configs.mkdir()
    primary = _bound_bytes(main/'configs/test_primary.yaml', main_summary['config_sha256']['primary'])
    main_config = yaml.safe_load(primary.decode('utf-8-sig'))
    files = {'manifest.jsonl': _digest(manifest)}
    for group, selected in _grouped(rows).items():
        list_name = f'test_{group}.txt'
        listed = ''.join(row['output_image']+'\n' for row in selected).encode('utf-8')
        (staging/list_name).write_bytes(listed)
        config = dict(path=str(destination), train=main_config['train'], val=main_config['val'],
                      test=str(destination/list_name), nc=7, names=list(CLASS_NAMES))
        config_name = f'configs/test_{group}.yaml'
        config_raw = yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode('utf-8')
        (staging/config_name).write_bytes(config_raw)
        files.update({list_name: _digest(listed), config_name: _digest(config_raw)})
    return files


def prepare_stress_packet(main_test_root, dev_manifest, output, calibration_receipt,
                          *, expected_sources=1000, expected_shape=(1024,1024)):
    """Generate S3 images only after a completed train-only calibration receipt."""
    _require(calibration_receipt is not None, 'S3 generation requires a calibration receipt')
    main, main_summary, main_summary_sha, sources, dev, dev_sha, destination, receipt = _inputs(
        main_test_root, dev_manifest, output, calibration_receipt, expected_sources, expected_shape)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.weather-s3-building-', dir=destination.parent)).resolve()
    _require(staging.parent == destination.parent, 'Temporary S3 directory escaped the output parent')
    try:
        (staging/'test/images').mkdir(parents=True)
        (staging/'test/labels').mkdir()
        rows, software = _render_rows(sources, staging, destination, expected_shape)
        for row in sources.values():
            _require(file_sha256(Path(row['source_image'])) == row['source_sha256']
                     and file_sha256(Path(row['source_label'])) == row['label_sha256'],
                     'Source SHA256 changed during S3 generation')
        _require(file_sha256(main/'preparation_summary.json') == main_summary_sha
                 and file_sha256(main/'manifest.jsonl') == main_summary['manifest_sha256']
                 and file_sha256(dev) == dev_sha and file_sha256(RENDERER) == RENDERER_SHA256
                 and _digest(Path(calibration_receipt).read_bytes()) == _digest(receipt),
                 'Frozen metadata or calibration SHA256 changed during S3 generation')
        files = _write_entries(staging, destination, rows, main, main_summary)
        (staging/'calibration_receipt.json').write_bytes(receipt)
        files['calibration_receipt.json'] = _digest(receipt)
        summary = dict(status='completed', profile=PROFILE, renderer_version=RENDERER_VERSION,
                       renderer_sha256=RENDERER_SHA256, seed=SEED, seed_namespace=SEED_NAMESPACE,
                       main_test_root=str(main), main_manifest_sha256=main_summary['manifest_sha256'],
                       main_summary_sha256=main_summary_sha, dev_manifest=str(dev), dev_manifest_sha256=dev_sha,
                       counts=_counts(len(sources)), source_count=len(sources), files_sha256=files,
                       manifest_sha256=files['manifest.jsonl'],
                       expected_shape=list(expected_shape), software=software,
                       builder_sha256=file_sha256(Path(__file__)),
                       severity=3, model_metrics_evaluated=False, selection_uses_stress=False)
        (staging/'preparation_summary.json').write_bytes(_json_bytes(summary))
        if destination.exists():
            raise FileExistsError(f'S3 destination was created during generation: {destination}')
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return load_stress_packet(destination, main, expected_sources=expected_sources)


def _load_metadata(root, summary, groups):
    hashes = summary['files_sha256']
    expected = {'manifest.jsonl','calibration_receipt.json',
                *(f'test_{group}.txt' for group in GROUPS), *(f'configs/test_{group}.yaml' for group in GROUPS)}
    _require(set(hashes) == expected, 'S3 packet metadata coverage differs')
    _calibration(_bound_bytes(root/'calibration_receipt.json', hashes['calibration_receipt.json']))
    data_configs = {}
    for name, rows in groups.items():
        listed = root/f'test_{name}.txt'
        raw = _bound_bytes(listed, hashes[listed.name])
        _require(raw.decode('utf-8').splitlines() == [row['output_image'] for row in rows],
                 f'S3 ordered list differs from manifest: {name}')
        path = root/f'configs/test_{name}.yaml'
        code = _bound_bytes(path, hashes[path.relative_to(root).as_posix()])
        data = yaml.safe_load(code.decode('utf-8'))
        _require(data['nc'] == 7 and data['names'] == list(CLASS_NAMES)
                 and Path(data['path']) == root and Path(data['test']) == listed,
                 f'S3 dataset config differs from manifest: {name}')
        data_configs[name] = path
    return data_configs


def load_stress_packet(root, main_test_root, *, expected_sources=1000, verify_payloads=False):
    """Return verified S3-only rows. Pixel-byte hashing requires explicit opt-in."""
    root = Path(root).resolve()
    main, main_summary, main_summary_sha, sources = _main_test(main_test_root, expected_sources)
    summary = _json((root/'preparation_summary.json').read_bytes())
    _require(summary.get('status') == 'completed' and summary.get('profile') == PROFILE
             and summary.get('renderer_sha256') == RENDERER_SHA256 and summary.get('renderer_version') == RENDERER_VERSION
             and summary.get('main_test_root') == str(main) and summary.get('main_summary_sha256') == main_summary_sha
             and summary.get('main_manifest_sha256') == main_summary['manifest_sha256']
             and summary.get('source_count') == expected_sources and summary.get('counts') == _counts(expected_sources)
             and summary.get('expected_shape') == main_summary['expected_shape']
             and summary.get('seed') == SEED and summary.get('seed_namespace') == SEED_NAMESPACE
             and summary.get('model_metrics_evaluated') is False and summary.get('selection_uses_stress') is False,
             'S3 preparation summary does not match the frozen main test SHA256 and policy')
    manifest = root/'manifest.jsonl'
    _require(summary.get('manifest_sha256') == summary['files_sha256']['manifest.jsonl'],
             'S3 manifest SHA256 summary differs')
    rows = _rows(_bound_bytes(manifest, summary['manifest_sha256']))
    found = set()
    for row in rows:
        source_id, condition = row['original_id'], row['condition']
        _require(source_id in sources and condition in CONDITIONS and row['severity'] == 3 and row['split'] == 'test'
                 and (source_id, condition) not in found and _source_fields(row) == _source_fields(sources[source_id])
                 and row['renderer_version'] == RENDERER_VERSION and row['seed'] == _stable_seed(source_id, condition),
                 'S3 manifest source, seed, pairing, condition, or severity differs')
        params = row['parameters']
        _require(params.get('renderer_version') == RENDERER_VERSION and params.get('seed') == row['seed']
                 and params.get('severity') == 3 and params.get('condition') == condition
                 and params.get('geometry_preserved') is True,
                 'S3 manifest render provenance differs')
        stem = f'{source_id}__{condition}_s3'
        image, label = root/'test/images'/f'{stem}.png', root/'test/labels'/f'{stem}.txt'
        _require(Path(row['output_image']) == image and image.resolve() == image and image.is_file()
                 and Path(row['output_label']) == label and label.resolve() == label and label.is_file()
                 and _is_digest(row['output_sha256']), 'Missing or redirected S3 image/label')
        if verify_payloads:
            _require(file_sha256(image) == row['output_sha256'] and file_sha256(label) == row['label_sha256'],
                     f'S3 output SHA256 mismatch: {stem}')
        found.add((source_id, condition))
    _require(found == {(source_id, condition) for source_id in sources for condition in CONDITIONS},
             'S3 source coverage is incomplete')
    groups = _grouped(rows)
    return dict(manifest=manifest, rows=rows, groups=groups, summary=summary,
                data_configs=_load_metadata(root, summary, groups))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main-test-root', type=Path, required=True)
    parser.add_argument('--dev-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--calibration-receipt', type=Path)
    parser.add_argument('--generate', action='store_true', help='Explicitly render the held-out S3 packet')
    args = parser.parse_args(argv)
    try:
        if args.generate:
            result = prepare_stress_packet(args.main_test_root, args.dev_manifest, args.output,
                                           args.calibration_receipt)['summary']
        else:
            result = preview_stress_packet(args.main_test_root, args.dev_manifest, args.output,
                                           args.calibration_receipt)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
