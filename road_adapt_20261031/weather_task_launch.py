"""Prepare/check weather_task_v2; only --train starts its 300-epoch experiment."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import sys
import tempfile
import time

import yaml

from weather_task_protocol import (PATH_FIELDS, build_task_protocol,
                                   validate_task_config, RENDERER_VERSION)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / 'configs/chapter4/weather_task_baseline.local.yaml'


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def rebase_prepared_metadata(research_data_root, cache_root, *,
                            packet_name='SVRDD-weather-online-v2-dev-20261126'):
    """Relocate copied development metadata without touching source metadata/pixels.

    The server must retain the packet and SVRDD-official-split sibling directory
    names under research_data_root. This is an explicit preparation action,
    separate from read-only --check-only and from starting an experiment.
    """
    if packet_name != 'SVRDD-weather-online-v2-dev-20261126':
        raise ValueError('Unregistered prepared packet name')
    root, cache = Path(research_data_root).resolve(), Path(cache_root).resolve()
    packet = root / packet_name
    protected = (packet, root / 'SVRDD-official-split', root / 'SVRDD-weather-online-v2-test-r1')
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in protected):
        raise ValueError('Metadata cache must not overlap original packets or source data')
    source_manifest = packet / 'manifest.jsonl'
    source_hash = file_sha256(source_manifest)
    summary = json.loads((packet / 'preparation_summary.json').read_text(encoding='utf-8-sig'))
    if summary.get('status') != 'completed' or summary.get('manifest_sha256') != source_hash:
        raise ValueError('Original preparation manifest identity is invalid')
    if (summary.get('renderer_version') != RENDERER_VERSION
            or summary.get('renderer_sha256') != file_sha256(ROOT / 'weather_online_render.py')):
        raise ValueError('Prepared packet renderer identity differs from the registered renderer')
    source_data = packet / 'dataset.yaml'
    data = yaml.safe_load(source_data.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or 'test' in data:
        raise ValueError('Expected development-only dataset YAML')

    relocated_paths = {}

    def relocate(value):
        if not isinstance(value, str) or not value:
            raise ValueError('Invalid metadata path')
        if value in relocated_paths:
            return relocated_paths[value]
        pure = PureWindowsPath(value) if ('\\' in value or (len(value) > 1 and value[1] == ':')) else PurePosixPath(value)
        if '..' in pure.parts:
            raise ValueError('Path traversal in source metadata')
        anchors = [i for i, part in enumerate(pure.parts) if part in (packet_name, 'SVRDD-official-split')]
        if len(anchors) != 1:
            raise ValueError('Unrecognized source root in metadata path: ' + value)
        target = root.joinpath(*pure.parts[anchors[0]:]).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Relocated path escapes ResearchData root')
        if not target.is_file():
            raise FileNotFoundError(target)
        relocated_paths[value] = str(target)
        return relocated_paths[value]

    rows = []
    for line in source_manifest.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ('source_image', 'source_label', 'output_image', 'output_label'):
            row[key] = relocate(row[key])
        rows.append(row)
    if not rows:
        raise ValueError('Empty prepared source manifest')
    manifest_bytes = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False) + '\n'
                             for row in rows).encode('utf-8')
    listing_bytes = {}
    for key in ('train', 'val'):
        value = data.get(key)
        if not isinstance(value, str):
            raise ValueError('Preparation requires one train and one validation list')
        # Portable packet metadata uses only the local list basename here.
        listing = packet / PureWindowsPath(value).name
        if listing.suffix != '.txt' or listing.parent != packet:
            raise ValueError('Expected a packet-local text list')
        paths = [relocate(line.strip()) for line in listing.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        listing_bytes[listing.name] = ('\n'.join(paths) + '\n').encode('utf-8')
    if 'train_sources.txt' not in listing_bytes:
        raise ValueError('Expected the frozen train_sources.txt list')
    identity = hashlib.sha256()
    for item in (str(root).encode(), source_data.read_bytes(),
                 (packet / 'preparation_summary.json').read_bytes(), manifest_bytes,
                 *listing_bytes.values()):
        identity.update(len(item).to_bytes(8, 'big')); identity.update(item)
    metadata = cache / ('weather-task-v2-' + identity.hexdigest()[:20])
    data['path'] = str(packet)
    for key in ('train', 'val'):
        data[key] = str(metadata / PureWindowsPath(data[key]).name)
    summary.update(manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        source_manifest_sha256=source_hash,
        relocation=dict(version=1, source_manifest=str(source_manifest),
            source_dataset_sha256=file_sha256(source_data), research_data_root=str(root),
            source_manifest_sha256=source_hash,
            scope='metadata path rewrite only; source images, labels and metadata unchanged'))
    payloads = dict(listing_bytes)
    payloads.update({'manifest.jsonl': manifest_bytes,
        'dataset.yaml': yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode('utf-8'),
        'preparation_summary.json': (json.dumps(summary, indent=2, ensure_ascii=False) + '\n').encode('utf-8')})
    reused = metadata.exists()
    if reused:
        if (not metadata.is_dir() or {p.name for p in metadata.iterdir()} != set(payloads)
                or any((metadata / name).read_bytes() != content for name, content in payloads.items())):
            raise ValueError('Existing derived metadata cache changed; refusing to overwrite it')
    else:
        cache.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.weather-task-', dir=cache)).resolve()
        if not temporary.is_relative_to(cache):
            raise ValueError('Temporary metadata directory escaped cache root')
        try:
            for name, content in payloads.items():
                (temporary / name).write_bytes(content)
            os.replace(temporary, metadata)
        finally:
            # Only files created in this verified temporary directory are removed.
            for name in payloads:
                candidate = temporary / name
                if candidate.is_file():
                    candidate.unlink()
            if temporary.exists():
                temporary.rmdir()
    return dict(data=str(metadata / 'dataset.yaml'), manifest=str(metadata / 'manifest.jsonl'),
        train_list=str(metadata / 'train_sources.txt'), metadata_dir=str(metadata),
        preparation_summary=str(metadata / 'preparation_summary.json'),
        source_manifest_sha256=source_hash, derived_manifest_sha256=summary['manifest_sha256'],
        cache_reused=reused, training_started=False)


TEST_GROUPS = ('primary', 'clear', 'fog', 'rain', 'lowlight', 'all')


def rebase_prepared_test_metadata(research_data_root, cache_root, *,
                                 packet_name='SVRDD-weather-online-v2-test-r1'):
    """Publish portable r1 test metadata, preserving all original data bytes.

    This reads metadata and checks that referenced files exist. It never opens
    an image or label, imports a decoder, or performs test model inference.
    The completed summary is rebound to the derived manifest, lists, YAMLs,
    generation lock and source snapshot; original hashes remain in provenance.
    """
    if packet_name != 'SVRDD-weather-online-v2-test-r1':
        raise ValueError('Unregistered prepared test packet name')
    root, cache = Path(research_data_root).resolve(), Path(cache_root).resolve()
    packet = root / packet_name
    dev_name = 'SVRDD-weather-online-v2-dev-20261126'
    protected = (packet, root / dev_name, root / 'SVRDD-official-split')
    if any(cache.is_relative_to(p) or p.is_relative_to(cache) for p in protected):
        raise ValueError('Metadata cache must not overlap original packets or source data')
    if (packet / 'failure.json').exists():
        raise ValueError('Failed prepared test packet')

    def encoded(value):
        return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                           indent=2, allow_nan=False) + '\n').encode('utf-8')

    relocated_paths = {}

    def relocate(value, *, directory=False):
        if not isinstance(value, str) or not value:
            raise ValueError('Invalid metadata path')
        key = (value, directory)
        if key in relocated_paths:
            return relocated_paths[key]
        pure = PureWindowsPath(value) if ('\\' in value or (len(value) > 1 and value[1] == ':')) else PurePosixPath(value)
        if '..' in pure.parts:
            raise ValueError('Path traversal in source metadata')
        anchors = [i for i, part in enumerate(pure.parts)
                   if part in (packet_name, dev_name, 'SVRDD-official-split')]
        if len(anchors) != 1:
            raise ValueError('Unrecognized source root in metadata path: ' + value)
        target = root.joinpath(*pure.parts[anchors[0]:]).resolve()
        if not target.is_relative_to(root):
            raise ValueError('Relocated path escapes ResearchData root')
        if not (target.is_dir() if directory else target.is_file()):
            raise FileNotFoundError(target)
        relocated_paths[key] = str(target)
        return relocated_paths[key]

    # Capture original metadata bytes once, and validate every source binding
    # before creating either derived packet. Generation lock's building status
    # is an historical record; the completed preparation summary is authoritative.
    source_payloads = {}

    def read(name):
        raw = (packet / name).read_bytes()
        source_payloads[name] = raw
        return raw

    summary = json.loads(read('preparation_summary.json').decode('utf-8-sig'))
    if (summary.get('status') != 'completed' or summary.get('no_severe') is not True
            or summary.get('renderer_version') != RENDERER_VERSION
            or summary.get('renderer_sha256') != file_sha256(ROOT / 'weather_online_render.py')):
        raise ValueError('Original test preparation or renderer identity is invalid')
    for name, field in (('manifest.jsonl', 'manifest_sha256'),
                        ('source_snapshot.json', 'source_snapshot_sha256'),
                        ('generation_lock.json', 'generation_lock_sha256')):
        if hashlib.sha256(read(name)).hexdigest() != summary.get(field):
            raise ValueError('Original test metadata SHA256 mismatch: ' + name)
    if any(set(summary.get(field, {})) != set(TEST_GROUPS)
           for field in ('lists', 'list_sha256', 'config_sha256')):
        raise ValueError('Expected exactly the six registered r1 test groups; no severe group')
    lock = json.loads(source_payloads['generation_lock.json'].decode('utf-8-sig'))
    if any(lock.get(key) != summary.get(key) for key in
           ('renderer_version', 'renderer_sha256', 'dev_manifest', 'dev_manifest_sha256',
            'seed', 'seed_namespace', 'builder_sha256', 'no_severe')):
        raise ValueError('Original test generation provenance differs from summary')
    source_test = relocate(summary['source_test'], directory=True)
    dev_manifest = relocate(summary['dev_manifest'])
    if file_sha256(dev_manifest) != summary.get('dev_manifest_sha256'):
        raise ValueError('Original development manifest SHA256 differs from test provenance')
    rows = [json.loads(line) for line in source_payloads['manifest.jsonl'].decode('utf-8-sig').splitlines()
            if line.strip()]
    if not rows or any(row.get('split') != 'test' for row in rows):
        raise ValueError('Expected a nonempty test-only manifest')
    for row in rows:
        for field in ('source_image', 'source_label', 'output_image', 'output_label'):
            row[field] = relocate(row[field])
    snapshot = json.loads(source_payloads['source_snapshot.json'].decode('utf-8-sig'))
    if not isinstance(snapshot, list) or not snapshot:
        raise ValueError('Invalid test source snapshot')
    for row in snapshot:
        for field in ('source_image', 'source_label'):
            row[field] = relocate(row[field])
    listing_bytes, configs, listing_names = {}, {}, {}
    for group in TEST_GROUPS:
        source_listing = Path(relocate(summary['lists'][group]))
        if source_listing.parent != packet or source_listing.suffix != '.txt':
            raise ValueError('Expected a packet-local test text list')
        raw = read(source_listing.name)
        if hashlib.sha256(raw).hexdigest() != summary['list_sha256'][group]:
            raise ValueError('Original test list SHA256 mismatch: ' + group)
        paths = [relocate(line.strip()) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
        expected = [row['output_image'] for row in rows if group == 'all'
                    or (group == 'primary' and row['condition'] != 'clear') or row['condition'] == group]
        if not paths or paths != expected:
            raise ValueError('Ordered test list differs from manifest: ' + group)
        listing_bytes[source_listing.name] = ('\n'.join(paths) + '\n').encode('utf-8')
        listing_names[group] = source_listing.name
        config_name = 'configs/test_' + group + '.yaml'
        raw = read(config_name)
        if hashlib.sha256(raw).hexdigest() != summary['config_sha256'][group]:
            raise ValueError('Original test YAML SHA256 mismatch: ' + group)
        data = yaml.safe_load(raw.decode('utf-8-sig'))
        if (not isinstance(data, dict) or relocate(data.get('path'), directory=True) != str(packet)
                or relocate(data.get('test')) != str(source_listing)):
            raise ValueError('Original test YAML/list binding differs: ' + group)
        for field, name in (('train', 'train_sources.txt'), ('val', 'val_selection.txt')):
            if Path(relocate(data.get(field))) != root / dev_name / name:
                raise ValueError('Original test YAML development binding differs: ' + group)
        configs[group] = data

    # Reuse the same derived dev lists as the training configs, so every YAML
    # field remains portable even if a consumer inspects its train/val entries.
    dev = rebase_prepared_metadata(root, cache)
    dev_data = yaml.safe_load(Path(dev['data']).read_text(encoding='utf-8-sig'))
    identity = hashlib.sha256()
    for name, raw in [('research_data_root', str(root).encode()), ('cache_root', str(cache).encode()),
                      ('derived_dev_dataset', Path(dev['data']).read_bytes()), *sorted(source_payloads.items())]:
        for part in (name.encode(), raw):
            identity.update(len(part).to_bytes(8, 'big')); identity.update(part)
    metadata = cache / ('weather-task-v2-test-' + identity.hexdigest()[:20])
    payloads = dict(listing_bytes)
    payloads['manifest.jsonl'] = ''.join(json.dumps(row, sort_keys=True, ensure_ascii=False,
        allow_nan=False) + '\n' for row in rows).encode('utf-8')
    payloads['source_snapshot.json'] = encoded(snapshot)
    lock['dev_manifest'] = dev_manifest
    payloads['generation_lock.json'] = encoded(lock)
    summary.update(source_test=source_test, dev_manifest=dev_manifest,
        manifest_sha256=hashlib.sha256(payloads['manifest.jsonl']).hexdigest(),
        source_snapshot_sha256=hashlib.sha256(payloads['source_snapshot.json']).hexdigest(),
        generation_lock_sha256=hashlib.sha256(payloads['generation_lock.json']).hexdigest(),
        source_manifest_sha256=hashlib.sha256(source_payloads['manifest.jsonl']).hexdigest(),
        lists={}, list_sha256={}, config_sha256={})
    result_configs = {}
    for group, data in configs.items():
        listing_name = listing_names[group]
        listing = str(metadata / listing_name)
        data.update(path=str(packet), train=dev_data['train'], val=dev_data['val'], test=listing)
        name = 'configs/test_' + group + '.yaml'
        payloads[name] = yaml.safe_dump(data, sort_keys=False, allow_unicode=True).encode('utf-8')
        summary['lists'][group] = listing
        summary['list_sha256'][group] = hashlib.sha256(payloads[listing_name]).hexdigest()
        summary['config_sha256'][group] = hashlib.sha256(payloads[name]).hexdigest()
        result_configs[group] = str(metadata / name)
    summary['relocation'] = dict(version=1, research_data_root=str(root),
        source_packet=str(packet), source_files_sha256={name: hashlib.sha256(raw).hexdigest()
            for name, raw in sorted(source_payloads.items())},
        derived_dev_metadata_dir=dev['metadata_dir'], test_pixels_decoded=False,
        test_model_inference=False,
        scope='metadata path rewrite only; source images, labels and metadata unchanged')
    payloads['preparation_summary.json'] = encoded(summary)
    reused = metadata.exists()
    if reused:
        actual = {p.relative_to(metadata).as_posix() for p in metadata.rglob('*') if p.is_file()}
        if (not metadata.is_dir() or actual != set(payloads)
                or any((metadata / name).read_bytes() != raw for name, raw in payloads.items())):
            raise ValueError('Existing derived test metadata cache changed; refusing to overwrite it')
    else:
        cache.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix='.weather-task-test-', dir=cache)).resolve()
        if not temporary.is_relative_to(cache):
            raise ValueError('Temporary test metadata directory escaped cache root')
        try:
            for name, raw in payloads.items():
                target = temporary / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            os.replace(temporary, metadata)
        finally:
            # Only task-created content beneath the verified cache is removed.
            if temporary.exists():
                shutil.rmtree(temporary)
    return dict(test_root=str(metadata), metadata_dir=str(metadata), configs=result_configs,
        **{'test_' + group: path for group, path in result_configs.items()},
        manifest=str(metadata / 'manifest.jsonl'),
        preparation_summary=str(metadata / 'preparation_summary.json'),
        source_manifest_sha256=summary['source_manifest_sha256'],
        derived_manifest_sha256=summary['manifest_sha256'], cache_reused=reused,
        training_started=False, test_pixels_decoded=False, test_model_inference=False)


def load_config(path, *, data_root=None, output_root=None):
    path = Path(path).resolve()
    value = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('Expected a YAML configuration mapping')
    for key in PATH_FIELDS:
        if value.get(key) is not None:
            item = Path(os.path.expandvars(value[key]))
            value[key] = str((item if item.is_absolute() else path.parent / item).resolve())
    if data_root is not None:
        root = Path(data_root).resolve()
        value.update(data=str(root / 'dataset.yaml'), manifest=str(root / 'manifest.jsonl'),
                     train_list=str(root / 'train_sources.txt'))
    if output_root is not None:
        root = Path(output_root).resolve()
        name = f'weather-task-v2-{value.get("configuration")}-s{value.get("seed")}'
        value.update(output=str(root / name), log=str(root / 'logs' / (name + '.log')),
                     lock_file=str(root / 'locks/weather-task-v2.lock'))
    return validate_task_config(value)


def _check_task_write_paths(protocol):
    """Guard real asset directories as well as copied metadata and run paths.

    Inventory only reads metadata and stats referenced files. This destination
    check adds no image/checkpoint hashing to the separate full asset audit.
    """
    from weather_task_assets import _inventory
    assets, _, _ = _inventory(protocol)
    # Inventory paths are canonical already. Re-resolving each of the 34k
    # assets here and again in the legacy guard is prohibitively slow on NTFS.
    canonical = {path: path for path in assets}

    def resolve(value):
        path = Path(value)
        if path not in canonical:
            canonical[path] = path.resolve()
            canonical.setdefault(canonical[path], canonical[path])
        return canonical[path]

    inputs = {resolve(protocol[name]) for name in PATH_FIELDS
              if protocol.get(name) is not None and name not in ('output', 'log', 'lock_file', 'test_root')}
    protected = {path.parent for path in assets}
    protected.update((resolve(protocol['data']).parent,
                      resolve(protocol['test_root']), resolve(protocol['common_init']).parent))
    teacher = protocol.get('teacher_checkpoint')
    if teacher is not None:
        directory = resolve(teacher).parent
        protected.add(directory.parent if directory.name == 'weights' else directory)

    source_root = resolve(ROOT)
    protected.add(source_root)
    # Protect external symlink/junction targets too. scandir caches file type
    # information, so regular source files need no per-file realpath call.
    pending = [source_root]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if entry.name in {'.git', '__pycache__'}:
                    continue
                path = Path(entry.path)
                if entry.is_symlink():
                    protected.add(resolve(path))
                elif entry.is_dir(follow_symlinks=False):
                    target = resolve(path)
                    if target != path:
                        protected.add(target)
                    else:
                        pending.append(path)
    packet_names = {'SVRDD-official-split', 'SVRDD-weather-online-v2-dev-20261126',
                    'SVRDD-weather-online-v2-test-r1'}
    for directory in tuple(protected):
        protected.update(parent for parent in (directory, *directory.parents)
                         if parent.name in packet_names)
    def key(path):
        return Path(str(path).casefold())

    writes = {name: key(resolve(protocol[name])) for name in ('output', 'log', 'lock_file')}
    inputs = {key(path) for path in inputs}
    roots = {key(path) for path in protected}
    if len(set(writes.values())) != 3:
        raise ValueError('Unsafe write path: run/log/lock paths must be distinct')
    for name in ('log', 'lock_file'):
        if writes[name].is_relative_to(writes['output']):
            raise ValueError('Unsafe write path: '+name+' must stay outside the run output directory')
    for name, path in writes.items():
        for source in inputs:
            if source.is_relative_to(path):
                raise ValueError('Unsafe write path: '+name+' would replace or contain a verified input: '+str(source))
        for root in roots:
            if path.is_relative_to(root) or root.is_relative_to(path):
                raise ValueError('Unsafe write path: '+name+' overlaps a frozen dataset directory: '+str(root))


def check_inputs(config):
    """Read-only check. No output/lock/log or CUDA context is created here."""
    config = validate_task_config(config)
    if Path(config['python']).resolve() != Path(sys.executable).resolve():
        raise ValueError('Use the configured Python interpreter')
    for field in ('data', 'manifest', 'train_list', 'protocol_file', 'common_init'):
        if not Path(config[field]).is_file():
            raise FileNotFoundError(f'{field}: {config[field]}')
    if file_sha256(config['common_init']) != config['common_init_sha256']:
        raise ValueError('Common ImageNet backbone SHA256 mismatch')
    if config['teacher_checkpoint'] is not None:
        if not Path(config['teacher_checkpoint']).is_file():
            raise FileNotFoundError(config['teacher_checkpoint'])
        if file_sha256(config['teacher_checkpoint']) != config['teacher_sha256']:
            raise ValueError('Frozen B0 teacher SHA256 mismatch')
    protocol = build_task_protocol(config)
    _check_task_write_paths(protocol)
    from weather_task_training import check_task_assets
    result = check_task_assets(protocol)
    return dict(result, status='ready', execution_profile='weather_task_v2',
                formal_epochs=300, successful_updates=225000, test_used=False,
                starts_training=False)


def run_training(protocol, config_path, *, resume=None, smoke_updates=None):
    from weather_task_training import run_weather_task
    return run_weather_task(protocol, config_path, resume=resume, smoke_updates=smoke_updates)


def _disk_free_gb(path):
    target = Path(path).resolve()
    while not target.exists():
        target = target.parent
    return shutil.disk_usage(target).free / (1024 ** 3)


def execute(config, config_path, *, train=False, check_only=False, resume=None, smoke_updates=None):
    config = validate_task_config(config)
    if smoke_updates is not None:
        if type(smoke_updates) is not int or not 2 <= smoke_updates <= 4:
            raise ValueError('--smoke-updates must be between 2 and 4')
        if train or resume or check_only:
            raise ValueError('Smoke cannot be combined with --train, --resume or --check-only')
    if check_only and (train or resume):
        raise ValueError('--check-only cannot be combined with training or resume')
    if resume and not train:
        raise ValueError('--resume requires explicit --train')
    receipt = check_inputs(config)
    if not train and smoke_updates is None:
        print('WEATHER_TASK_READINESS ' + json.dumps(receipt, ensure_ascii=False, allow_nan=False), flush=True)
        return receipt
    protocol = build_task_protocol(config)
    output = Path(protocol['output']).resolve()
    if smoke_updates is not None:
        protocol.update(execution_profile='weather_task_smoke_v2', smoke_updates=smoke_updates,
            output=str(output.parent / '_smoke' / f'{output.name}-{time.time_ns()}'))
        _check_task_write_paths(protocol)
        return run_training(protocol, config_path, smoke_updates=smoke_updates)
    if resume:
        resume = Path(resume).resolve()
        if resume != output / 'last.pt':
            raise ValueError('Resume must use this configuration output/last.pt')
        if not resume.is_file():
            raise FileNotFoundError(resume)
    elif output.exists():
        raise FileExistsError(f'Output already exists: {output}; resume its eligible last.pt explicitly')
    from baseline_launch import RunLock, Tee, gpu_free_mb
    with RunLock(config['lock_file']):
        if config['device'] != 'cpu':
            free = gpu_free_mb(config['device'])
            if free < config['minimum_free_gpu_mb']:
                raise RuntimeError(f'Free GPU memory {free}MB is below the configured threshold')
        disk = _disk_free_gb(output)
        if disk < config['minimum_free_disk_gb']:
            raise RuntimeError(f'Free disk space {disk:.1f}GB is below the configured threshold')
        log = Path(config['log']); log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a', encoding='utf-8', buffering=1) as stream:
            with redirect_stdout(Tee(sys.stdout, stream)), redirect_stderr(Tee(sys.stderr, stream)):
                print('WEATHER_TASK_START ' + json.dumps(dict(config=str(Path(config_path).resolve()),
                    pid=os.getpid(), resume=str(resume) if resume else None, readiness=receipt),
                    ensure_ascii=False, allow_nan=False), flush=True)
                return run_training(protocol, config_path, resume=resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--data-root', type=Path, help='Prepared packet containing dataset.yaml/manifest.jsonl/train_sources.txt; internal paths must be valid on this machine')
    parser.add_argument('--output-root', type=Path, help='Parent of separate treatment/seed run directories')
    parser.add_argument('--check-only', '--check', action='store_true')
    parser.add_argument('--train', action='store_true', help='Explicitly start the full fixed 300-epoch run')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--smoke-updates', type=int, help='Run 2-4 updates in an isolated smoke directory; no epoch/test evaluation')
    parser.add_argument('--prepare-data-root', type=Path, help='Explicitly prepare portable metadata from copied ResearchData sibling packets')
    parser.add_argument('--cache-root', type=Path, help='Destination for immutable derived metadata; used only with --prepare-data-root')
    args = parser.parse_args(argv)
    try:
        if args.prepare_data_root is not None:
            if args.cache_root is None or args.train or args.resume or args.smoke_updates or args.data_root:
                raise ValueError('--prepare-data-root requires --cache-root and cannot start or resume training')
            result = rebase_prepared_metadata(args.prepare_data_root, args.cache_root)
            print('WEATHER_TASK_PREPARED_METADATA ' + json.dumps(result, ensure_ascii=False), flush=True)
            return 0
        if args.cache_root is not None:
            raise ValueError('--cache-root requires --prepare-data-root')
        result = execute(load_config(args.config, data_root=args.data_root, output_root=args.output_root),
            args.config, train=args.train, check_only=args.check_only, resume=args.resume,
            smoke_updates=args.smoke_updates)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f'WEATHER_TASK_REFUSED {type(error).__name__}: {error}', file=sys.stderr, flush=True)
        return 1
    return 0 if result.get('status') in {'ready', 'completed', 'smoke_completed'} else 2


if __name__ == '__main__':
    raise SystemExit(main())
