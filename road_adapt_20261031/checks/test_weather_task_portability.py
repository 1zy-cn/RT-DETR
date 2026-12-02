"""Portable metadata preparation never rewrites a source packet or image."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKET = 'SVRDD-weather-online-v2-dev-20261126'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def packet(tmp_path):
    root = tmp_path / 'new-machine' / 'ResearchData'
    dev = root / PACKET; dev.mkdir(parents=True)
    old = r'D:\Users\86186\ResearchData'
    source_image = old + r'\SVRDD-official-split\train\images\a.jpg'
    source_label = old + r'\SVRDD-official-split\train\labels\a.txt'
    output_image = old + '\\' + PACKET + r'\valid\fog\images\a.png'
    output_label = old + '\\' + PACKET + r'\valid\fog\labels\a.txt'
    row = dict(source_image=source_image, source_label=source_label,
        output_image=output_image, output_label=output_label,
        source_sha256='1' * 64, output_sha256='2' * 64, label_sha256='3' * 64,
        split='valid', original_id='a', condition='fog', severity=1)
    payload = (json.dumps(row) + '\n').encode()
    (dev / 'manifest.jsonl').write_bytes(payload)
    renderer_sha = sha((ROOT / 'weather_online_render.py').read_bytes())
    (dev / 'preparation_summary.json').write_text(json.dumps(dict(status='completed',
        renderer_version='svrdd-online-rgb-20261126-r1', renderer_sha256=renderer_sha,
        manifest_sha256=sha(payload), original_source_bytes_unchanged=True, test_images_accessed=False)))
    (dev / 'dataset.yaml').write_text(yaml.safe_dump(dict(path=old+'\\'+PACKET,
        train=old+'\\'+PACKET+r'\train_sources.txt', val=old+'\\'+PACKET+r'\val_selection.txt', nc=7)))
    (dev / 'train_sources.txt').write_text(source_image + '\n')
    (dev / 'val_selection.txt').write_text(output_image + '\n')
    for path in ('SVRDD-official-split/train/images/a.jpg',
                 'SVRDD-official-split/train/labels/a.txt',
                 PACKET+'/valid/fog/images/a.png', PACKET+'/valid/fog/labels/a.txt'):
        file = root / path; file.parent.mkdir(parents=True, exist_ok=True); file.write_bytes(b'unchanged')
    return root, dev, row


def test_rebase_creates_only_derived_metadata_and_preserves_input_hashes(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    root, dev, original = packet(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    receipt = launcher.rebase_prepared_metadata(root, tmp_path / 'cache')
    assert receipt['training_started'] is False
    assert receipt['source_manifest_sha256'] == sha(before[dev / 'manifest.jsonl'])
    assert receipt['derived_manifest_sha256'] != receipt['source_manifest_sha256']
    row = json.loads(Path(receipt['manifest']).read_text())
    assert row['source_image'] == str((root / 'SVRDD-official-split/train/images/a.jpg').resolve())
    assert row['output_image'] == str((dev / 'valid/fog/images/a.png').resolve())
    for field in ('source_sha256', 'output_sha256', 'label_sha256'):
        assert row[field] == original[field]
    dataset = yaml.safe_load(Path(receipt['data']).read_text())
    assert dataset['train'] == receipt['train_list']
    assert Path(dataset['val']).read_text().strip() == row['output_image']
    summary = json.loads(Path(receipt['preparation_summary']).read_text())
    assert summary['manifest_sha256'] == sha(Path(receipt['manifest']).read_bytes())
    assert summary['source_manifest_sha256'] == receipt['source_manifest_sha256']
    assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_rebase_cache_is_content_addressed_and_rejects_modified_cache(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    root, _, _ = packet(tmp_path)
    first = launcher.rebase_prepared_metadata(root, tmp_path / 'cache')
    second = launcher.rebase_prepared_metadata(root, tmp_path / 'cache')
    assert first['metadata_dir'] == second['metadata_dir'] and second['cache_reused']
    Path(first['train_list']).write_text('tampered')
    with pytest.raises(ValueError, match='cache'):
        launcher.rebase_prepared_metadata(root, tmp_path / 'cache')


def test_unrecognized_root_or_path_traversal_is_rejected_before_writes(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    for bad_path in (r'Q:\unrelated\images\a.jpg',
                     r'D:\ResearchData\SVRDD-official-split\..\secret.jpg'):
        root, dev, row = packet(tmp_path / sha(bad_path.encode())[:8])
        row['source_image'] = bad_path
        payload = (json.dumps(row) + '\n').encode(); (dev / 'manifest.jsonl').write_bytes(payload)
        summary_path = dev / 'preparation_summary.json'
        summary = json.loads(summary_path.read_text()); summary['manifest_sha256'] = sha(payload)
        summary_path.write_text(json.dumps(summary))
        cache = root.parent / 'cache'
        with pytest.raises(ValueError):
            launcher.rebase_prepared_metadata(root, cache)
        assert not cache.exists()


def test_source_manifest_and_renderer_identity_cannot_be_relabelled(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    root, dev, _ = packet(tmp_path)
    (dev / 'manifest.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='manifest'):
        launcher.rebase_prepared_metadata(root, tmp_path / 'cache')
    assert not (tmp_path / 'cache').exists()


def test_cache_cannot_overlap_original_packet(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    root, dev, _ = packet(tmp_path)
    with pytest.raises(ValueError, match='overlap'):
        launcher.rebase_prepared_metadata(root, dev / 'derived')
    assert not (dev / 'derived').exists()


def prepared_test_packet(tmp_path):
    """Small metadata-complete r1 packet; all pixel files contain invalid bytes."""
    root, dev, _ = packet(tmp_path)
    test = root / 'SVRDD-weather-online-v2-test-r1'
    (test / 'configs').mkdir(parents=True)
    old = r'D:\Users\86186\ResearchData'
    old_test = old + '\\' + test.name
    source = dict(original_id='test-a',
        source_image=old + r'\SVRDD-official-split\test\images\test-a.jpg',
        source_label=old + r'\SVRDD-official-split\test\labels\test-a.txt',
        source_sha256='a' * 64, label_sha256='b' * 64)
    rows = []
    for condition, severity in [('clear', 0), *[(c, s) for c in ('fog', 'rain', 'lowlight') for s in (1, 2)]]:
        row = dict(source, split='test', condition=condition, severity=severity)
        if condition == 'clear':
            row.update(output_image=source['source_image'], output_label=source['source_label'], output_sha256='a' * 64)
        else:
            name = f'test-a__{condition}_s{severity}'
            row.update(output_image=old_test + '\\test\\images\\' + name + '.png',
                       output_label=old_test + '\\test\\labels\\' + name + '.txt', output_sha256='c' * 64)
        for field in ('source_image', 'source_label', 'output_image', 'output_label'):
            target = root.joinpath(*Path(row[field].replace('\\', '/')).parts[4:])
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'not decodable; never open pixels or labels')
        rows.append(row)
    (test / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
    (test / 'source_snapshot.json').write_text(json.dumps([source]), encoding='utf8')
    lock = dict(status='building_not_consumable', renderer_version='svrdd-online-rgb-20261126-r1',
        renderer_sha256=sha((ROOT / 'weather_online_render.py').read_bytes()),
        dev_manifest=old + '\\' + PACKET + '\\manifest.jsonl',
        dev_manifest_sha256=sha((dev / 'manifest.jsonl').read_bytes()),
        seed=20261126, seed_namespace='formal-test-r1-20261126', builder_sha256='d' * 64, no_severe=True)
    (test / 'generation_lock.json').write_text(json.dumps(lock), encoding='utf8')
    summary = dict(lock, status='completed', source_test=old + r'\SVRDD-official-split\test',
        **{field: sha((test / name).read_bytes()) for name, field in
           [('manifest.jsonl', 'manifest_sha256'), ('source_snapshot.json', 'source_snapshot_sha256'),
            ('generation_lock.json', 'generation_lock_sha256')]},
        lists={}, list_sha256={}, config_sha256={})
    for group in ('primary', 'clear', 'fog', 'rain', 'lowlight', 'all'):
        selected = [row for row in rows if group == 'all' or
                    (group == 'primary' and row['condition'] != 'clear') or row['condition'] == group]
        listing_name = f'test_{group}_{len(selected)}.txt'
        listing = test / listing_name
        listing.write_text(''.join(row['output_image'] + '\n' for row in selected), encoding='utf8')
        config = test / 'configs' / ('test_' + group + '.yaml')
        config.write_text(yaml.safe_dump(dict(path=old_test,
            train=old + '\\' + PACKET + '\\train_sources.txt', val=old + '\\' + PACKET + '\\val_selection.txt',
            test=old_test + '\\' + listing_name, nc=7, names={i: str(i) for i in range(7)})), encoding='utf8')
        summary['lists'][group] = old_test + '\\' + listing_name
        summary['list_sha256'][group] = sha(listing.read_bytes())
        summary['config_sha256'][group] = sha(config.read_bytes())
    (test / 'preparation_summary.json').write_text(json.dumps(summary), encoding='utf8')
    return root, test, rows


def test_test_rebase_preserves_inputs_and_rebinds_every_metadata_hash(tmp_path, monkeypatch):
    launcher = importlib.import_module('weather_task_launch')
    root, source_test, original = prepared_test_packet(tmp_path)
    before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    real_open = Path.open

    def metadata_only(path, *args, **kwargs):
        assert path.suffix not in ('.png', '.jpg') and path.parent.name != 'labels', 'pixel/label read forbidden'
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(Path, 'open', metadata_only)
        receipt = launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    assert not receipt['training_started'] and not receipt['test_pixels_decoded']
    assert set(receipt['configs']) == {'primary', 'clear', 'fog', 'rain', 'lowlight', 'all'}
    target = Path(receipt['test_root'])
    summary = json.loads((target / 'preparation_summary.json').read_text())
    for name, field in [('manifest.jsonl', 'manifest_sha256'), ('source_snapshot.json', 'source_snapshot_sha256'),
                        ('generation_lock.json', 'generation_lock_sha256')]:
        assert summary[field] == sha((target / name).read_bytes())
    assert summary['source_manifest_sha256'] == sha(before[source_test / 'manifest.jsonl'])
    assert summary['relocation']['source_files_sha256'] == {
        p.relative_to(source_test).as_posix(): sha(raw) for p, raw in before.items()
        if p.is_relative_to(source_test) and 'test' not in p.relative_to(source_test).parts}
    derived = [json.loads(line) for line in Path(receipt['manifest']).read_text().splitlines()]
    for old_row, new_row in zip(original, derived):
        assert old_row['source_sha256'] == new_row['source_sha256']
        assert old_row['label_sha256'] == new_row['label_sha256']
        assert old_row['output_sha256'] == new_row['output_sha256']
        for key in ('source_image', 'source_label', 'output_image', 'output_label'):
            assert Path(new_row[key]).is_relative_to(root) and Path(new_row[key]).is_file()
    for group, path in receipt['configs'].items():
        config = yaml.safe_load(Path(path).read_text())
        assert sha(Path(path).read_bytes()) == summary['config_sha256'][group]
        assert config['test'] == summary['lists'][group]
        assert sha(Path(config['test']).read_bytes()) == summary['list_sha256'][group]
        assert Path(config['train']).parent != root / PACKET
        for key in ('train', 'val', 'test'):
            assert all(Path(line).is_file() for line in Path(config[key]).read_text().splitlines())
    snapshot = json.loads((target / 'source_snapshot.json').read_text())
    assert snapshot[0]['source_image'] == derived[0]['source_image']
    assert before == {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}


def test_test_cache_reuse_rejects_tampering_and_preserves_source(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    root, _, _ = prepared_test_packet(tmp_path)
    first = launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    second = launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    assert second['cache_reused'] and second['test_root'] == first['test_root']
    Path(first['test_fog']).write_text('tampered', encoding='utf8')
    with pytest.raises(ValueError, match='cache'):
        launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    assert Path(first['test_fog']).read_text() == 'tampered'


@pytest.mark.parametrize('relative', ['manifest.jsonl', 'source_snapshot.json', 'generation_lock.json',
                                    'test_primary_6.txt', 'configs/test_rain.yaml'])
def test_test_rebase_refuses_changed_original_hash_bindings_before_writes(tmp_path, relative):
    launcher = importlib.import_module('weather_task_launch')
    root, test, _ = prepared_test_packet(tmp_path)
    with (test / relative).open('ab') as handle:
        handle.write(b' ')
    with pytest.raises(ValueError, match='SHA256'):
        launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    assert not (tmp_path / 'cache').exists()


@pytest.mark.parametrize('bad_path', [r'Q:\unrelated\test.jpg',
                                    r'D:\ResearchData\SVRDD-official-split\..\secret.jpg'])
def test_test_rebase_rejects_unknown_anchor_and_traversal_before_writes(tmp_path, bad_path):
    launcher = importlib.import_module('weather_task_launch')
    root, test, _ = prepared_test_packet(tmp_path)
    rows = [json.loads(line) for line in (test / 'manifest.jsonl').read_text().splitlines()]
    rows[0]['source_image'] = bad_path
    (test / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
    summary = json.loads((test / 'preparation_summary.json').read_text())
    summary['manifest_sha256'] = sha((test / 'manifest.jsonl').read_bytes())
    (test / 'preparation_summary.json').write_text(json.dumps(summary), encoding='utf8')
    with pytest.raises(ValueError):
        launcher.rebase_prepared_test_metadata(root, tmp_path / 'cache')
    assert not (tmp_path / 'cache').exists()
