"""S3 preparation tests use tiny synthetic fixtures only."""
import hashlib
import importlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.prepare_weather_online_test import prepare as prepare_main_test


def module():
    return importlib.import_module('weather_task_stress_assets')


@pytest.fixture
def packet(tmp_path):
    source = tmp_path / 'official' / 'test'
    (source / 'images').mkdir(parents=True)
    (source / 'labels').mkdir()
    for number, category in enumerate((0, 6)):
        image = np.full((24, 32, 3), (110+number, 140, 170), np.uint8)
        path = source / 'images' / f'test-{number}.png'
        assert cv2.imwrite(str(path), image)
        (source / 'labels' / f'test-{number}.txt').write_bytes(
            f'{category} 0.5 0.5 0.125 0.25\r\n'.encode())
    dev = tmp_path / 'dev'
    dev.mkdir()
    manifest = dev / 'manifest.jsonl'
    manifest.write_text(''.join(json.dumps({'split': split, 'original_id': split,
                                            'source_sha256': character * 64})+'\n'
                                for split, character in [('train', 'a'), ('valid', 'b')]), encoding='utf-8')
    for name in ('train_sources', 'val_selection'):
        (dev / f'{name}.txt').write_text(f'{name}.jpg\n', encoding='utf-8')
    main = tmp_path / 'main'
    summary = prepare_main_test(source, manifest, main, expected_sources=2, expected_shape=(24, 32))
    receipt = tmp_path / 'approval.json'
    receipt.write_text(json.dumps(dict(status='accepted', source_split='train', input_size=640,
        renderer_sha256=summary['renderer_sha256'], approved_conditions=['fog', 'rain', 'lowlight'])),
        encoding='utf-8')
    return source, manifest, main, tmp_path / 'stress', receipt


def generate(packet):
    _, dev, main, output, receipt = packet
    return module().prepare_stress_packet(main, dev, output, receipt,
                                          expected_sources=2, expected_shape=(24, 32))


def test_preview_never_reads_test_image_or_label_bytes_or_writes(packet, monkeypatch):
    source, dev, main, output, receipt = packet
    before = set(output.parent.iterdir())
    original = Path.open

    def protected(path, *args, **kwargs):
        if path.is_relative_to(source) or path.suffix.lower() in {'.jpg', '.png'}:
            raise AssertionError(f'Preview attempted payload read: {path}')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', protected)
    preview = module().preview_stress_packet(main, dev, output, receipt,
                                               expected_sources=2, expected_shape=(24, 32))
    assert preview['counts'] == dict(severe=6, fog=2, rain=2, lowlight=2)
    assert preview['generation_authorized'] is True
    assert preview['test_pixels_read'] is False
    assert set(output.parent.iterdir()) == before


def test_generation_is_reproducible_and_copies_exact_label_bytes(packet):
    source, dev, main, output, receipt = packet
    protected_files = {path: path.read_bytes() for parent in (source, main, dev.parent)
                       for path in parent.rglob('*') if path.is_file()}
    first = generate(packet)
    second = module().prepare_stress_packet(main, dev, output.with_name('same'), receipt,
                                            expected_sources=2, expected_shape=(24, 32))
    assert len(first['rows']) == 6
    assert set(first['groups']) == {'severe', 'fog', 'rain', 'lowlight'}
    assert set(first['data_configs']) == set(first['groups'])
    assert [len(first['groups'][group]) for group in ('severe', 'fog', 'rain', 'lowlight')] == [6, 2, 2, 2]
    for left, right in zip(first['rows'],second['rows']):
        assert left['split']=='test' and left['severity']==3
        assert left['seed']==right['seed'] and left['parameters']==right['parameters']
        assert left['output_sha256']==right['output_sha256']
        assert Path(left['output_label']).read_bytes()==Path(left['source_label']).read_bytes()
        assert cv2.imread(left['output_image']).shape == (24,32,3)
    assert all(path.read_bytes()==content for path, content in protected_files.items())
    checked = module().load_stress_packet(output, main, expected_sources=2, verify_payloads=True)
    assert checked['rows'] == first['rows']


@pytest.mark.parametrize('invalid', ('draft', 'wrong_renderer', 'partial', 'test_calibration'))
def test_generation_requires_approved_train_only_calibration(packet, invalid):
    _, _, _, output, receipt = packet
    value = json.loads(receipt.read_text(encoding='utf-8'))
    key, replacement = {'draft': ('status', 'draft'), 'wrong_renderer': ('renderer_sha256', 'f'*64),
                        'partial': ('approved_conditions', ['fog']), 'test_calibration': ('source_split', 'test')}[invalid]
    receipt.write_text(json.dumps(dict(value, **{key:replacement})), encoding='utf-8')
    with pytest.raises(ValueError, match='calibration'):
        generate(packet)
    assert not output.exists()


def test_rejects_overlapping_writes_and_changed_test_metadata(packet):
    source, dev, main, output, receipt = packet
    for protected in (source / 'new', main / 'new', dev.parent / 'new'):
        with pytest.raises((ValueError, FileExistsError)):
            module().prepare_stress_packet(main, dev, protected, receipt,
                                             expected_sources=2, expected_shape=(24, 32))
        assert not protected.exists()
    with (main/'manifest.jsonl').open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='SHA256'):
        generate(packet)
    assert not output.exists()


def test_payload_hash_and_stale_main_binding_rejected(packet):
    _, _, main, output, _ = packet
    built = generate(packet)
    label = Path(built['rows'][0]['output_label'])
    label.write_bytes(b'0 0.4 0.4 0.1 0.1\n')
    with pytest.raises(ValueError, match='SHA256'):
        module().load_stress_packet(output, main, expected_sources=2, verify_payloads=True)
    metadata = output / 'manifest.jsonl'
    with metadata.open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='SHA256'):
        module().load_stress_packet(output, main, expected_sources=2)


def test_source_tamper_refusal_publishes_no_packet(packet):
    source, _, _, output, _ = packet
    (source / 'labels' / 'test-0.txt').write_bytes(b'6 0.4 0.4 0.1 0.1\n')
    with pytest.raises(ValueError, match='SHA256'):
        generate(packet)
    assert not output.exists()
