"""Exercise the v2 benchmark's data/checkpoint gates and decode on small fixtures."""
import json

import pytest
import yaml

from weather_task_assets import CLASS_NAMES, RENDERER, RENDERER_VERSION, file_sha256


@pytest.fixture
def fixture(tmp_path):
    dev = tmp_path/'dev'
    dev.mkdir()
    rows = []
    for i in range(12):
        for condition, level in zip(('clear','fog','rain','lowlight'), (0,1,1,2)):
            path = dev/f'view_{condition}_{i}.png'
            path.write_bytes(b'protected fixture pixel bytes')
            rows.append(dict(original_id=f'id_{i}', split='valid', condition=condition, severity=level,
                             output_image=str(path), output_sha256=file_sha256(path)))
    manifest, data, listing = (dev/p for p in ('manifest.jsonl','dataset.yaml','valid.txt'))
    manifest.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    listing.write_text(''.join(row['output_image']+'\n' for row in rows), encoding='utf-8')
    data.write_text(yaml.safe_dump(dict(path=str(dev),val=str(listing),nc=7,names=list(CLASS_NAMES)),
                                  allow_unicode=True), encoding='utf-8')
    summary = dict(status='completed', renderer_version=RENDERER_VERSION, renderer_sha256=file_sha256(RENDERER),
                   manifest_sha256=file_sha256(manifest))
    (dev/'preparation_summary.json').write_text(json.dumps(summary), encoding='utf-8')
    return dict(data=str(data),manifest=str(manifest)), rows, listing


def test_preview_builds_deterministic_balanced_unique_val_only_slice(fixture, monkeypatch):
    from pathlib import Path
    from benchmark_chapter4_v2 import load_validation_slice

    config, rows, _ = fixture
    protected = {Path(row['output_image']) for row in rows}
    original = Path.open

    def forbid_pixels(path,*args,**kwargs):
        assert path not in protected, f'Preview read {path}'
        return original(path,*args,**kwargs)

    monkeypatch.setattr(Path,'open',forbid_pixels)
    plan = load_validation_slice(config, expected_sources=12, warmup=4, measurements=8)
    assert plan == load_validation_slice(config, expected_sources=12, warmup=4, measurements=8)
    assert len({row['original_id'] for row in plan['warmup']+plan['measurements']}) == 12
    assert {name:sum(row['condition']==name for row in plan['measurements'])
            for name in ('clear','fog','rain','lowlight')} == dict(clear=2,fog=2,rain=2,lowlight=2)


def test_validation_list_cannot_expose_another_split(fixture):
    from benchmark_chapter4_v2 import load_validation_slice

    config, _, listing = fixture
    listing.write_text('unknown-test.png\n', encoding='utf-8')
    with pytest.raises(ValueError,match='listing'):
        load_validation_slice(config, expected_sources=12, warmup=4, measurements=8)


def test_benchmark_decoder_keeps_threshold_order_and_clips_gpu_output_contract():
    import torch
    from benchmark_chapter4_v2 import decode_detections

    output = torch.zeros((1, 3, 11), dtype=torch.float32)
    output[0,0,:4] = torch.tensor([.1,.2,.4,.6])
    output[0,0,6] = .8
    output[0,1,4] = .0009
    output[0,2,:4] = torch.tensor([.9,.9,.4,.4])
    output[0,2,10] = .95
    decoded = decode_detections((output, ()))
    assert decoded.shape == (2,6)
    assert decoded[:,4].tolist() == pytest.approx([.95,.8])
    assert decoded[:,5].tolist() == [6,2]
    assert decoded[0,2:4].tolist() == [640,640]
    assert decoded[1,:2].tolist() == [0,0]
