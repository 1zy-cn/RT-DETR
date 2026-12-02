"""CPU contracts for identical, deterministic task training across H/F/C arms."""
import importlib
import importlib.util
import json
import random
from collections import Counter
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch


def api():
    assert importlib.util.find_spec('weather_task_data') is not None, 'paired task reader is missing'
    return importlib.import_module('weather_task_data')


class IdentityWeather:
    def __init__(self):
        self.shapes = []

    def __call__(self, rgb, condition, severity, seed):
        self.shapes.append(rgb.shape)
        return rgb.copy(), {'condition': condition, 'seed': seed}


@pytest.fixture
def sources(tmp_path):
    rows = []
    for i in range(12):
        image = tmp_path / 'train/images' / f's{i:02}.png'
        label = tmp_path / 'train/labels' / f's{i:02}.txt'
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.zeros((64, 64, 3), dtype=np.uint8)
        pixels[24:40, 16:32] = [0, 0, 240]
        cv2.imwrite(str(image), pixels)
        label.write_text('' if i == 0 else '0 .375 .5 .25 .25\n', encoding='utf-8')
        rows.append(dict(original_id=f's{i:02}', split='train', condition='clear', severity=0,
                         source_image=str(image), source_label=str(label), output_image=str(image),
                         output_label=str(label), width=64, height=64))
    # Non-train metadata must never cause a filesystem read or enter the schedule.
    rows.append(dict(original_id='heldout', split='val', condition='clear', severity=0,
                     source_image='absent/val.png', output_image='absent/val.png',
                     output_label='absent/val.txt', width=64, height=64))
    manifest = tmp_path / 'manifest.jsonl'
    manifest.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    train_list = tmp_path / 'train_sources.txt'
    train_list.write_text('\n'.join(row['source_image'] for row in rows[:12]), encoding='utf-8')
    return manifest, train_list, rows


def dataset(sources, **kwargs):
    manifest, train_list, _ = sources
    kwargs.setdefault('renderer', IdentityWeather())
    kwargs.setdefault('renderer_version', 'fixture-r1')
    return api().WeatherTaskDataset(manifest, train_list, imgsz=64, **kwargs)


def test_epoch_schedule_uses_each_train_source_once_and_balances_severity(sources):
    data = dataset(sources)
    for epoch in range(12):
        data.set_epoch(epoch)
        samples = [data[i] for i in range(len(data))]
        assert len({sample['original_id'] for sample in samples}) == 12
        assert Counter((s['condition'], s['severity']) for s in samples) == {
            ('clear', 0): 6, ('fog', 1): 1, ('fog', 2): 1,
            ('rain', 1): 1, ('rain', 2): 1, ('lowlight', 1): 1, ('lowlight', 2): 1}
        assert all(s['source_split'] == 'train' for s in samples)


def test_c_enabled_and_disabled_receive_identical_students_and_gt(sources):
    baseline = dataset(sources, load_reference=False, augment_seed=17)
    paired = dataset(sources, load_reference=True, augment_seed=17)
    for epoch in (0, 1, 7):
        baseline.set_epoch(epoch)
        paired.set_epoch(epoch)
        for index in reversed(range(len(baseline))):
            a, b = baseline[index], paired[index]
            assert 'img_ref' not in a
            assert b['img_ref'].shape == b['img'].shape == (3, 64, 64)
            assert b['img_ref'].dtype == torch.uint8
            for key in ('img', 'cls', 'bboxes', 'batch_idx'):
                assert torch.equal(a[key], b[key]), (epoch, index, key)
            assert a['geometry_params'] == b['geometry_params']
            # Identity weather leaves precisely the same pixel evidence in both branches.
            assert torch.equal(b['img'], b['img_ref'])


def test_shared_flip_moves_reference_marker_and_gt_together(sources):
    data = dataset(sources, load_reference=True, geometry={'fliplr': 1., 'translate': 0., 'scale': 0.})
    sample = data[1]
    assert torch.allclose(sample['bboxes'], torch.tensor([[.625, .5, .25, .25]]))
    for image in (sample['img'], sample['img_ref']):
        yy, xx = torch.where(image[0] == 240)
        assert (int(xx.min()), int(xx.max()), int(yy.min()), int(yy.max())) == (32, 47, 24, 39)
        assert image[1:].count_nonzero() == 0, 'native Format must output RGB'


def test_joint_affine_clips_gt_drops_empty_boxes_and_preserves_tiny_gt():
    module = api()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[30:70, 60:100] = 255
    boxes = np.array([[.8, .5, .4, .4], [.99, .5, .02, .2], [.1, .2, .01, .01]], dtype=np.float32)
    classes = np.array([[2], [4], [6]], dtype=np.float32)
    images, kept, cls = module.apply_joint_geometry([image, image.copy()], boxes, classes,
        {'scale': 1., 'translate_x': .1, 'translate_y': 0., 'fliplr': True})
    assert np.array_equal(images[0], images[1])
    assert np.allclose(kept, np.array([[0., 30., 30., 70.], [79.5, 19.5, 80.5, 20.5]], dtype=np.float32))
    assert cls.tolist() == [[2.], [6.]], 'Only zero-area GT is dropped; tiny positive-area GT remains'
    yy, xx = np.where(images[0][..., 0] == 255)
    assert (xx.min(), xx.max(), yy.min(), yy.max()) == (0, 29, 30, 69)


def test_native_format_collation_handles_background_and_does_not_mutate_samples(sources):
    data = dataset(sources, load_reference=True, geometry={'translate': 0., 'scale': 0.})
    samples = [data[0], data[1]]
    batch = data.collate_fn(samples)
    assert batch['img'].shape == batch['img_ref'].shape == (2, 3, 64, 64)
    assert batch['cls'].shape == (1, 1)
    assert batch['bboxes'].shape == (1, 4)
    assert batch['batch_idx'].tolist() == [1]
    assert samples[1]['batch_idx'].tolist() == [0], 'collation must not mutate replayable samples'
    assert batch['consistency_eligible'].dtype == torch.bool
    assert data.collate_fn(samples)['batch_idx'].tolist() == [1]


def test_original_render_precedes_resize_and_epoch_replay_has_no_stale_cache(sources):
    manifest, _, rows = sources
    pixels = np.zeros((48, 96, 3), dtype=np.uint8)
    for row in rows[:12]:
        cv2.imwrite(row['output_image'], pixels)
        row.update(width=96, height=48)
    manifest.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    data = dataset(sources)
    index = next(i for i, row in enumerate(data.rows) if data.schedule.assignment(row['original_id'], 0)[0] != 'clear')
    first = data[index]
    assert data.renderer.shapes == [(48, 96, 3)]
    assert first['ori_shape'] == (48, 96) and first['resized_shape'] == (64, 64)
    data.set_epoch(1)
    second = data[index]
    data.set_epoch(0)
    replay = data[index]
    assert first['online_seed'] != second['online_seed']
    assert torch.equal(first['img'], replay['img'])
    assert first['geometry_params'] == replay['geometry_params']
    assert not list(manifest.parent.rglob('*.cache'))
    assert not list(manifest.parent.rglob('*.npy'))


def test_loading_and_geometry_do_not_consume_global_rng(sources):
    random.seed(41)
    np.random.seed(42)
    torch.manual_seed(43)
    before = (random.getstate(), deepcopy(np.random.get_state()), torch.get_rng_state())
    data = dataset(sources, load_reference=True)
    for i in range(12):
        data[i]
    assert random.getstate() == before[0]
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before[1][0]
    assert np.array_equal(after_numpy[1], before[1][1])
    assert after_numpy[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])


@pytest.mark.parametrize('duplicate', [False, True])
def test_exact_duplicate_gt_matches_native_in_memory_policy_without_editing_sources(sources, duplicate):
    from ultralytics.data.utils import verify_image_label

    _, _, rows = sources
    row = rows[1]
    label = Path(row['output_label'])
    # Native preserves file order without duplicates, and uses np.unique's
    # returned index order only when a duplicate is actually present.
    content = '6 .75 .5 .1 .2\n0 .375 .5 .25 .25\n'
    if duplicate:
        content += '6 .75 .5 .1 .2\n'
    label.write_text(content, encoding='utf-8')
    original_bytes = label.read_bytes()
    expected = verify_image_label((row['output_image'], str(label), '', False, 7, 0, 0))[1]
    assert expected is not None

    data = dataset(sources, geometry={'fliplr': 0., 'translate': 0., 'scale': 0.})
    actual_cls, actual_boxes = data._labels[1]
    np.testing.assert_array_equal(np.concatenate((actual_cls, actual_boxes), axis=1), expected)
    sample = data[1]
    torch.testing.assert_close(sample['cls'], torch.from_numpy(expected[:, :1]))
    torch.testing.assert_close(sample['bboxes'], torch.from_numpy(expected[:, 1:]))
    assert data.duplicate_labels_removed == ({row['original_id']: 1} if duplicate else {})
    assert api().LABEL_DUPLICATE_POLICY == 'native-exact-row-dedup-v1'
    assert label.read_bytes() == original_bytes
    assert not list(label.parent.rglob('*.cache'))


@pytest.mark.parametrize('bad', [{'hsv_v': .2}, {'mosaic': 1.}, {'degrees': 1.}, {'flipud': .5},
                                  {'translate': -1.}, {'scale': 1.}, {'fliplr': float('nan')}, {'unknown': 1}])
def test_invalid_or_weather_semantic_augmentations_are_rejected(sources, bad):
    with pytest.raises(ValueError):
        dataset(sources, geometry=bad)


@pytest.mark.parametrize('damage', ['missing', 'duplicate', 'val', 'different_source', 'different_label'])
def test_manifest_and_train_list_coupling_fails_closed(sources, damage):
    manifest, train_list, rows = sources
    if damage == 'missing':
        train_list.write_text('\n'.join(row['source_image'] for row in rows[1:12]))
    elif damage == 'duplicate':
        train_list.write_text(train_list.read_text() + '\n' + rows[0]['source_image'])
    elif damage == 'val':
        rows[0]['split'] = 'val'
    elif damage == 'different_source':
        rows[0]['source_image'] = rows[1]['source_image']
    else:
        rows[0]['source_label'] = rows[1]['source_label']
    manifest.write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    with pytest.raises(ValueError):
        dataset(sources)
