"""Seed-specific P7 initialization for opt-in R18-vd weather full training.

The trusted author artifact contains ImageNet backbone weights only. Neck and
seven-class decoder/head start from this repository's seeded initialization.
Every H/F/C group copies all shape-compatible entries from that common P7.
"""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.Addmodules.Chapter4R18VD import R18VDConvNormLayer
from weather_hfc_training import WeatherHFCModel

CONFIG_ROOT = Path(__file__).resolve().parent / 'ultralytics/cfg/models/rt-detr/weather-r18vd'
CONFIGURATIONS = ('baseline', 'h', 'f', 'c', 'hf', 'hc', 'fc', 'hfc')
AUTHOR_SHA256 = '911a745b62e173c8f4b9af513c2ea295428cf23f1bbfe9048381500f140fd720'
AUTHOR_URL = 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth'
AUTHOR_SOURCE_COMMIT = 'df2a96c8c3a098567a1149bf0248da6efe6d495d'
PROFILE = 'r18vd-imagenet-v1'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def restore_r18vd_bn_metadata(model):
    """Undo native initialize_weights BN overrides only in the opt-in backbone.

    Also safe on EMA or checkpoint-restored models; the old variant-b modules
    and the detector neck/head retain their original metadata.
    """
    for layer in model.modules():
        if isinstance(layer, R18VDConvNormLayer):
            layer.norm.eps = 1e-5
            layer.norm.momentum = .1
    return model


def _config(configuration):
    path = CONFIG_ROOT / f'{configuration}.yaml' if str(configuration) in CONFIGURATIONS else Path(configuration)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def _model(configuration, seed):
    # CPU-only RNG isolation: creation neither touches nor reseeds CUDA.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model = WeatherHFCModel(str(_config(configuration)), nc=7, verbose=False)
    if model.yaml.get('weather_initialization', {}).get('profile') != PROFILE:
        raise ValueError('Initialization requires the explicit R18-vd ImageNet profile')
    return restore_r18vd_bn_metadata(model)


def _author_destination(key):
    if key.startswith('conv1.conv1_'):
        stem, suffix = key.split('.', 2)[1:]
        return f'model.{int(stem.rsplit("_", 1)[1]) - 1}.{suffix}'
    if key.startswith('res_layers.'):
        _, stage, suffix = key.split('.', 2)
        return f'model.{int(stage) + 4}.{suffix}'
    raise ValueError(f'Unexpected author backbone key: {key}')


def load_author_backbone_weights(model, weights_path):
    """Verify the exact trusted file and map all author entries without reshaping."""
    weights_path = Path(weights_path).resolve()
    actual_sha = sha256(weights_path)
    if actual_sha != AUTHOR_SHA256:
        raise ValueError(f'Author ImageNet backbone SHA-256 mismatch: {actual_sha}')
    source = torch.load(weights_path, map_location='cpu', weights_only=False)
    target = model.state_dict()
    mapped, inventory, unused = {}, [], []
    for key, value in source.items():
        destination = _author_destination(key)
        if destination not in target or target[destination].shape != value.shape:
            unused.append(key)
        else:
            mapped[destination] = value
            inventory.append({'source': key, 'target': destination, 'shape': list(value.shape)})
    backbone_keys = [key for key in target if int(key.split('.')[1]) < 8]
    missing = [key for key in backbone_keys if key not in mapped and not key.endswith('num_batches_tracked')]
    if missing or unused:
        raise ValueError(f'Incomplete author backbone mapping: missing={missing}, unused={unused}')
    model.load_state_dict(mapped, strict=False)
    restore_r18vd_bn_metadata(model)
    return {'weights_path': str(weights_path), 'weights_sha256': actual_sha,
            'transferred_entries': len(mapped), 'source_inventory': inventory,
            'missing_backbone_keys': missing, 'unused_author_keys': unused,
            'generated_zero_batch_counters': [key for key in backbone_keys if key.endswith('num_batches_tracked')],
            'random_neck_head_keys': [key for key in target if key not in backbone_keys]}


def _write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')


def create_common_initialization(weights_path, output_path, seed, *, manifest_path=None):
    """Create one full precision, seven-class P7 checkpoint and a provenance manifest."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    output_path = Path(output_path).resolve()
    manifest_path = Path(manifest_path).resolve() if manifest_path else output_path.with_suffix('.json')
    if output_path.exists() or manifest_path.exists():
        raise FileExistsError(f'Initialization outputs must be new: {output_path}, {manifest_path}')
    model = _model('baseline', seed)
    transfer = load_author_backbone_weights(model, weights_path)
    manifest = {'schema_version': 1, 'profile': PROFILE, 'seed': seed,
                'initialization_scope': 'ImageNet backbone only', 'full_coco_detector': False,
                'checkpoint_path': str(output_path), 'manifest_path': str(manifest_path),
                'author_weights_url': AUTHOR_URL, 'author_source_commit': AUTHOR_SOURCE_COMMIT,
                'author_source_license': 'Apache-2.0',
                'author_weights_license_note': 'Author-distributed Paddle-converted ImageNet artifact; no separate artifact license was found.',
                'bn': {'backbone_eps': 1e-5, 'backbone_momentum': .1, 'freeze_norm': False},
                'detector_classes': 7, 'baseline_configuration_sha256': sha256(_config('baseline')),
                **transfer}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep native model compatibility. Tensor storage is shared with state_dict
    # in torch.save, so the second view does not double the checkpoint size.
    payload = {'model': model.cpu().float(), 'state_dict': model.state_dict(),
               'weather_task_initialization': dict(manifest), 'ema': None, 'optimizer': None,
               'epoch': -1, 'train_args': {'task': 'detect', 'model': str(_config('baseline'))}}
    with output_path.open('xb') as stream:
        torch.save(payload, stream)
    manifest['checkpoint_sha256'] = sha256(output_path)
    _write_json(manifest_path, manifest)
    return manifest


def initialize_student(configuration, common_initialization, *, audit_path=None, teacher=None):
    """Copy the common P7 into a factor graph, deterministically initialize new H/F entries.

    C only sets the train-time flag. A runtime trainer owns and freezes its B0
    teacher independently; no teacher is attached to the student checkpoint.
    """
    if teacher is not None:
        raise ValueError('The training runtime owns the teacher; P7 initialization never attaches it')
    path = Path(common_initialization).resolve()
    payload = torch.load(path, map_location='cpu', weights_only=False)
    metadata = payload.get('weather_task_initialization', {})
    if metadata.get('profile') != PROFILE or metadata.get('detector_classes') != 7:
        raise ValueError('Expected a seed-specific seven-class R18-vd common P7 checkpoint')
    source = payload['state_dict']
    model = _model(configuration, metadata['seed'])
    target = model.state_dict()
    compatible = {key: value for key, value in source.items()
                  if key in target and target[key].shape == value.shape}
    report = model.load_state_dict(compatible, strict=False)
    restore_r18vd_bn_metadata(model)
    audit = {'profile': PROFILE, 'configuration': str(configuration), 'seed': metadata['seed'],
             'common_initialization_path': str(path), 'common_initialization_sha256': sha256(path),
             'source_weights_sha256': metadata['weights_sha256'],
             'transferred_keys': sorted(compatible), 'new_keys': sorted(set(target) - set(compatible)),
             'source_only_or_shape_mismatch_keys': sorted(set(source) - set(compatible)),
             'new_inventory': [{'key': key, 'shape': list(target[key].shape)} for key in sorted(set(target) - set(compatible))],
             'unexpected_keys': list(report.unexpected_keys),
             'consistency_enabled': model.consistency_enabled}
    model.initialization_transferred_keys = len(compatible)
    model.weather_task_initialization = audit
    if audit_path is not None:
        _write_json(audit_path, audit)
    return model
