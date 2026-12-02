"""Read-only online task data with identical paired geometry in every H/F/C arm.

Weather r1 sees original-resolution RGB. The square stretch then precedes one
shared affine and horizontal flip for weather, optional clear reference, and GT.
There are no image/label disk caches, global RNG calls, or native JPEG repairs.
"""
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import math
import operator
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics.data.augment import Format
from ultralytics.utils.instance import Instances
from weather_online_training import OnlineWeatherSchedule, _seed


GEOMETRY_VERSION = 'paired-task-affine-v1'
LABEL_DUPLICATE_POLICY = 'native-exact-row-dedup-v1'
DEFAULT_GEOMETRY = dict(fliplr=.5, translate=.05, scale=.2, degrees=0., shear=0.,
                        perspective=0., flipud=0., mosaic=0., mixup=0., copy_paste=0.,
                        hsv_h=0., hsv_s=0., hsv_v=0., multi_scale=False)


def validate_task_geometry(config=None):
    """Resolve the explicit policy; fail closed on unknown or unsupported keys."""
    if config is not None and not isinstance(config, Mapping):
        raise ValueError('geometry must be a mapping')
    config = {} if config is None else dict(config)
    unknown = set(config) - set(DEFAULT_GEOMETRY)
    if unknown:
        raise ValueError(f'Unknown task geometry keys: {sorted(unknown)}')
    resolved = {**DEFAULT_GEOMETRY, **config}
    for key, value in resolved.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f'Invalid geometry {key}: {value!r}')
        if key in ('fliplr', 'translate'):
            if not 0 <= value <= 1:
                raise ValueError(f'geometry {key} must be in [0,1]')
        elif key == 'scale':
            if not 0 <= value < 1:
                raise ValueError('geometry scale must be in [0,1)')
        elif value != 0:
            raise ValueError(f'Weather task requires geometry {key}=0')
    return resolved


def apply_joint_geometry(images, bboxes, cls, parameters):
    """Apply one affine/flip to BGR images and normalized xywh GT.

    Returned boxes are pixel xyxy. They are clipped to the output square and
    only nonpositive-area boxes are removed. No minimum pixel-size, retained
    area-ratio, or aspect-ratio threshold discards small road targets.
    """
    height, width = images[0].shape[:2]
    scale = parameters['scale']
    dx, dy = parameters['translate_x'] * width, parameters['translate_y'] * height
    matrix = np.array([[scale, 0., (1. - scale) * width / 2. + dx],
                       [0., scale, (1. - scale) * height / 2. + dy]], dtype=np.float32)
    identity = scale == 1. and dx == 0. and dy == 0.
    transformed = []
    for image in images:
        if image.shape != images[0].shape:
            raise ValueError('Joint geometry requires identically shaped images')
        result = image.copy() if identity else cv2.warpAffine(
            image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
        if parameters['fliplr']:
            result = np.ascontiguousarray(result[:, ::-1])
        transformed.append(result)
    boxes = np.asarray(bboxes, dtype=np.float32).reshape(-1, 4).copy()
    centers, sizes = boxes[:, :2].copy(), boxes[:, 2:].copy()
    boxes[:, :2] = centers - sizes / 2.
    boxes[:, 2:] = centers + sizes / 2.
    boxes *= np.array([width, height, width, height], dtype=np.float32)
    boxes *= scale
    boxes += np.array([matrix[0, 2], matrix[1, 2], matrix[0, 2], matrix[1, 2]], dtype=np.float32)
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height)
    if parameters['fliplr']:
        left = boxes[:, 0].copy()
        boxes[:, 0], boxes[:, 2] = width - boxes[:, 2], width - left
    keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return transformed, boxes[keep], np.asarray(cls, dtype=np.float32).reshape(-1, 1)[keep].copy()


def _resolve(root, path):
    return (root / str(path)).resolve()


def _key(path):
    return str(path).casefold()


class WeatherTaskDataset(torch.utils.data.Dataset):
    """One immutable train source per epoch under the frozen online schedule.

    The standalone reader deliberately does not call PairedWeatherDataset's
    fixed-geometry constructor or native cache/repair paths. Native Instances
    and Format still define the detector's normalized RGB tensor boundary.
    Shared epoch storage also supports persistent workers, although the first
    full-task profile uses workers=0. Epoch must change between complete batches.
    """
    def __init__(self, manifest, train_list, *, imgsz=640, schedule_seed=20261126,
                 augment_seed=0, geometry=None, load_reference=False, epoch=0,
                 renderer=None, renderer_version=None, nc=7):
        if type(imgsz) is not int or imgsz <= 0 or type(nc) is not int or nc <= 0:
            raise ValueError('imgsz and nc must be positive integers')
        if type(load_reference) is not bool:
            raise ValueError('load_reference must be boolean')
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self.manifest, self.train_list = Path(manifest).resolve(), Path(train_list).resolve()
        self.imgsz, self.nc = imgsz, nc
        self.geometry = validate_task_geometry(geometry)
        self.augment_seed = int(augment_seed)
        self.load_reference = load_reference
        self._epoch_shared = torch.tensor([epoch], dtype=torch.int64).share_memory_()
        if renderer is None:
            from weather_online_render import render_weather, RENDERER_VERSION
            renderer, renderer_version = render_weather, RENDERER_VERSION
        if not callable(renderer) or not isinstance(renderer_version, str) or not renderer_version:
            raise ValueError('A callable renderer and nonempty renderer_version are required')
        self.renderer, self.renderer_version = renderer, renderer_version
        self.rows = self._read_train_rows()
        self.im_files = [row['output_image'] for row in self.rows]
        self.schedule = OnlineWeatherSchedule([row['original_id'] for row in self.rows],
                                               schedule_seed, renderer_version)
        self.duplicate_labels_removed = {}
        self._labels = [self._read_label(row) for row in self.rows]
        self._format = Format(bbox_format='xywh', normalize=True, batch_idx=True)

    def _read_train_rows(self):
        root = self.manifest.parent
        by_image, identities = {}, set()
        with self.manifest.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                # Do not resolve, stat, decode, or read any held-out image/label.
                if row.get('split') != 'train':
                    continue
                required = {'original_id', 'condition', 'severity', 'source_image',
                            'output_image', 'output_label', 'width', 'height'}
                if required - row.keys():
                    raise ValueError(f'Train manifest line {line_number} lacks {sorted(required - row.keys())}')
                if row['condition'] != 'clear' or row['severity'] != 0:
                    raise ValueError('Train manifest must contain only original clear rows')
                image, source = _resolve(root, row['output_image']), _resolve(root, row['source_image'])
                label = _resolve(root, row['output_label'])
                expected_label = image.parent.parent / 'labels' / (image.stem + '.txt')
                source_label = _resolve(root, row.get('source_label', row['output_label']))
                if (image != source or label != expected_label or source_label != label
                        or image.parent.name != 'images' or image.parent.parent.name != 'train'
                        or row['original_id'] != image.stem):
                    raise ValueError(f'Train source/output/label identity disagrees: {row["original_id"]}')
                if any(type(row[key]) is not int or row[key] <= 0 for key in ('width', 'height')):
                    raise ValueError('Train source dimensions must be positive integers')
                key = _key(image)
                if key in by_image or row['original_id'] in identities:
                    raise ValueError(f'Duplicate train manifest identity: {row["original_id"]}')
                if not image.is_file() or not label.is_file():
                    raise FileNotFoundError(f'Missing immutable train source or label: {image}')
                by_image[key] = {**row, 'output_image': str(image), 'output_label': str(label)}
                identities.add(row['original_id'])
        paths = [_resolve(self.train_list.parent, line.strip()) for line in
                 self.train_list.read_text(encoding='utf-8').splitlines() if line.strip()]
        keys = [_key(path) for path in paths]
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate train list source')
        if set(keys) != set(by_image):
            raise ValueError('Train list and train manifest source sets differ')
        return [by_image[key] for key in keys]

    def _read_label(self, row):
        """Validate bytes, then match native exact-row deduplication in memory.

        Keep source order when rows are unique. If duplicates exist, use the
        same np.unique return-index ordering as native verify_image_label.
        Source bytes and their manifest hash are never changed; removed-row
        counts remain available for the experiment audit by original_id.
        """
        content = Path(row['output_label']).read_bytes()
        expected = row.get('label_sha256')
        if expected is not None and hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f'Label SHA256 differs from manifest: {row["output_label"]}')
        values = []
        for line in content.decode('utf-8-sig').splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f'Expected YOLO detection class+xywh label: {row["output_label"]}')
            values.append([float(value) for value in fields])
        values = np.asarray(values, dtype=np.float32).reshape(-1, 5)
        if (not np.isfinite(values).all() or (values[:, 0] < 0).any()
                or (values[:, 0] >= self.nc).any() or (values[:, 0] != values[:, 0].astype(int)).any()
                or (values[:, 1:] < 0).any() or (values[:, 1:] > 1).any()
                or (values[:, 3:] <= 0).any()):
            raise ValueError(f'Invalid normalized YOLO detection label: {row["output_label"]}')
        _, unique_indices = np.unique(values, axis=0, return_index=True)
        if len(unique_indices) < len(values):
            self.duplicate_labels_removed[row['original_id']] = len(values) - len(unique_indices)
            values = values[unique_indices]
        return values[:, :1], values[:, 1:]

    def __len__(self):
        return len(self.rows)

    @property
    def epoch(self):
        return int(self._epoch_shared.item())

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError('epoch must be a nonnegative integer')
        self._epoch_shared[0] = epoch

    def __getitem__(self, index):
        index = operator.index(index)
        row, epoch = self.rows[index], self.epoch
        condition, severity, online_seed = self.schedule.assignment(row['original_id'], epoch)
        path = Path(row['output_image'])
        if path.with_suffix('.npy').exists():
            raise ValueError(f'Existing NPY sidecar is unsupported and left unchanged: {path}')
        original = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if original is None:
            raise FileNotFoundError(f'Cannot decode train source: {path}')
        original_hw = original.shape[:2]
        if original_hw != (row['height'], row['width']):
            raise ValueError(f'Source dimensions differ from manifest: {path}')
        parameters = {}
        if condition == 'clear':
            student = original
        else:
            rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
            rendered, parameters = self.renderer(rgb.copy(), condition, severity, online_seed)
            if (not isinstance(rendered, np.ndarray) or rendered.dtype != np.uint8
                    or rendered.shape != rgb.shape):
                raise ValueError('Renderer violated the same-shape RGB uint8 contract')
            student = cv2.cvtColor(rendered, cv2.COLOR_RGB2BGR)
        images = [student] + ([original] if self.load_reference else [])
        images = [image if image.shape[:2] == (self.imgsz, self.imgsz) else cv2.resize(
            image, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR) for image in images]
        geometry_seed = _seed(GEOMETRY_VERSION, self.augment_seed, epoch, row['original_id'])
        generator = np.random.default_rng(geometry_seed)
        transform = dict(scale=float(generator.uniform(1. - self.geometry['scale'], 1. + self.geometry['scale'])),
                         translate_x=float(generator.uniform(-self.geometry['translate'], self.geometry['translate'])),
                         translate_y=float(generator.uniform(-self.geometry['translate'], self.geometry['translate'])),
                         fliplr=bool(generator.random() < self.geometry['fliplr']))
        cls, boxes = self._labels[index]
        images, boxes, cls = apply_joint_geometry(images, boxes, cls, transform)
        instances = Instances(boxes, segments=np.zeros((0, 0, 2), dtype=np.float32),
                              bbox_format='xyxy', normalized=False)
        sample = self._format(dict(img=images[0], cls=cls, instances=instances,
            im_file=str(path), ori_shape=original_hw, resized_shape=(self.imgsz, self.imgsz)))
        sample['cls'] = sample['cls'].reshape(-1, 1)
        sample.update(original_id=row['original_id'], source_split='train', condition=condition,
            severity=severity, consistency_eligible=condition != 'clear', online_seed=online_seed,
            online_epoch=epoch, renderer_version=self.renderer_version, weather_params=deepcopy(parameters),
            geometry_version=GEOMETRY_VERSION, geometry_seed=geometry_seed, geometry_params=transform)
        if self.load_reference:
            sample['img_ref'] = torch.from_numpy(np.ascontiguousarray(images[1].transpose(2, 0, 1)[::-1]))
        return sample

    @staticmethod
    def collate_fn(samples):
        if not samples:
            raise ValueError('Cannot collate an empty weather task batch')
        keys = samples[0].keys()
        if any(sample.keys() != keys for sample in samples):
            raise ValueError('Weather task batch has inconsistent reference/metadata keys')
        result = {}
        for key in keys:
            values = [sample[key] for sample in samples]
            if key in ('img', 'img_ref'):
                result[key] = torch.stack(values)
            elif key in ('cls', 'bboxes'):
                result[key] = torch.cat(values)
            elif key == 'batch_idx':
                result[key] = torch.cat([value + index for index, value in enumerate(values)])
            elif key == 'consistency_eligible':
                result[key] = torch.tensor(values, dtype=torch.bool)
            else:
                result[key] = tuple(values)
        return result
