"""Pure configuration and recoverable accounting for full weather-task training.

This module deliberately imports no tensor/image framework and does not inspect
data or model files. Filesystem writes are limited to an explicitly requested,
fully validated, atomic epoch CSV publication.
"""
from copy import deepcopy
import csv
import math
from numbers import Real
import os
from pathlib import Path
import tempfile


SOURCE_IMAGES = 6000
VALID_IMAGES = 4000
LOSS_NAMES = ('total', 'giou', 'cls', 'l1', 'region')
PATH_FIELDS = ('python', 'data', 'manifest', 'train_list', 'weights', 'clear_reference',
               'test_root', 'output', 'log', 'lock_file', 'protocol_file')
CONFIG_FIELDS = frozenset(PATH_FIELDS) | frozenset({
    'version', 'profile', 'configuration', 'initialization', 'epochs', 'batch',
    'workers', 'device', 'imgsz', 'seed', 'schedule_seed', 'lr', 'lrf',
    'warmup_updates', 'weight_decay', 'gradient_clip', 'amp', 'initial_amp_scale',
    'val_batch', 'eval_every_epochs', 'stop_policy', 'patience', 'min_epochs',
    'min_delta', 'clear_delta', 'min_weather_gain', 'max_weather_drawdown',
    'max_batch_attempts', 'max_skip_ratio', 'checkpoint_interval_updates',
    'save_period_epochs', 'session_wall_hours', 'minimum_free_gpu_mb',
    'minimum_free_disk_gb',
})
VALID_CONFIG_KEYS = CONFIG_FIELDS
FIELDS = CONFIG_FIELDS


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _mapping(value, name):
    _require(isinstance(value, dict), f'{name} must be a mapping')
    return value


def _integer(value, name, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum
             and (maximum is None or value <= maximum), f'Invalid {name}')
    return value


def _number(value, name, minimum=None, maximum=None, positive=False):
    _require(isinstance(value, Real) and not isinstance(value, bool), f'Invalid {name}')
    value = float(value)
    _require(math.isfinite(value) and (not positive or value > 0)
             and (minimum is None or value >= minimum)
             and (maximum is None or value <= maximum), f'Invalid {name}')
    return value


def _exact_fields(value, fields, name):
    _mapping(value, name)
    unknown, missing = set(value) - set(fields), set(fields) - set(value)
    _require(not unknown, f'Unknown {name} fields: {sorted(map(str, unknown))}')
    _require(not missing, f'Missing {name} fields: {sorted(missing)}')


def validate_formal_config(config):
    """Validate all declared fields without reading paths or changing the input.

    Small positive horizons and CPU devices support private controller tests;
    production launchers additionally bind the user-approved 300-epoch recipe.
    The formal profile always uses fixed epochs. The reusable stopper below
    supports explicit development-only early stopping independently.
    """
    _exact_fields(config, CONFIG_FIELDS, 'configuration')
    for key in PATH_FIELDS:
        _require(isinstance(config[key], str) and bool(config[key].strip()),
                 f'{key} must be a nonempty path string')
    _require(type(config['version']) is int and config['version'] == 1, 'Invalid version')
    _require(config['profile'] == 'baseline_formal_v1', 'Invalid formal profile')
    _require(config['configuration'] == 'baseline', 'Only baseline configuration is qualified')
    _require(config['initialization'] == 'b0', 'Only common B0 initialization is qualified')
    epochs = _integer(config['epochs'], 'epochs', 1)
    batch = _integer(config['batch'], 'batch', 1, SOURCE_IMAGES)
    _require(SOURCE_IMAGES % batch == 0, 'batch must divide the 6000 source images')
    _require(type(config['workers']) is int and config['workers'] == 0, 'workers must be 0')
    _require(type(config['imgsz']) is int and config['imgsz'] == 640, 'imgsz must be 640')
    device = config['device']
    _require(isinstance(device, str) and (device == 'cpu' or device.isdecimal()),
             'device must be cpu or one numeric GPU ID string')
    for key in ('seed', 'schedule_seed'):
        _integer(config[key], key, 0, 2**32 - 1)
    _number(config['lr'], 'lr', positive=True, maximum=1.)
    _number(config['lrf'], 'lrf', positive=True, maximum=1.)
    _integer(config['warmup_updates'], 'warmup_updates', 1,
             epochs * (SOURCE_IMAGES // batch) - 1)
    _number(config['weight_decay'], 'weight_decay', minimum=0.)
    _number(config['gradient_clip'], 'gradient_clip', positive=True)
    _require(type(config['amp']) is bool, 'amp must be boolean')
    _number(config['initial_amp_scale'], 'initial_amp_scale', positive=True)
    _integer(config['val_batch'], 'val_batch', 1, VALID_IMAGES)
    _require(type(config['eval_every_epochs']) is int and config['eval_every_epochs'] == 1,
             'eval_every_epochs must be 1 for complete epoch validation records')
    _require(config['stop_policy'] == 'fixed_epochs', 'Formal profile requires fixed_epochs')
    _integer(config['patience'], 'patience', 1)
    _integer(config['min_epochs'], 'min_epochs', 1, epochs)
    for key in ('min_delta', 'clear_delta', 'min_weather_gain', 'max_weather_drawdown'):
        _number(config[key], key, minimum=0., maximum=1.)
    _integer(config['max_batch_attempts'], 'max_batch_attempts', 1)
    ratio = _number(config['max_skip_ratio'], 'max_skip_ratio', minimum=0.)
    _require(ratio < 1., 'max_skip_ratio must be less than 1')
    for key in ('checkpoint_interval_updates', 'save_period_epochs', 'minimum_free_gpu_mb'):
        _integer(config[key], key, 1)
    if config['session_wall_hours'] is not None:
        _number(config['session_wall_hours'], 'session_wall_hours', positive=True)
    _number(config['minimum_free_disk_gb'], 'minimum_free_disk_gb', positive=True)
    return deepcopy(config)


def build_formal_protocol(config, renderer_version):
    """Derive the entire successful-update/LR horizon before the first update."""
    value = validate_formal_config(config)
    _require(isinstance(renderer_version, str) and renderer_version.strip(),
             'renderer_version must be a nonempty string')
    steps = SOURCE_IMAGES // value['batch']
    total = value['epochs'] * steps
    skips = math.floor(total * value['max_skip_ratio'])
    value.update(mode='online_weather_main', execution_profile='baseline_formal_v1',
        launch_config=None, renderer_version=renderer_version, steps_per_epoch=steps,
        total_updates=total, updates=total,
        eval_updates=list(range(steps, total + 1, steps)), gate_updates=[],
        max_skips=skips, attempt_cap=total + skips, max_wall_seconds=None,
        session_wall_seconds=(None if value['session_wall_hours'] is None
                              else float(value['session_wall_hours']) * 3600),
        smoke_updates=0, test_used=False,
        render_resolution='original source geometry before one native square resize to640')
    return value


class EpochAccumulator:
    """Image-weighted means over every successful batch in one source epoch."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.batches = self.images = 0
        self.sums = {name: 0. for name in LOSS_NAMES}

    def add(self, update, batch_images):
        _mapping(update, 'update')
        count = _integer(batch_images, 'batch_images', 1)
        _require('loss' in update and 'main_losses' in update, 'Missing batch loss values')
        items = update['main_losses']
        _require(isinstance(items, (list, tuple)) and len(items) == 4,
                 'main_losses must contain giou, cls, l1 and region')
        values = [_number(update['loss'], 'batch total loss')]
        values.extend(_number(item, 'batch main loss') for item in items)
        sums = {name: _number(self.sums[name] + value * count, f'accumulated {name}')
                for name, value in zip(LOSS_NAMES, values)}
        # Every check precedes mutation, including sum overflow checks.
        self.sums = sums
        self.batches += 1
        self.images += count

    def means(self):
        _require(self.batches > 0 and self.images > 0, 'Cannot average an empty epoch')
        return {name: value / self.images for name, value in self.sums.items()}

    def state_dict(self):
        return dict(version=1, batches=self.batches, images=self.images, sums=dict(self.sums))

    @classmethod
    def from_state_dict(cls, state):
        _exact_fields(state, ('version', 'batches', 'images', 'sums'), 'epoch accumulator')
        _require(type(state['version']) is int and state['version'] == 1,
                 'Invalid epoch accumulator version')
        batches = _integer(state['batches'], 'epoch batches')
        images = _integer(state['images'], 'epoch images')
        _require((batches == 0) == (images == 0) and images >= batches,
                 'Epoch accumulator counts disagree')
        _exact_fields(state['sums'], LOSS_NAMES, 'epoch sums')
        sums = {key: _number(state['sums'][key], f'epoch sum {key}') for key in LOSS_NAMES}
        _require(batches > 0 or all(value == 0. for value in sums.values()),
                 'Empty epoch has nonzero sums')
        instance = cls()
        instance.batches, instance.images, instance.sums = batches, images, sums
        return instance


class FormalStopper:
    """Sequential plateau diagnostics; fixed_epochs never ends a formal run."""
    STATE_FIELDS = frozenset(('version', 'stop_policy', 'patience', 'min_epochs',
                              'min_delta', 'last_epoch', 'best_epoch', 'best_weather',
                              'stale_epochs'))

    def __init__(self, *, stop_policy='fixed_epochs', patience=20, min_epochs=1,
                 min_delta=.0001):
        _require(stop_policy in ('fixed_epochs', 'early_stopping'), 'Invalid stop policy')
        self.stop_policy = stop_policy
        self.patience = _integer(patience, 'patience', 1)
        self.min_epochs = _integer(min_epochs, 'min_epochs', 1)
        self.min_delta = _number(min_delta, 'min_delta', minimum=0., maximum=1.)
        self.last_epoch = self.best_epoch = self.stale_epochs = 0
        self.best_weather = None

    def observe(self, epoch, weather, eligible):
        _integer(epoch, 'epoch', 1)
        _require(epoch == self.last_epoch + 1, 'Stopper epochs must be consecutive')
        score = _number(weather, 'weather AP', minimum=0., maximum=1.)
        _require(type(eligible) is bool, 'eligible must be boolean')
        improved = eligible and (self.best_weather is None
                                 or score > self.best_weather + self.min_delta)
        if improved:
            self.best_weather, self.best_epoch = score, epoch
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        self.last_epoch = epoch
        plateau = self.stale_epochs >= self.patience
        stop = self.stop_policy == 'early_stopping' and epoch >= self.min_epochs and plateau
        return dict(plateau=plateau, should_stop=stop, stale_epochs=self.stale_epochs,
                    best_epoch=self.best_epoch, best_weather=self.best_weather,
                    status='early_stopped' if stop else 'running')

    def state_dict(self):
        return dict(version=1, stop_policy=self.stop_policy, patience=self.patience,
                    min_epochs=self.min_epochs, min_delta=self.min_delta,
                    last_epoch=self.last_epoch, best_epoch=self.best_epoch,
                    best_weather=self.best_weather, stale_epochs=self.stale_epochs)

    @classmethod
    def from_state_dict(cls, state):
        _exact_fields(state, cls.STATE_FIELDS, 'stopper')
        _require(type(state['version']) is int and state['version'] == 1,
                 'Invalid stopper version')
        instance = cls(**{key: state[key] for key in
                         ('stop_policy', 'patience', 'min_epochs', 'min_delta')})
        last = _integer(state['last_epoch'], 'last_epoch')
        best = _integer(state['best_epoch'], 'best_epoch', 0, last)
        stale = _integer(state['stale_epochs'], 'stale_epochs', 0, last)
        _require(stale == last - best, 'Stopper stale epochs disagree with best epoch')
        if best == 0:
            _require(state['best_weather'] is None, 'Empty stopper has a best score')
            score = None
        else:
            score = _number(state['best_weather'], 'best_weather', minimum=0., maximum=1.)
        instance.last_epoch, instance.best_epoch = last, best
        instance.stale_epochs, instance.best_weather = stale, score
        return instance


def _losses(values, name):
    _exact_fields(values, LOSS_NAMES, name)
    return {key: _number(values[key], f'{name}/{key}') for key in LOSS_NAMES}


def _metrics(values, name):
    _mapping(values, name)
    _require('metrics/mAP50-95(B)' in values, f'Missing {name} AP50:95')
    _require(all(isinstance(key, str) for key in values), f'Invalid {name} metric names')
    return {key: _number(value, f'{name}/{key}', minimum=0., maximum=1.)
            for key, value in values.items()}


def _csv_rows(epoch_history):
    _require(isinstance(epoch_history, (list, tuple)), 'epoch_history must be a sequence')
    rows, previous_step, previous_attempts, previous_elapsed = [], 0, 0, 0.
    physical_batch, expected_schema = None, None
    for expected_epoch, value in enumerate(epoch_history, start=1):
        _mapping(value, 'epoch row')
        required = ('epoch', 'step', 'train', 'train_batches', 'train_images', 'validation',
                    'counters', 'lr', 'elapsed_seconds', 'selection', 'stopper')
        _require(set(required).issubset(value), 'Missing epoch row fields')
        epoch = _integer(value['epoch'], 'epoch', 1)
        _require(epoch == expected_epoch, 'Epoch history must start at 1 and remain consecutive')
        images = _integer(value['train_images'], 'train_images', 1)
        batches = _integer(value['train_batches'], 'train_batches', 1)
        _require(images == SOURCE_IMAGES and images % batches == 0,
                 'Epoch must cover all 6000 source images in complete batches')
        batch = images // batches
        physical_batch = batch if physical_batch is None else physical_batch
        _require(batch == physical_batch, 'Physical batch changed within epoch history')
        step = _integer(value['step'], 'step', 1)
        _require(step == previous_step + batches, 'Epoch step does not match complete batch coverage')
        counters = value['counters']
        _exact_fields(counters, ('attempts', 'successes', 'skips', 'errors'), 'counters')
        for key, count in counters.items():
            _integer(count, f'counters/{key}')
        _require(counters['successes'] == step
                 and counters['attempts'] == sum(counters[key] for key in ('successes', 'skips', 'errors'))
                 and counters['attempts'] >= previous_attempts, 'Incomplete attempt/success accounting')
        validation = _mapping(value['validation'], 'validation')
        _require(validation.get('images') == VALID_IMAGES
                 and type(validation.get('images')) is int
                 and validation.get('validation_loss_images') == VALID_IMAGES
                 and type(validation.get('validation_loss_images')) is int,
                 'Validation loss/AP must cover all 4000 images')
        val_batches = _integer(validation.get('validation_batches'), 'validation_batches', 1, VALID_IMAGES)
        scope = validation.get('validation_loss_scope')
        _require(isinstance(scope, str) and scope.strip(), 'Missing validation loss scope')
        selection = _mapping(value['selection'], 'selection')
        _require(all(type(selection.get(key)) is bool for key in ('eligible', 'selected'))
                 and (not selection['selected'] or selection['eligible']), 'Invalid selection status')
        stopper = _mapping(value['stopper'], 'stopper decision')
        _require(all(type(stopper.get(key)) is bool for key in ('plateau', 'should_stop')),
                 'Invalid plateau/stop decision')
        _integer(stopper.get('stale_epochs'), 'stopper stale_epochs')
        _require(stopper.get('status') in ('running', 'early_stopped')
                 and (stopper['status'] == 'early_stopped') == stopper['should_stop'],
                 'Inconsistent stopper status')
        row = dict(epoch=epoch, step=step)
        row.update({f'train/{key}_loss': loss for key, loss in _losses(value['train'], 'train').items()})
        row.update({f'val/{key}_loss': loss for key, loss in
                    _losses(validation.get('validation_losses'), 'validation losses').items()})
        row.update(_metrics(validation.get('metrics'), 'validation'))
        groups = _mapping(validation.get('groups'), 'validation groups')
        expected_groups = dict(clear=1000, fog=1000, rain=1000, lowlight=1000, degraded=3000)
        _require(set(groups) == set(expected_groups), 'Incomplete validation condition groups')
        for group, count in expected_groups.items():
            result = _mapping(groups[group], f'group {group}')
            _require(type(result.get('images')) is int and result['images'] == count,
                     f'Incomplete {group} validation coverage')
            row.update({f'group/{group}/{key.removeprefix("metrics/")}': metric for key, metric in
                        _metrics(result.get('metrics'), f'group {group}').items()})
        elapsed = _number(value['elapsed_seconds'], 'elapsed_seconds', minimum=0.)
        _require(elapsed >= previous_elapsed, 'Elapsed experiment time regressed')
        row.update({'train/batches': batches, 'train/images': images, 'val/batches': val_batches,
                    'val/images': VALID_IMAGES, 'val/loss_scope': scope,
                    'lr': _number(value['lr'], 'lr', minimum=0.), 'elapsed_seconds': elapsed,
                    'selection/eligible': selection['eligible'], 'selection/selected': selection['selected'],
                    'stopper/plateau': stopper['plateau'], 'stopper/should_stop': stopper['should_stop'],
                    'stopper/stale_epochs': stopper['stale_epochs'], 'stopper/status': stopper['status']})
        row.update({f'counters/{key}': count for key, count in counters.items()})
        expected_schema = set(row) if expected_schema is None else expected_schema
        _require(set(row) == expected_schema, 'Metric schema changed within epoch history')
        rows.append(row)
        previous_step, previous_attempts, previous_elapsed = step, counters['attempts'], elapsed
    return rows


def write_epoch_results(output, epoch_history):
    """Atomically regenerate complete-epoch CSV from authoritative checkpoint history.

    Validate the entire history first, so malformed/incomplete records cannot
    replace an existing CSV or create a misleading new experiment directory.
    """
    rows = _csv_rows(epoch_history)
    fields = list(rows[0]) if rows else ['epoch', 'step', *[f'train/{key}_loss' for key in LOSS_NAMES],
                                       *[f'val/{key}_loss' for key in LOSS_NAMES]]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target, temporary = output / 'results.csv', None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8-sig', newline='',
                                         dir=output, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return target
