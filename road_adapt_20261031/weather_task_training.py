"""Separately versioned ImageNet R18-vd weather task execution and exact resume.

Preparation remains CPU/read-only in weather_task_assets. Only run_weather_task
constructs training state, holds the sleep request, or executes optimizer steps.
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import time

from weather_formal_training import (_atomic_formal_checkpoint, _copy_atomic,
                                     _repair_batch_log, _retry_permissions)


TASK_STATE_VERSION = 2
RESUMABLE = {'running', 'paused_session', 'paused_user_interrupt', 'paused_development'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_task_assets(protocol):
    """Keep the launcher's existing import seam; all checks stay CPU/read-only."""
    from weather_task_assets import check_task_assets as check
    return check(protocol)


def build_task_optimizer(model, protocol):
    """AdamW with explicit 0..7 backbone scaling and no bias/norm decay."""
    import torch
    norms = tuple(value for name, value in vars(torch.nn).items()
                  if 'Norm' in name and isinstance(value, type)
                  and issubclass(value, torch.nn.Module))
    groups = {}
    seen = set()
    for module_name, module in model.named_modules():
        for parameter_name, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            name = f'{module_name}.{parameter_name}' if module_name else parameter_name
            parts = name.split('.')
            backbone = len(parts) > 2 and parts[0] == 'model' and parts[1].isdigit() and int(parts[1]) < 8
            scale = protocol['backbone_lr_scale'] if backbone else 1.
            # MultiheadAttention owns ``in_proj_bias`` directly rather than a
            # child Linear's ``bias``; it follows the same no-decay policy.
            decay = 0. if parameter_name.endswith('bias') or isinstance(module, norms) else protocol['weight_decay']
            key = (scale, decay)
            groups.setdefault(key, dict(params=[], lr=protocol['lr'] * scale,
                                        lr_scale=scale, weight_decay=decay))['params'].append(parameter)
    _require(seen == {id(p) for p in model.parameters() if p.requires_grad}, 'Optimizer parameter inventory differs')
    return torch.optim.AdamW(list(groups.values()), lr=protocol['lr'], betas=(.9, .999))


def _model_metadata(model):
    import torch
    value = {key: deepcopy(getattr(model, key)) for key in
             ('yaml', 'names', 'nc', 'weather_task_initialization', 'consistency_enabled') if hasattr(model, key)}
    if hasattr(model, 'args'):
        value['args'] = deepcopy(model.args if isinstance(model.args, dict) else vars(model.args))
    value['batch_norm'] = {name: dict(eps=layer.eps, momentum=layer.momentum,
                                     affine=layer.affine, track_running_stats=layer.track_running_stats)
                           for name, layer in model.named_modules()
                           if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)}
    return value


def _restore_bn_metadata(model):
    from weather_task_initialization import restore_r18vd_bn_metadata
    restore_r18vd_bn_metadata(model)


class NativeTaskRuntime:
    """Student owns trainable state; the optional old-B0 teacher stays external."""
    def __init__(self, protocol):
        import random
        import numpy as np
        import torch
        import yaml
        from ultralytics.cfg import get_cfg
        from ultralytics.utils.torch_utils import ModelEMA
        from weather_hfc_training import WeatherHFCTrainer
        from weather_task_data import WeatherTaskDataset
        from weather_task_initialization import initialize_student
        data = yaml.safe_load(Path(protocol['data']).read_text(encoding='utf-8-sig'))
        _require(isinstance(data, dict) and 'test' not in data, 'Task development YAML must exclude test')
        names = data.get('names')
        names = dict(enumerate(names)) if isinstance(names, list) else names
        _require(isinstance(names, dict) and set(names) == set(range(7)), 'Task requires seven explicit class names')
        self.protocol = deepcopy(protocol)
        self.hyp = get_cfg(overrides=dict(imgsz=protocol['imgsz'], batch=protocol['batch'],
            workers=0, rect=False, cache=False, multi_scale=False, **protocol['geometry']))
        self.dataset = WeatherTaskDataset(protocol['manifest'], protocol['train_list'],
            imgsz=protocol['imgsz'], schedule_seed=protocol['schedule_seed'],
            augment_seed=protocol['seed'], geometry=protocol['geometry'], load_reference=protocol['use_c'])
        _require(len(self.dataset) == protocol['source_images'] == 6000, 'Task needs all 6000 distinct train sources')
        random.seed(protocol['seed']); np.random.seed(protocol['seed']); torch.manual_seed(protocol['seed'])
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        self.device = torch.device('cpu' if protocol['device'] == 'cpu' else 'cuda:' + protocol['device'])
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(protocol['seed'])
        self.model = initialize_student(protocol['configuration'], protocol['common_init'])
        self.model.names, self.model.nc, self.model.args = deepcopy(names), 7, self.hyp
        self.model.requires_grad_(True).to(self.device).float().train()
        _restore_bn_metadata(self.model)
        self.teacher = None
        if protocol['use_c']:
            self.teacher = WeatherHFCTrainer._load_local_model(protocol['teacher_checkpoint'])
            _require(not any(self.teacher.yaml.get('weather_hfc', {}).values()), 'Teacher must be unchanged original-image B0')
            _require(self.teacher.nc == 7, 'Teacher must contain seven original-image classes')
            self.teacher.to(self.device).float().requires_grad_(False).eval()
        self.ema = ModelEMA(self.model, decay=protocol['ema_decay'], tau=protocol['ema_tau'])
        _restore_bn_metadata(self.ema.ema)
        self.optimizer = build_task_optimizer(self.model, protocol)
        self.scaler = torch.cuda.amp.GradScaler(init_scale=protocol['initial_amp_scale'],
            enabled=protocol['amp'] and self.device.type == 'cuda')
        self.validation = None
        self._assert_teacher_external()

    def _assert_teacher_external(self):
        if self.teacher is None:
            return
        teacher_ids = {id(p) for p in self.teacher.parameters()}
        _require(not self.teacher.training and not any(p.requires_grad for p in self.teacher.parameters()),
                 'Teacher must remain frozen in eval mode')
        _require(not teacher_ids.intersection(id(p) for p in self.model.parameters())
                 and not teacher_ids.intersection(id(p) for p in self.ema.ema.parameters())
                 and not teacher_ids.intersection(id(p) for g in self.optimizer.param_groups for p in g['params']),
                 'Teacher leaked into student, EMA or optimizer')
        _require(not any('teacher' in key for key in self.model.state_dict()), 'Teacher leaked into student checkpoint')

    def prepare_batch(self, stream):
        import torch
        from weather_hfc_training import fused_p3_features
        self.dataset.set_epoch(stream.epoch)
        batch = self.dataset.collate_fn([self.dataset[index] for index in stream.indices()])
        batch['img'] = batch['img'].to(self.device, non_blocking=True).float() / 255.
        if self.protocol['use_c']:
            _require(self.teacher is not None and 'img_ref' in batch, 'C requires clear references and its external teacher')
            batch['img_ref'] = batch['img_ref'].to(self.device, non_blocking=True).float() / 255.
            _require(batch['img_ref'].shape == batch['img'].shape, 'Student/reference geometry differs')
            self._assert_teacher_external()
            with torch.no_grad():
                batch['reference_features'] = fused_p3_features(self.teacher, batch['img_ref']).detach()
        return batch

    def update(self, stream, counters, rate, protocol):
        from weather_online_training import perform_update
        from weather_task_protocol import consistency_weight
        batch = self.prepare_batch(stream)
        self.model.consistency_weight = consistency_weight(protocol, counters.successes)
        for group in self.optimizer.param_groups:
            group['lr'] = rate * group['lr_scale']
        return perform_update(self.model, batch, self.optimizer, self.scaler, self.ema, counters,
            amp=protocol['amp'] and self.device.type == 'cuda', max_attempts=protocol['max_batch_attempts'],
            attempt_cap=protocol['attempt_cap'], max_skips=protocol['max_skips'], clip=protocol['gradient_clip'])

    def evaluate(self):
        from formal_validation import FormalOnlineValidation
        if self.validation is None:
            p = self.protocol
            self.validation = FormalOnlineValidation(p['data'], p['manifest'], self.device,
                batch=p['val_batch'], save_dir=Path(p['output']) / 'validation')
        return self.validation.evaluate(self.ema.ema)


def _validate_task_state(saved, protocol, *, smoke=False):
    from formal_training_protocol import EpochAccumulator, FormalStopper, _csv_rows
    from weather_online_training import EpochBatchStream, RunCounters, learning_rate
    from weather_task_protocol import TaskWeatherSelection, validate_resume_protocol
    _require(saved.get('version') == TASK_STATE_VERSION and saved.get('status') in RESUMABLE,
             'Cannot resume completed, failed or foreign task checkpoints')
    if smoke:
        _require(protocol.get('execution_profile') == 'weather_task_smoke_v2'
                 and saved.get('protocol') == protocol, 'Smoke protocol changed')
    else:
        validate_resume_protocol(saved, protocol)
    task = saved.get('task', {})
    _require(task.get('version') == TASK_STATE_VERSION, 'Foreign task controller version')
    counters = RunCounters(); counters.load_state_dict(saved['counters'])
    stream = EpochBatchStream(protocol['source_images'], protocol['batch'], protocol['seed'])
    stream.load_state_dict(saved['stream'])
    meter = EpochAccumulator.from_state_dict(task['epoch_accumulator'])
    stopper = FormalStopper.from_state_dict(task['stopper'])
    selection = TaskWeatherSelection.from_state_dict(saved['selection'])
    _require(all(stopper.state_dict()[key] == protocol[key] for key in
                 ('stop_policy', 'patience', 'min_epochs', 'min_delta')), 'Stopper policy changed')
    rows, history, phase = task['epoch_history'], saved['history'], task['phase']
    _require(isinstance(rows, list) and isinstance(history, list) and len(rows) == len(history), 'Task history differs')
    _require(phase in {'training', 'pending_validation'}, 'Invalid task phase')
    steps = stream.epoch * protocol['steps_per_epoch'] + stream.batch_position
    _require(counters.successes == steps == saved['ema_updates'] == task['batch_log_rows']
             and steps <= protocol['total_updates'], 'Task cursor/update/EMA differs')
    if smoke:
        _require(not rows and not history and selection.best is None and stopper.last_epoch == 0
                 and stream.epoch == 0 and phase == 'training'
                 and meter.batches == stream.batch_position
                 and meter.images == stream.batch_position * protocol['batch']
                 and steps <= protocol['smoke_updates'], 'Smoke cannot contain formal epochs or validation')
    else:
        if phase == 'training':
            _require(stream.epoch == len(rows) and meter.batches == stream.batch_position
                     and meter.images == stream.batch_position * protocol['batch'], 'Partial epoch accumulator differs')
        else:
            _require(stream.epoch == len(rows) + 1 and stream.batch_position == 0
                     and meter.images == protocol['source_images']
                     and meter.batches == protocol['steps_per_epoch'], 'Pending validation coverage differs')
        _csv_rows(rows)
        replay = TaskWeatherSelection()
        for index, (row, entry) in enumerate(zip(rows, history), 1):
            _require(row['epoch'] == entry['epoch'] == index
                     and row['step'] == entry['step'] == index * protocol['steps_per_epoch']
                     and row['validation'] == {k: v for k, v in entry.items() if k not in {'epoch', 'step', 'selection'}},
                     'Validation/epoch history differs')
            decision = replay.observe(entry['step'], row['validation'])
            _require(decision == row['selection'] == entry['selection'], 'Selection decision differs from weather metrics')
        _require(replay.state_dict() == selection.state_dict(), 'Saved selection differs from trained history')
        _require(stopper.last_epoch == len(rows), 'Stopper cursor differs from history')
    expected_lr = learning_rate(steps, protocol['total_updates'], protocol['lr'], protocol['lrf'],
                               protocol['warmup_updates']) if steps else None
    _require(task.get('last_lr') == expected_lr, 'Saved LR differs from fixed full-training horizon')
    _require(saved.get('full_config') == protocol, 'Full frozen configuration differs')
    return meter, stopper, selection


def _snapshot(runtime, stream, counters, state, protocol, frozen, elapsed, status):
    from weather_online_training import capture_rng
    return dict(version=TASK_STATE_VERSION, model=deepcopy(runtime.model).cpu().float(),
        ema=deepcopy(runtime.ema.ema).cpu().float(), ema_updates=int(runtime.ema.updates),
        model_metadata=_model_metadata(runtime.model), ema_metadata=_model_metadata(runtime.ema.ema),
        model_consistency_weight=getattr(runtime.model, 'consistency_weight', None),
        optimizer=deepcopy(runtime.optimizer.state_dict()), scaler=deepcopy(runtime.scaler.state_dict()),
        stream=stream.state_dict(), counters=counters.state_dict(), rng=capture_rng(),
        selection=state['selection'].state_dict(), history=deepcopy(state['history']),
        task=dict(version=TASK_STATE_VERSION, phase=state['phase'],
            epoch_accumulator=state['meter'].state_dict(), epoch_history=deepcopy(state['epoch_history']),
            stopper=state['stopper'].state_dict(), last_lr=state['last_lr'], batch_log_rows=counters.successes),
        protocol=deepcopy(protocol), full_config=deepcopy(protocol), frozen_inputs=deepcopy(frozen),
        elapsed_wall_seconds=float(elapsed), status=status, teacher_included=False)


def _restore(runtime, saved, stream, counters):
    from weather_online_training import restore_rng
    for name, model in (('model', runtime.model), ('ema', runtime.ema.ema)):
        _restore_bn_metadata(model)
        _require(_model_metadata(model) == saved[name + '_metadata'], 'Student/EMA metadata changed before resume')
        _require(_model_metadata(saved[name]) == saved[name + '_metadata'], 'Checkpoint model metadata differs')
        model.load_state_dict(saved[name].float().state_dict(), strict=True)
        _restore_bn_metadata(model)
        _require(_model_metadata(model) == saved[name + '_metadata'], 'Student/EMA metadata parity failed')
    if saved['model_consistency_weight'] is not None:
        runtime.model.consistency_weight = saved['model_consistency_weight']
    runtime.optimizer.load_state_dict(saved['optimizer'])
    runtime.scaler.load_state_dict(saved['scaler'])
    runtime.ema.updates = saved['ema_updates']
    stream.load_state_dict(saved['stream']); counters.load_state_dict(saved['counters'])
    if hasattr(runtime, '_assert_teacher_external'):
        runtime._assert_teacher_external()
    restore_rng(saved['rng'])


def _execute_task(protocol, frozen, runtime, saved=None, *, verify=None,
                  clock=time.monotonic, stop_after_updates=None, smoke=False):
    """Private controller seam: injected tiny runtime tests never change a launch recipe."""
    import torch
    from formal_training_protocol import EpochAccumulator, FormalStopper, write_epoch_results
    from weather_online_training import EpochBatchStream, RunCounters, UnsafeUpdateError, atomic_json, learning_rate
    from weather_task_protocol import TaskWeatherSelection
    if verify is None:
        from weather_task_assets import verify_task_frozen
        verify = verify_task_frozen
    output = Path(protocol['output'])
    stream = EpochBatchStream(protocol['source_images'], protocol['batch'], protocol['seed'])
    counters = RunCounters()
    state = dict(phase='training', meter=EpochAccumulator(), stopper=FormalStopper(
        **{k: protocol[k] for k in ('stop_policy', 'patience', 'min_epochs', 'min_delta')}),
        selection=TaskWeatherSelection(), history=[], epoch_history=[], last_lr=None)
    elapsed_before = 0.
    if saved is not None:
        _require(saved.get('frozen_inputs') == frozen, 'Frozen task inputs changed')
        meter, stopper, selection = _validate_task_state(saved, protocol, smoke=smoke)
        _restore(runtime, saved, stream, counters)
        state.update(phase=saved['task']['phase'], meter=meter, stopper=stopper, selection=selection,
            history=deepcopy(saved['history']), epoch_history=deepcopy(saved['task']['epoch_history']),
            last_lr=saved['task']['last_lr'])
        elapsed_before = saved['elapsed_wall_seconds']
        _repair_batch_log(output / 'batches.jsonl', counters.successes, meter, protocol['batch'])
        if not smoke:
            write_epoch_results(output, state['epoch_history'])
    else:
        _require(not output.exists(), 'Fresh task output must not already exist')
        output.mkdir(parents=True)
        if not smoke:
            write_epoch_results(output, [])
    limit = protocol['smoke_updates'] if smoke else protocol['total_updates']
    _require(not smoke or (2 <= limit <= 4 and limit < protocol['steps_per_epoch']), 'Smoke must stay within epoch zero')
    if stop_after_updates is not None:
        _require(type(stop_after_updates) is int and counters.successes < stop_after_updates <= limit,
                 'Private pause must advance inside the fixed horizon')
    started = clock()
    def elapsed():
        return elapsed_before + clock() - started
    report = dict(status='running', protocol=deepcopy(protocol), task_state_version=TASK_STATE_VERSION,
                  teacher_included=False, test_used=False)
    log = (output / 'batches.jsonl').open('a', encoding='utf-8', buffering=1)

    def record(status):
        report.update(status=status, counters=counters.state_dict(), stream=stream.state_dict(),
            elapsed_wall_seconds=elapsed(), phase=state['phase'],
            history=deepcopy(state['history']), epoch_history=deepcopy(state['epoch_history']),
            selection=state['selection'].state_dict(), completed_epochs=len(state['epoch_history']),
            budget_completed=status == 'completed')
        _retry_permissions(lambda: atomic_json(output / 'run_state.json', report))

    def checkpoint(status):
        log.flush(); os.fsync(log.fileno())
        value = _snapshot(runtime, stream, counters, state, protocol, frozen, elapsed(), status)
        try:
            _validate_task_state(dict(value, status='running'), protocol, smoke=smoke)
        except (ValueError, KeyError, TypeError) as exc:
            raise UnsafeUpdateError('Incomplete task transaction; previous safe checkpoint preserved') from exc
        _atomic_formal_checkpoint(output / 'last.pt', value)

    def recover_best():
        best = state['selection'].best
        if best is None:
            return
        candidate = output / 'selected_checkpoint.pt'
        matching = False
        if candidate.is_file():
            value = torch.load(candidate, map_location='cpu', weights_only=False)
            matching = (value.get('version') == TASK_STATE_VERSION and value.get('protocol') == protocol
                and value.get('frozen_inputs') == frozen and value.get('selection', {}).get('best') == best
                and value.get('counters', {}).get('successes') == best['step'])
            del value
        if not matching:
            _require(best['step'] == counters.successes and state['history'][-1]['step'] == best['step'],
                     'Selected task checkpoint is absent or differs from committed best')
            _copy_atomic(output / 'last.pt', candidate)
        _copy_atomic(candidate, output / 'best.pt')

    def finish_epoch():
        nonlocal state
        measured = runtime.evaluate()
        selection = deepcopy(state['selection'])
        decision = selection.observe(counters.successes, measured)
        stopper = FormalStopper.from_state_dict(state['stopper'].state_dict())
        stopping = stopper.observe(stream.epoch, decision['weather'], True)
        _require(not stopping['should_stop'], 'Task protocol must complete its fixed 300-epoch horizon')
        entry = dict(step=counters.successes, epoch=stream.epoch, selection=decision, **measured)
        row = dict(epoch=stream.epoch, step=counters.successes, train=state['meter'].means(),
            train_batches=state['meter'].batches, train_images=state['meter'].images,
            validation=deepcopy(measured), counters=counters.state_dict(), lr=state['last_lr'],
            elapsed_seconds=elapsed(), selection=decision, stopper=stopping)
        state = dict(state, phase='training', meter=EpochAccumulator(), selection=selection, stopper=stopper,
            epoch_history=[*state['epoch_history'], row], history=[*state['history'], entry])
        checkpoint('running')
        if decision['selected']:
            _copy_atomic(output / 'last.pt', output / 'selected_checkpoint.pt')
            _copy_atomic(output / 'selected_checkpoint.pt', output / 'best.pt')
        if stream.epoch % protocol['save_period_epochs'] == 0 or stream.epoch == protocol['epochs']:
            _copy_atomic(output / 'last.pt', output / 'checkpoints' / f'epoch_{stream.epoch:04}.pt')
        write_epoch_results(output, state['epoch_history']); record('running')
        print('WEATHER_TASK_EPOCH ' + json.dumps(row, allow_nan=False), flush=True)

    status, unsafe = 'running', False
    try:
        if saved is None:
            checkpoint('running')
        if not smoke:
            recover_best()
            if state['phase'] == 'pending_validation':
                finish_epoch()
        while counters.successes < limit:
            rate = learning_rate(counters.successes + 1, protocol['total_updates'], protocol['lr'],
                                 protocol['lrf'], protocol['warmup_updates'])
            unsafe = True
            actual = runtime.update(stream, counters, rate, protocol)
            meter = EpochAccumulator.from_state_dict(state['meter'].state_dict())
            meter.add(actual, protocol['batch'])
            stream.advance()
            phase = 'pending_validation' if stream.batch_position == 0 else 'training'
            row = dict(step=counters.successes, batch_position=stream.batch_position, lr=rate,
                       counters=counters.state_dict(), **actual)
            if not smoke:
                row['epoch'] = stream.epoch if phase == 'pending_validation' else stream.epoch + 1
            log.write(json.dumps(row, allow_nan=False) + '\n'); log.flush()
            state = dict(state, meter=meter, phase=phase, last_lr=rate)
            unsafe = False
            if counters.successes % protocol['checkpoint_interval_updates'] == 0 or phase == 'pending_validation':
                checkpoint('running'); record('running')
            if counters.successes == 1 or counters.successes % 64 == 0:
                print('WEATHER_TASK_PROGRESS ' + json.dumps(row, allow_nan=False), flush=True)
            if stop_after_updates is not None and counters.successes >= stop_after_updates:
                status = 'paused_development'; break
            if phase == 'pending_validation' and not smoke:
                finish_epoch()
        if status == 'running':
            if smoke:
                status = 'smoke_completed'
            else:
                _require(len(state['epoch_history']) == protocol['epochs'] and state['phase'] == 'training',
                         'Full update budget lacks final completed epoch validation')
                status = 'completed'
        checkpoint(status); record(status)
    except BaseException as exc:
        report['error'] = dict(type=type(exc).__name__, message=str(exc))
        status = 'paused_user_interrupt' if isinstance(exc, KeyboardInterrupt) else 'failed'
        if isinstance(exc, KeyboardInterrupt) and not unsafe and not isinstance(exc, UnsafeUpdateError):
            try:
                checkpoint(status)
            except BaseException:
                report['previous_safe_checkpoint_preserved'] = True
        else:
            report['previous_safe_checkpoint_preserved'] = True
        record(status)
        raise
    finally:
        log.close()
        try:
            verify(frozen)
        except BaseException as exc:
            report['integrity'] = dict(passed=False, error_type=type(exc).__name__, message=str(exc))
            record('integrity_failed')
            raise
        else:
            report['integrity'] = dict(passed=True, files=len(frozen))
            record(status)
    print('WEATHER_TASK_FINISHED ' + json.dumps(dict(status=status, counters=counters.state_dict(),
        completed_epochs=len(state['epoch_history']), output=str(output)), allow_nan=False), flush=True)
    return report


def run_weather_task(protocol, config_path, resume=None, smoke_updates=None, *, runtime_factory=None):
    """Public runner accepts only a validated immutable v2 launch protocol."""
    import gc
    import torch
    from weather_online_training import prevent_sleep
    from weather_task_assets import freeze_task_inputs
    from weather_task_protocol import CONFIG_FIELDS, build_task_protocol
    protocol = deepcopy(protocol)
    smoke = protocol.get('execution_profile') == 'weather_task_smoke_v2'
    canonical = build_task_protocol({key: protocol[key] for key in CONFIG_FIELDS})
    if smoke:
        _require(type(smoke_updates) is int and 2 <= smoke_updates <= 4
                 and protocol.get('smoke_updates') == smoke_updates and resume is None,
                 'Smoke requires an isolated 2..4-update execution')
        canonical.update(execution_profile='weather_task_smoke_v2', smoke_updates=smoke_updates)
    else:
        _require(smoke_updates is None, 'Smoke flag requires isolated smoke profile')
    _require(protocol == canonical, 'Task protocol differs from its registered fixed recipe')
    protocol['launch_config'] = str(Path(config_path).resolve())
    output = Path(protocol['output']).resolve()
    saved = None
    if resume is not None:
        _require(Path(resume).resolve() == output / 'last.pt', 'Task resume must use configured output/last.pt')
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        _validate_task_state(saved, protocol)
        frozen = saved['frozen_inputs']
        # A fresh freeze validates metadata and hashes all assets plus source
        # files. Comparing the complete inventory also detects added inputs.
        _require(freeze_task_inputs(protocol, config_path) == frozen, 'Task input inventory changed before resume')
    else:
        _require(not output.exists(), 'Task output already exists; explicit eligible resume is required')
        frozen = freeze_task_inputs(protocol, config_path)
    factory = runtime_factory or NativeTaskRuntime
    with prevent_sleep():
        runtime = factory(protocol)
        if not smoke:
            return _execute_task(protocol, frozen, runtime, saved)
        # Prove exact round-trip through a fresh runtime inside the private smoke
        # folder. The fixed 225000-update LR horizon is retained in both halves.
        _execute_task(protocol, frozen, runtime, stop_after_updates=1, smoke=True)
        del runtime
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        saved = torch.load(output / 'last.pt', map_location='cpu', weights_only=False)
        runtime = factory(protocol)
        result = _execute_task(protocol, frozen, runtime, saved, smoke=True)
        result['resume_roundtrip_passed'] = True
        from weather_online_training import atomic_json
        atomic_json(output / 'run_state.json', result)
        return result
