"""Full-epoch weather baseline with recoverable loss accounting.

The old bounded online runner is intentionally unchanged. This module uses its
numerical primitives, but owns a separately versioned full-epoch run state.
"""
from copy import deepcopy
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time


FORMAL_STATE_VERSION = 1
RESUMABLE_STATUSES = {'running', 'paused_session', 'paused_user_interrupt', 'paused_development'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _retry_permissions(action):
    # Windows indexers/scanners can briefly hold a checkpoint without delete
    # sharing. Retry the same atomic operation, never remove the previous file.
    for attempt in range(6):
        try:
            return action()
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * (2 ** attempt))


def _atomic_formal_checkpoint(path, value):
    import tempfile
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            torch.save(value, stream)
            stream.flush(); os.fsync(stream.fileno())
        _retry_permissions(lambda: os.replace(temporary, path))
    finally:
        if temporary.exists():
            _retry_permissions(temporary.unlink)


def _copy_atomic(source, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp')
    try:
        _retry_permissions(lambda: shutil.copyfile(source, temporary))
        _retry_permissions(lambda: os.replace(temporary, target))
    finally:
        if temporary.exists():
            temporary.unlink()


def _repair_batch_log(path, committed, meter=None, batch=None):
    """Retain exactly the checkpoint's prefix; preserve uncommitted crash tails."""
    path = Path(path)
    if not path.exists():
        _require(committed == 0, 'Committed batch log is missing')
        return
    lines = path.read_bytes().splitlines(keepends=True)
    _require(len(lines) >= committed, 'Batch log is shorter than committed checkpoint')
    from formal_training_protocol import EpochAccumulator
    replay = EpochAccumulator()
    for expected, line in enumerate(lines[:committed], 1):
        try:
            row = json.loads(line)
        except (ValueError, TypeError) as exc:
            raise ValueError('Invalid committed batch log row') from exc
        _require(row.get('step') == expected, 'Committed batch log steps differ')
        _require(row.get('counters', {}).get('successes') == expected,
                 'Committed batch log update counters differ')
        if meter is not None and expected > committed - meter.batches:
            replay.add(row, batch)
    if meter is not None:
        _require(replay.state_dict() == meter.state_dict(),
                 'Partial epoch loss accumulator differs from committed batch log')
    tail = b''.join(lines[committed:])
    if tail:
        archive = path.with_name(path.stem + f'.uncommitted-{time.time_ns()}.jsonl')
        archive.write_bytes(tail)
        temporary = path.with_name(path.name + '.repair.tmp')
        temporary.write_bytes(b''.join(lines[:committed]))
        _retry_permissions(lambda: os.replace(temporary, path))


def _formal_state(state):
    return dict(version=FORMAL_STATE_VERSION, phase=state['phase'],
        epoch_accumulator=state['meter'].state_dict(), epoch_history=deepcopy(state['epoch_history']),
        stopper=state['stopper'].state_dict(), last_lr=state['last_lr'],
        batch_log_rows=state['batch_log_rows'])


def _observe_trained_candidate(selection, step, measured):
    """Select among eligible trained weights even when all lose to the U0 anchor.

    U0 remains the reference for effect assessment, never a competitor that can
    suppress publication of a negative formal result. The bounded pilot's
    WeatherSelection semantics are intentionally left unchanged.
    """
    decision = selection.observe(step, measured)
    if decision['eligible'] and selection.best['step'] == 0:
        selection.best = dict(step=step, clear=decision['clear'], weather=decision['weather'],
                              result=deepcopy(measured))
        decision['selected'] = True
    return decision


def _validate_controller_state(saved, protocol):
    from formal_training_protocol import EpochAccumulator, FormalStopper
    from weather_online_training import EpochBatchStream, RunCounters, learning_rate
    _require(saved.get('version') == 1 and saved.get('status') in RESUMABLE_STATUSES,
             'Cannot resume completed, failed or foreign formal checkpoints')
    _require(saved.get('protocol') == protocol, 'Formal configuration or LR horizon changed')
    formal = saved.get('formal', {})
    _require(formal.get('version') == FORMAL_STATE_VERSION,
             'Old bounded checkpoints cannot be resumed as full-epoch experiments')
    counts = RunCounters()
    counts.load_state_dict(saved['counters'])
    stream = EpochBatchStream(6000, protocol['batch'], protocol['seed'])
    stream.load_state_dict(saved['stream'])
    meter = EpochAccumulator.from_state_dict(formal['epoch_accumulator'])
    stop = FormalStopper.from_state_dict(formal['stopper'])
    _require(all(stop.state_dict()[key] == protocol[key]
                 for key in ('stop_policy', 'patience', 'min_epochs', 'min_delta')),
             'Saved stopper policy differs from the frozen protocol')
    if saved.get('selection') is not None:
        selection_state = saved['selection']
        _require(isinstance(selection_state, dict) and all(
            isinstance(selection_state.get(saved_key), (int, float))
            and not isinstance(selection_state[saved_key], bool)
            and selection_state[saved_key] == protocol[protocol_key]
            for saved_key, protocol_key in (('clear_delta', 'clear_delta'),
                ('min_gain', 'min_weather_gain'), ('max_regression', 'max_weather_drawdown'))),
            'Saved selection margins differ from the frozen protocol')
    rows = formal['epoch_history']
    _require(isinstance(rows, list) and all(row['epoch'] == i for i, row in enumerate(rows, 1)),
             'Formal epoch history must be continuous')
    phase = formal.get('phase')
    _require(phase in {'training', 'pending_validation'}, 'Invalid formal controller phase')
    expected_steps = stream.epoch * protocol['steps_per_epoch'] + stream.batch_position
    _require(counts.successes == expected_steps == saved['ema_updates']
             and counts.successes <= protocol['total_updates'], 'Formal cursor/update/EMA differs')
    _require(formal.get('batch_log_rows') == counts.successes, 'Formal batch-log cursor differs')
    if phase == 'training':
        _require(stream.epoch == len(rows) and meter.batches == stream.batch_position
                 and meter.images == stream.batch_position * protocol['batch'],
                 'Partial epoch accumulator differs from the next-batch cursor')
    else:
        _require(stream.epoch == len(rows) + 1 and stream.batch_position == 0
                 and meter.images == 6000 and meter.batches == protocol['steps_per_epoch'],
                 'Pending validation does not have one complete unreported epoch')
    _require(stop.state_dict()['last_epoch'] == len(rows), 'Stopper differs from epoch history')
    history = saved.get('history')
    _require(isinstance(history, list), 'Invalid validation history')
    _require(len(history) == len(rows) + 1 if saved.get('selection') else
             not history and not rows and counts.successes == 0,
             'Initial reference or committed validation history differs')
    if history:
        _require(history[0].get('step') == 0 and all(
            history[i]['step'] == i * protocol['steps_per_epoch'] for i in range(1, len(history))),
            'Validation history differs from completed epochs')
        for row, entry in zip(rows, history[1:]):
            _require(row['step'] == entry['step'] and row['validation'] == {
                k: v for k, v in entry.items() if k not in {'step', 'epoch', 'selection'}},
                'CSV epoch validation differs from authoritative checkpoint history')
    expected_lr = (learning_rate(counts.successes, protocol['total_updates'], protocol['lr'],
        protocol['lrf'], protocol['warmup_updates']) if counts.successes else None)
    _require(formal.get('last_lr') == expected_lr, 'Saved LR does not match the fixed full horizon')
    return meter, stop


class _NativeRuntime:
    def __init__(self, protocol):
        import random
        import numpy as np
        import torch
        import yaml
        from formal_validation import FormalOnlineValidation
        from ultralytics.cfg import get_cfg
        from ultralytics.engine.trainer import BaseTrainer
        from ultralytics.utils.torch_utils import ModelEMA
        from weather_hfc_training import WeatherHFCModel, WeatherHFCTrainer
        from weather_online_training import OnlineWeatherDataset
        root = Path(__file__).resolve().parent
        config = yaml.safe_load(Path(protocol['data']).read_text(encoding='utf-8-sig'))
        _require('test' not in config, 'Formal development data must not expose test')
        self.hyp = get_cfg(overrides=dict(imgsz=640, batch=protocol['batch'], workers=0,
            rect=False, cache=False, multi_scale=False,
            **{key: 0. for key in ('hsv_h','hsv_s','hsv_v','mosaic','mixup','copy_paste',
                'degrees','translate','scale','shear','perspective','fliplr','flipud')}))
        self.dataset = OnlineWeatherDataset(manifest=protocol['manifest'], split='train',
            load_reference=False, schedule_seed=protocol['schedule_seed'],
            img_path=protocol['train_list'], imgsz=640, batch_size=protocol['batch'],
            augment=True, hyp=self.hyp, rect=False, cache=None, data=config)
        _require(len(self.dataset) == 6000, 'Expected 6000 distinct sources')
        random.seed(protocol['seed']); np.random.seed(protocol['seed']); torch.manual_seed(protocol['seed'])
        torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
        self.device = torch.device('cpu' if protocol['device'] == 'cpu' else 'cuda:' + protocol['device'])
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(protocol['seed'])
        source = WeatherHFCTrainer._load_local_model(protocol['weights'])
        self.model = WeatherHFCModel(str(root / 'ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml'),
            nc=7, verbose=False)
        self.model.load(source, verbose=False)
        self.model.names = source.names; self.model.nc = 7; self.model.args = self.hyp
        source_state, loaded_state = source.state_dict(), self.model.state_dict()
        _require(set(source_state) == set(loaded_state) and all(
            torch.equal(value, loaded_state[key]) for key, value in source_state.items()),
            'B0 baseline weight transfer is not invariant')
        del source, source_state, loaded_state
        gc.collect()
        self.model.requires_grad_(True).to(self.device).train()
        self.ema = ModelEMA(self.model)
        self.optimizer = BaseTrainer.build_optimizer(BaseTrainer.__new__(BaseTrainer), self.model,
            name='AdamW', lr=protocol['lr'], momentum=.9, decay=protocol['weight_decay'],
            iterations=protocol['total_updates'])
        self.scaler = torch.cuda.amp.GradScaler(init_scale=protocol['initial_amp_scale'],
            enabled=protocol['amp'] and self.device.type == 'cuda')
        self.validation = FormalOnlineValidation(protocol['data'], protocol['manifest'], self.device,
            batch=protocol['val_batch'], save_dir=Path(protocol['output']) / 'validation')

    def update(self, stream, counters, rate, protocol):
        from weather_online_training import perform_update
        self.dataset.set_epoch(stream.epoch)
        samples = [self.dataset[index] for index in stream.indices()]
        batch = self.dataset.collate_fn(samples)
        batch['img'] = batch['img'].to(self.device, non_blocking=True).float() / 255
        for group in self.optimizer.param_groups:
            group['lr'] = rate
        return perform_update(self.model, batch, self.optimizer, self.scaler, self.ema, counters,
            amp=protocol['amp'] and self.device.type == 'cuda',
            max_attempts=protocol['max_batch_attempts'], attempt_cap=protocol['attempt_cap'],
            max_skips=protocol['max_skips'], clip=protocol['gradient_clip'])

    def evaluate(self):
        return self.validation.evaluate(self.ema.ema)


def _execute_formal(protocol, frozen, common_ref, runtime, saved=None, *,
                    clock=time.monotonic, verify=None, stop_after_updates=None):
    """Controller seam for CPU state-machine tests; no alternate public recipe."""
    import torch
    from formal_training_protocol import EpochAccumulator, FormalStopper, write_epoch_results
    from weather_online_training import (EpochBatchStream, RunCounters, WeatherSelection,
        UnsafeUpdateError, atomic_json, make_checkpoint,
        restore_checkpoint, learning_rate, _verify_frozen)
    verify = _verify_frozen if verify is None else verify
    output = Path(protocol['output'])
    stream = EpochBatchStream(6000, protocol['batch'], protocol['seed'])
    counters = RunCounters()
    state = dict(phase='training', meter=EpochAccumulator(),
        stopper=FormalStopper(stop_policy=protocol['stop_policy'], patience=protocol['patience'],
            min_epochs=protocol['min_epochs'], min_delta=protocol['min_delta']),
        epoch_history=[], history=[], selection=None, last_lr=None, batch_log_rows=0)
    elapsed_before = 0.
    if saved is not None:
        _require(saved.get('frozen') == frozen, 'Frozen formal inputs changed')
        meter, stopper = _validate_controller_state(saved, protocol)
        selection = restore_checkpoint(saved, runtime.model, runtime.ema, runtime.optimizer,
            runtime.scaler, stream, counters)
        if selection is not None:
            _require(selection.clear_reference == WeatherSelection.scores(common_ref['reference'])[0],
                     'Shared original-image retention anchor changed')
        formal = saved['formal']
        state.update(phase=formal['phase'], meter=meter, stopper=stopper,
            epoch_history=deepcopy(formal['epoch_history']), history=deepcopy(saved['history']),
            selection=selection, last_lr=formal['last_lr'], batch_log_rows=formal['batch_log_rows'])
        elapsed_before = saved['elapsed_wall_seconds']
        _repair_batch_log(output / 'batches.jsonl', counters.successes, meter, protocol['batch'])
        write_epoch_results(output, state['epoch_history'])
    else:
        _require(not output.exists(), 'Fresh formal output must not already exist')
        output.mkdir(parents=True)
        write_epoch_results(output, [])
    if stop_after_updates is not None:
        _require(type(stop_after_updates) is int and counters.successes < stop_after_updates <= protocol['updates'],
                 'Private development pause must advance within the unchanged full horizon')
    started = clock()
    def elapsed():
        return float(elapsed_before + clock() - started)
    report = dict(status='running', protocol=protocol, model_load_invariant=True,
                  formal_version=FORMAL_STATE_VERSION, test_used=False)
    log = (output / 'batches.jsonl').open('a', encoding='utf-8', buffering=1)

    def record(status):
        report.update(status=status, counters=counters.state_dict(), stream=stream.state_dict(),
            elapsed_wall_seconds=elapsed(), history=deepcopy(state['history']),
            epoch_history=deepcopy(state['epoch_history']), phase=state['phase'],
            selection=state['selection'].state_dict() if state['selection'] else None,
            budget_completed=status == 'completed')
        _retry_permissions(lambda: atomic_json(output / 'run_state.json', report))

    def checkpoint(status):
        log.flush(); os.fsync(log.fileno())
        formal = _formal_state(state)
        # Validate the entire controller transaction before replacing a safe file.
        value = make_checkpoint(runtime.model, runtime.ema, runtime.optimizer, runtime.scaler,
            stream, counters, state['selection'], state['history'], protocol, frozen, elapsed(), status)
        value['formal'] = formal
        validation_copy = dict(value, status='running')
        try:
            _validate_controller_state(validation_copy, protocol)
        except (ValueError, KeyError, TypeError) as exc:
            raise UnsafeUpdateError('Formal transaction is incomplete; previous checkpoint preserved') from exc
        _atomic_formal_checkpoint(output / 'last.pt', value)
        return output / 'last.pt'

    def recover_best():
        selected = state['selection']
        if selected is None or selected.best['step'] == 0:
            return
        best_step = selected.best['step']
        candidate = output / 'selected_checkpoint.pt'
        matching = False
        if candidate.is_file():
            value = torch.load(candidate, map_location='cpu', weights_only=False)
            matching = (value.get('protocol') == protocol and value.get('frozen') == frozen
                and value.get('counters', {}).get('successes') == best_step
                and value.get('selection', {}).get('best') == selected.best)
            del value
        if not matching:
            _require(best_step == counters.successes and state['history'][-1]['step'] == best_step,
                     'Selected checkpoint is absent or differs from committed best')
            _copy_atomic(output / 'last.pt', candidate)
        _copy_atomic(candidate, output / 'best.pt')

    def initial_validation():
        nonlocal state
        measured = runtime.evaluate()
        anchor = WeatherSelection.scores(common_ref['reference'])[0]
        _require(abs(WeatherSelection.scores(measured)[0] - anchor) <= .0005 + 1e-12,
                 'Actual initial original-image AP differs from the shared B0 reference')
        selected = WeatherSelection(measured, protocol['clear_delta'], protocol['min_weather_gain'],
            protocol['max_weather_drawdown'], anchor)
        entry = dict(step=0, epoch=0, selection=dict(reference_only=True, eligible=True, selected=False), **measured)
        state = dict(state, selection=selected, history=[entry])
        checkpoint('running'); record('running')
        print('FORMAL_INITIAL_VALIDATION ' + json.dumps(entry, allow_nan=False), flush=True)

    def finish_epoch():
        nonlocal state
        measured = runtime.evaluate()
        selected = deepcopy(state['selection'])
        decision = _observe_trained_candidate(selected, counters.successes, measured)
        stopper = FormalStopper.from_state_dict(state['stopper'].state_dict())
        stopping = stopper.observe(stream.epoch, decision['weather'], decision['eligible'])
        entry = dict(step=counters.successes, epoch=stream.epoch, selection=decision, **measured)
        row = dict(epoch=stream.epoch, step=counters.successes, train=state['meter'].means(),
            train_batches=state['meter'].batches, train_images=state['meter'].images,
            validation=deepcopy(measured), counters=counters.state_dict(), lr=state['last_lr'],
            elapsed_seconds=elapsed(), selection=decision, stopper=stopping)
        # Stage all changes first so interrupts cannot mix old selectors with new rows.
        state = dict(state, phase='training', meter=EpochAccumulator(), selection=selected,
            stopper=stopper, epoch_history=[*state['epoch_history'], row], history=[*state['history'], entry])
        checkpoint('running')
        if decision['selected']:
            _copy_atomic(output / 'last.pt', output / 'selected_checkpoint.pt')
            _copy_atomic(output / 'selected_checkpoint.pt', output / 'best.pt')
        if stream.epoch % protocol['save_period_epochs'] == 0 or stream.epoch == protocol['epochs']:
            _copy_atomic(output / 'last.pt', output / 'checkpoints' / f'epoch_{stream.epoch:04}.pt')
        write_epoch_results(output, state['epoch_history']); record('running')
        print('FORMAL_EPOCH ' + json.dumps(row, allow_nan=False), flush=True)
        return stopping

    status = 'running'
    unsafe = False
    try:
        if saved is None:
            checkpoint('running')
        recover_best()
        if not state['history']:
            initial_validation()
        if state['phase'] == 'pending_validation':
            if finish_epoch()['should_stop']:
                status = 'early_stopped'
        while status == 'running' and counters.successes < protocol['updates']:
            if protocol.get('session_wall_seconds') is not None and clock() - started >= protocol['session_wall_seconds']:
                status = 'paused_session'; break
            rate = learning_rate(counters.successes + 1, protocol['updates'], protocol['lr'],
                protocol['lrf'], protocol['warmup_updates'])
            unsafe = True
            actual = runtime.update(stream, counters, rate, protocol)
            meter = EpochAccumulator.from_state_dict(state['meter'].state_dict())
            meter.add(actual, protocol['batch'])
            stream.advance()
            next_phase = 'pending_validation' if stream.batch_position == 0 else 'training'
            row = dict(step=counters.successes, epoch=stream.epoch if next_phase == 'pending_validation'
                else stream.epoch + 1, batch_position=stream.batch_position, lr=rate,
                counters=counters.state_dict(), **actual)
            log.write(json.dumps(row, allow_nan=False) + '\n'); log.flush()
            state = dict(state, meter=meter, phase=next_phase, last_lr=rate,
                         batch_log_rows=counters.successes)
            unsafe = False
            if counters.successes % protocol['checkpoint_interval_updates'] == 0 or next_phase == 'pending_validation':
                checkpoint('running'); record('running')
            if counters.successes == 1 or counters.successes % 64 == 0:
                print('FORMAL_PROGRESS ' + json.dumps(row, allow_nan=False), flush=True)
            if stop_after_updates is not None and counters.successes >= stop_after_updates:
                status = 'paused_development'; break
            if next_phase == 'pending_validation' and finish_epoch()['should_stop']:
                status = 'early_stopped'; break
        if status == 'running':
            _require(len(state['epoch_history']) == protocol['epochs'] and state['phase'] == 'training',
                     'Full update budget lacks its final completed epoch validation')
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
        except Exception as exc:
            report['integrity'] = dict(passed=False, error_type=type(exc).__name__, message=str(exc))
            record('integrity_failed')
            raise
        else:
            report['integrity'] = dict(passed=True, files=len(frozen))
            record(status)
    if state['selection'] is not None:
        report['assessment'] = state['selection'].assess(state['history'][-1])
        record(status)
    print('FORMAL_RUN_FINISHED ' + json.dumps(dict(status=status, counters=counters.state_dict(),
        budget_completed=status == 'completed', output=str(output)), allow_nan=False), flush=True)
    return report


def run_formal(config, config_path, resume=None, *, _stop_after_updates=None, _runtime_factory=None):
    """Run a validated full-epoch profile; private pause never changes its horizon."""
    import torch
    from formal_training_protocol import build_formal_protocol
    from weather_online_render import RENDERER_VERSION
    from weather_online_training import (APPROVED_B0_SHA256, _freeze_inputs, _verify_frozen,
        file_sha256, load_clear_reference, prevent_sleep, validate_prepared_inputs)
    protocol = build_formal_protocol(config, RENDERER_VERSION)
    protocol['launch_config'] = str(Path(config_path).resolve())
    output = Path(protocol['output']).resolve()
    saved = None
    if resume is not None:
        resume = Path(resume).resolve()
        _require(resume == output / 'last.pt', 'Formal resume must use configured output/last.pt')
        saved = torch.load(resume, map_location='cpu', weights_only=False)
        _verify_frozen(saved['frozen'])
    else:
        _require(not output.exists(), 'Output already exists; explicit formal resume is required')
    validate_prepared_inputs(protocol['manifest'])
    _require(file_sha256(protocol['weights']) == APPROVED_B0_SHA256,
             'Formal initialization must be the fixed original B0, never weather-best')
    common_ref = load_clear_reference(protocol)
    protocol['common_ref'] = common_ref
    if saved is not None:
        _validate_controller_state(saved, protocol)
        frozen = saved['frozen']
    else:
        frozen = _freeze_inputs(protocol)
        root = Path(__file__).resolve().parent
        extra = [root / 'weather_formal_training.py', root / 'formal_training_protocol.py',
            root / 'formal_validation.py', Path(common_ref['source_run_state'])]
        extra.extend(path for path in root.glob('formal_*.py') if path.is_file())
        extra.extend(path for name in ('train_formal.py', 'Start-Formal-Baseline.ps1',
            'train_chapter4.py', 'Start-Baseline.ps1', 'baseline_launch.py', 'baseline_readiness.py')
            if (path := root / name).is_file())
        frozen.update({str(path.resolve()): file_sha256(path) for path in extra})
    runtime = (_runtime_factory or _NativeRuntime)(protocol)
    with prevent_sleep():
        return _execute_formal(protocol, frozen, common_ref, runtime, saved,
            stop_after_updates=_stop_after_updates)
