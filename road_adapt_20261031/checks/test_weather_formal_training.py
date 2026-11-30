"""CPU controller tests use synthetic weights/data; no SVRDD pixels or CUDA."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weather_formal_training import _execute_formal, _validate_controller_state, _repair_batch_log
from weather_online_training import UnsafeUpdateError


def measured(weather=.43):
    metric = {'metrics/precision(B)': .7, 'metrics/recall(B)': .6,
        'metrics/mAP50(B)': .7, 'metrics/mAP50-95(B)': weather, 'fitness': weather}
    groups = {name: dict(images=3000 if name == 'degraded' else 1000, metrics=dict(metric))
        for name in ('clear', 'fog', 'rain', 'lowlight', 'degraded')}
    groups['clear']['metrics']['metrics/mAP50-95(B)'] = .456
    return dict(images=4000, metrics=metric, groups=groups,
        validation_losses=dict(total=2., giou=.3, cls=.5, l1=.1, region=0.),
        validation_batches=1000, validation_loss_images=4000,
        validation_loss_scope='fixture eval loss, not native training loss')


class FixtureEMA:
    def __init__(self, model):
        self.ema = deepcopy(model)
        self.updates = 0


class FixtureRuntime:
    def __init__(self, fail_at=None, interrupt_validation=None, corrupt_actual=None):
        self.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.model.weight.fill_(.1); self.model.bias.fill_(.2)
        self.ema = FixtureEMA(self.model)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=.01)
        self.scaler = torch.cuda.amp.GradScaler(enabled=False)
        self.fail_at = fail_at
        self.interrupt_validation = interrupt_validation
        self.corrupt_actual = corrupt_actual
        self.evaluations = 0

    def update(self, stream, counters, rate, protocol):
        next_step = counters.successes + 1
        if next_step == self.fail_at:
            raise RuntimeError('fixture failure before update')
        counters.attempts += 1; counters.successes += 1
        with torch.no_grad():
            self.model.weight.add_(rate)
            self.ema.ema.load_state_dict(self.model.state_dict())
        self.ema.updates += 1
        loss = float(next_step % 13 + 1)
        return dict(loss=float('nan') if next_step == self.corrupt_actual else loss,
            main_losses=[loss / 10, loss / 20, loss / 30, 0.], gradient_norm=.1,
            retries=0, amp_scale=1.)

    def evaluate(self):
        self.evaluations += 1
        if self.evaluations == self.interrupt_validation:
            raise KeyboardInterrupt()
        return measured(.43 + self.ema.updates / 75000)


@pytest.fixture
def protocol(tmp_path):
    return dict(version=1, execution_profile='baseline_formal_v1', epochs=2, batch=8,
        seed=0, steps_per_epoch=750, total_updates=1500, updates=1500, lr=1e-5, lrf=.1,
        warmup_updates=64, stop_policy='fixed_epochs', patience=20, min_epochs=1,
        min_delta=.0001, clear_delta=.005, min_weather_gain=.005,
        max_weather_drawdown=.005, output=str(tmp_path / 'run'),
        checkpoint_interval_updates=250, save_period_epochs=1, session_wall_seconds=None)


def run(protocol, runtime=None, saved=None, **kwargs):
    return _execute_formal(protocol, {'fixture': 'identity'}, {'reference': measured()},
        runtime or FixtureRuntime(), saved, verify=lambda _: None, **kwargs)


def load(protocol):
    return torch.load(Path(protocol['output']) / 'last.pt', map_location='cpu', weights_only=False)


def test_partial_epoch_pause_resume_preserves_all_means_and_full_horizon(protocol):
    paused = run(protocol, stop_after_updates=317)
    assert paused['status'] == 'paused_development' and not paused['budget_completed']
    saved = load(protocol)
    assert saved['formal']['epoch_accumulator']['batches'] == 317
    assert saved['formal']['epoch_accumulator']['images'] == 2536
    assert saved['protocol']['updates'] == 1500
    assert saved['history'][0]['step'] == 0
    assert saved['formal']['epoch_history'] == []
    resumed = run(protocol, saved=saved)
    assert resumed['status'] == 'completed' and resumed['budget_completed']
    assert resumed['counters']['successes'] == 1500
    rows = resumed['epoch_history']
    assert [r['epoch'] for r in rows] == [1, 2]
    assert all(r['train_batches'] == 750 and r['train_images'] == 6000 for r in rows)
    assert rows[0]['train']['total'] == pytest.approx(sum(i % 13 + 1 for i in range(1, 751)) / 750)
    assert rows[1]['train']['total'] == pytest.approx(sum(i % 13 + 1 for i in range(751, 1501)) / 750)
    assert len(list(csv.DictReader((Path(protocol['output']) / 'results.csv').open()))) == 2


def test_resume_pending_epoch_validation_never_repeats_updates(protocol):
    run(protocol, stop_after_updates=750)
    saved = load(protocol)
    assert saved['formal']['phase'] == 'pending_validation'
    assert saved['formal']['epoch_history'] == []
    result = run(protocol, saved=saved)
    assert result['counters']['successes'] == 1500
    assert [row['step'] for row in result['history']] == [0, 750, 1500]


def test_interrupted_final_validation_can_finish_without_another_update(protocol):
    protocol['epochs'] = 1; protocol['updates'] = protocol['total_updates'] = 750
    with pytest.raises(KeyboardInterrupt):
        run(protocol, FixtureRuntime(interrupt_validation=2))
    saved = load(protocol)
    assert saved['status'] == 'paused_user_interrupt'
    assert saved['counters']['successes'] == 750 and saved['formal']['phase'] == 'pending_validation'
    runtime = FixtureRuntime(fail_at=751)
    result = run(protocol, runtime, saved)
    assert result['status'] == 'completed' and result['counters']['successes'] == 750


def test_best_and_selected_are_identical_and_publication_recovers(protocol, monkeypatch):
    import weather_formal_training as runner
    original = runner._copy_atomic
    def interrupt_best(source, target):
        if Path(target).name == 'best.pt':
            raise KeyboardInterrupt()
        return original(source, target)
    monkeypatch.setattr(runner, '_copy_atomic', interrupt_best)
    with pytest.raises(KeyboardInterrupt):
        run(protocol)
    saved = load(protocol)
    assert saved['counters']['successes'] == 750
    assert saved['formal']['phase'] == 'training'
    monkeypatch.setattr(runner, '_copy_atomic', original)
    run(protocol, saved=saved)
    out = Path(protocol['output'])
    assert (out / 'best.pt').read_bytes() == (out / 'selected_checkpoint.pt').read_bytes()
    assert torch.load(out / 'best.pt', weights_only=False)['selection']['best']['step'] == 1500


def test_corrupt_post_optimizer_statistics_preserve_previous_safe_checkpoint(protocol):
    with pytest.raises(ValueError):
        run(protocol, FixtureRuntime(corrupt_actual=251))
    saved = load(protocol)
    assert saved['status'] == 'running' and saved['counters']['successes'] == 250
    assert saved['formal']['epoch_accumulator']['batches'] == 250
    state = json.loads((Path(protocol['output']) / 'run_state.json').read_text())
    assert state['status'] == 'failed' and state['previous_safe_checkpoint_preserved']


def test_resume_archives_uncommitted_log_tail_and_regenerates_csv(protocol):
    run(protocol, stop_after_updates=317)
    saved = load(protocol); out = Path(protocol['output'])
    with (out / 'batches.jsonl').open('a') as stream:
        stream.write('{"step":318,"abandoned":true}\n{broken')
    (out / 'results.csv').write_text('bad partial CSV')
    run(protocol, saved=saved)
    assert len((out / 'batches.jsonl').read_text().splitlines()) == 1500
    assert list(out.glob('batches.uncommitted-*.jsonl'))
    assert len(list(csv.DictReader((out / 'results.csv').open()))) == 2


@pytest.mark.parametrize('mutation', [
    lambda s: s.update(status='completed'),
    lambda s: s.pop('formal'),
    lambda s: s['protocol'].update(updates=225000),
    lambda s: s['formal']['epoch_accumulator'].update(images=9),
    lambda s: s['formal'].update(last_lr=.1),
    lambda s: s['formal'].update(phase='pending_validation')])
def test_completed_bounded_or_incoherent_checkpoints_are_rejected(protocol, mutation):
    run(protocol, stop_after_updates=2)
    saved = load(protocol)
    mutation(saved)
    with pytest.raises((ValueError, KeyError)):
        _validate_controller_state(saved, protocol)


def test_tampered_partial_loss_sums_do_not_silently_resume(protocol):
    run(protocol, stop_after_updates=10)
    saved = load(protocol)
    saved['formal']['epoch_accumulator']['sums']['total'] += 1
    with pytest.raises(ValueError, match='batch log'):
        run(protocol, saved=saved)


def test_session_timeout_is_pause_not_budget_completion(protocol):
    protocol['session_wall_seconds'] = .1
    times = iter([0., .2, .3, .4, .5, .6, .7, .8, .9, 1., 1.1, 1.2, 1.3, 1.4])
    result = run(protocol, clock=lambda: next(times))
    assert result['status'] == 'paused_session' and not result['budget_completed']
    assert result['counters']['successes'] == 0


def test_fixed_budget_does_not_stop_after_twenty_stale_epochs(protocol):
    # Stopper itself has richer tests. Here verify the runner honors its decision
    # without substituting its own 21-epoch, update6000 or wall-time ceiling.
    protocol['epochs'] = 22; protocol['updates'] = protocol['total_updates'] = 16500
    runtime = FixtureRuntime()
    runtime.evaluate = lambda: measured(.43)
    result = run(protocol, runtime)
    assert result['status'] == 'completed' and len(result['epoch_history']) == 22
    assert result['epoch_history'][-1]['stopper']['plateau']


def test_atomic_checkpoint_retries_transient_windows_sharing_violation(tmp_path, monkeypatch):
    import weather_formal_training as runner
    target = tmp_path / 'last.pt'
    target.write_bytes(b'old-safe-checkpoint')
    original = runner.os.replace
    attempts = []
    def sharing_once(source, destination):
        attempts.append(1)
        if len(attempts) == 1:
            assert target.read_bytes() == b'old-safe-checkpoint'
            raise PermissionError('transient Windows sharing violation')
        return original(source, destination)
    monkeypatch.setattr(runner.os, 'replace', sharing_once)
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    runner._atomic_formal_checkpoint(target, {'committed': 123})
    assert len(attempts) == 2 and torch.load(target, weights_only=False) == {'committed': 123}


def test_atomic_checkpoint_keeps_old_safe_bytes_when_replace_remains_denied(tmp_path, monkeypatch):
    import weather_formal_training as runner
    target = tmp_path / 'last.pt'
    target.write_bytes(b'old-safe-checkpoint')
    def denied(*_):
        raise PermissionError('persistent sharing violation')
    monkeypatch.setattr(runner.os, 'replace', denied)
    monkeypatch.setattr(runner.time, 'sleep', lambda _: None)
    with pytest.raises(PermissionError):
        runner._atomic_formal_checkpoint(target, {'committed': 123})
    assert target.read_bytes() == b'old-safe-checkpoint'


def test_300_epochs_keep_best_trained_negative_result_without_claiming_effectiveness(protocol):
    # This is a synthetic controller fixture: one batch of 6000 per epoch, no
    # images/model forwards. The real batch8 recipe remains225000 updates.
    protocol.update(epochs=300, batch=6000, steps_per_epoch=1, total_updates=300,
        updates=300, save_period_epochs=300, checkpoint_interval_updates=250)
    runtime = FixtureRuntime()
    runtime.evaluate = lambda: measured(.43 if runtime.ema.updates == 0 else .42 - runtime.ema.updates / 1e6)
    result = run(protocol, runtime)
    assert result['status'] == 'completed' and result['budget_completed']
    assert len(result['epoch_history']) == 300
    assert result['selection']['best']['step'] == 1
    assert result['selection']['best']['weather'] < .43
    assert not result['assessment']['passed']
    assert not result['assessment']['checks']['weather_gain']
    out = Path(protocol['output'])
    assert (out / 'best.pt').read_bytes() == (out / 'selected_checkpoint.pt').read_bytes()
    assert torch.load(out / 'best.pt', weights_only=False)['counters']['successes'] == 1


@pytest.mark.parametrize('key,value', [
    ('stop_policy', 'early_stopping'), ('patience', 1), ('min_epochs', 2), ('min_delta', .01)])
def test_resume_rejects_stopper_policy_that_differs_from_frozen_protocol(protocol, key, value):
    run(protocol, stop_after_updates=2)
    saved = load(protocol)
    saved['formal']['stopper'][key] = value
    with pytest.raises(ValueError, match='stopper.*protocol'):
        _validate_controller_state(saved, protocol)


@pytest.mark.parametrize('key,value', [
    ('clear_delta', .04), ('min_gain', .02), ('max_regression', .1)])
def test_resume_rejects_selection_margins_that_differ_from_frozen_protocol(protocol, key, value):
    run(protocol, stop_after_updates=2)
    saved = load(protocol)
    saved['selection'][key] = value
    with pytest.raises(ValueError, match='selection.*protocol'):
        _validate_controller_state(saved, protocol)
