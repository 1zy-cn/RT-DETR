"""Route-v2 controller evidence uses tiny CPU weights and synthetic metrics only."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weather_task_training import _execute_task, _validate_task_state, build_task_optimizer


def measured(weather=.4):
    metric = {'metrics/precision(B)': .7, 'metrics/recall(B)': .6,
              'metrics/mAP50(B)': .7, 'metrics/mAP50-95(B)': weather}
    return dict(images=4000, metrics=metric,
        groups={name: dict(images=3000 if name == 'degraded' else 1000, metrics=dict(metric))
                for name in ('clear', 'fog', 'rain', 'lowlight', 'degraded')},
        validation_losses=dict(total=2., giou=.3, cls=.5, l1=.1, region=0.),
        validation_batches=1000, validation_loss_images=4000, validation_loss_scope='fixture FP32 eval')


class TinyEMA:
    def __init__(self, model):
        self.ema = deepcopy(model)
        self.updates = 0


class TinyRuntime:
    def __init__(self, *, interrupt_validation=False, fail_at=None, corrupt_at=None):
        self.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.model.weight.fill_(.1)
            self.model.bias.fill_(.2)
        self.ema = TinyEMA(self.model)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=.01)
        self.scaler = torch.cuda.amp.GradScaler(enabled=False)
        self.interrupt_validation = interrupt_validation
        self.fail_at, self.corrupt_at = fail_at, corrupt_at
        self.evaluations = 0

    def update(self, stream, counters, rate, protocol):
        step = counters.successes + 1
        if step == self.fail_at:
            raise RuntimeError('unsafe test interruption')
        # Real tiny backward ensures optimizer moments and RNG continuation matter.
        self.optimizer.param_groups[0]['lr'] = rate
        self.optimizer.zero_grad()
        inputs = torch.rand(1, 1) + random.random() + float(np.random.random())
        loss = self.model(inputs).square().sum()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        counters.attempts += 1
        counters.successes += 1
        self.ema.updates += 1
        self.ema.ema.load_state_dict(self.model.state_dict())
        value = float(step % 13 + 1)
        return dict(loss=float('nan') if step == self.corrupt_at else value,
                    main_losses=[value / 10, value / 20, value / 30, 0.],
                    gradient_norm=.1, retries=0, amp_scale=1.)

    def evaluate(self):
        self.evaluations += 1
        if self.interrupt_validation:
            raise KeyboardInterrupt()
        return measured(.4 + self.ema.updates / 100000)


@pytest.fixture
def protocol(tmp_path):
    return dict(version=2, execution_profile='weather_task_v2', epochs=2, batch=8,
        source_images=6000, seed=0, steps_per_epoch=750, total_updates=1500, updates=1500,
        lr=1e-4, lrf=.1, warmup_updates=64, stop_policy='fixed_epochs', patience=20,
        min_epochs=1, min_delta=.0001, backbone_lr_scale=.1, weight_decay=.0001,
        output=str(tmp_path / 'run'), checkpoint_interval_updates=250, save_period_epochs=1,
        use_c=False, consistency_start_epoch=10, consistency_ramp_epochs=10,
        consistency_target=.1)


def run(protocol, runtime=None, saved=None, **kwargs):
    return _execute_task(protocol, {'fixture': 'identity'}, runtime or TinyRuntime(), saved,
                         verify=lambda _: None, **kwargs)


def load(protocol):
    return torch.load(Path(protocol['output']) / 'last.pt', map_location='cpu', weights_only=False)


def assert_state_equal(actual, expected):
    if isinstance(expected, torch.Tensor):
        assert torch.equal(actual, expected)
    elif isinstance(expected, np.ndarray):
        assert np.array_equal(actual, expected)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_state_equal(actual[key], expected[key])
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for item, other in zip(actual, expected):
            assert_state_equal(item, other)
    else:
        assert actual == expected


def test_partial_epoch_resume_restores_exact_optimizer_rng_and_losses(protocol):
    # NativeTaskRuntime resolves these dependencies before seeding. A first
    # Ultralytics import itself consumes Python RNG; mirror that startup order.
    import weather_online_training  # noqa: F401
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    run(protocol, stop_after_updates=317)
    saved = load(protocol)
    assert saved['task']['epoch_accumulator']['images'] == 2536
    assert saved['selection']['best'] is None and saved['history'] == []
    assert saved['protocol']['updates'] == 1500
    resumed = run(protocol, saved=saved)
    final = load(protocol)
    other = dict(protocol, output=str(Path(protocol['output']).parent / 'uninterrupted'))
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    run(other)
    expected = load(other)
    assert all(torch.equal(v, expected['model'].state_dict()[k]) for k, v in final['model'].state_dict().items())
    assert_state_equal(final['ema'].state_dict(), expected['ema'].state_dict())
    for key in ('optimizer', 'scaler', 'rng', 'stream', 'counters'):
        assert_state_equal(final[key], expected[key])
    assert_state_equal(final['task']['epoch_accumulator'], expected['task']['epoch_accumulator'])
    assert resumed['status'] == 'completed' and resumed['budget_completed']
    assert [r['epoch'] for r in resumed['epoch_history']] == [1, 2]
    assert all(r['train_batches'] == 750 and r['train_images'] == 6000 for r in resumed['epoch_history'])
    assert len(resumed['history']) == 2  # no B0/U0 initial anchor
    assert resumed['epoch_history'][0]['train']['total'] == pytest.approx(sum(i % 13 + 1 for i in range(1, 751)) / 750)
    assert len(list(csv.DictReader((Path(protocol['output']) / 'results.csv').open()))) == 2


def test_pending_validation_resume_validates_once_without_repeating_updates(protocol):
    run(protocol, stop_after_updates=750)
    saved = load(protocol)
    assert saved['task']['phase'] == 'pending_validation' and not saved['history']
    runtime = TinyRuntime()
    result = run(protocol, runtime, saved)
    assert runtime.evaluations == 2
    assert [r['step'] for r in result['history']] == [750, 1500]


def test_interrupted_final_validation_remains_pending_and_resume_finishes(protocol):
    protocol.update(epochs=1, total_updates=750, updates=750)
    with pytest.raises(KeyboardInterrupt):
        run(protocol, TinyRuntime(interrupt_validation=True))
    saved = load(protocol)
    assert saved['task']['phase'] == 'pending_validation'
    assert saved['status'] == 'paused_user_interrupt'
    runtime = TinyRuntime(fail_at=751)
    result = run(protocol, runtime, saved)
    assert runtime.evaluations == 1 and result['status'] == 'completed'


def test_all_300_epochs_continue_through_plateau_without_fake_zero_rows(protocol):
    protocol.update(batch=6000, steps_per_epoch=1, epochs=300, total_updates=300, updates=300,
                    warmup_updates=5, checkpoint_interval_updates=250, save_period_epochs=6)
    runtime = TinyRuntime()
    runtime.evaluate = lambda: measured(.001)
    result = run(protocol, runtime)
    assert result['status'] == 'completed' and len(result['epoch_history']) == 300
    assert all(r['train_images'] == 6000 and r['train_batches'] == 1 and not r['stopper']['should_stop']
               and r['train']['total'] > 0 for r in result['epoch_history'])
    assert result['selection']['best']['step'] == 1
    assert len(list((Path(protocol['output']) / 'checkpoints').glob('epoch_*.pt'))) == 50


def test_smoke_has_no_evaluation_csv_or_epoch_labels_and_can_restore(protocol):
    protocol.update(execution_profile='weather_task_smoke_v2', smoke_updates=4)
    first = TinyRuntime(interrupt_validation=True)
    result = run(protocol, first, stop_after_updates=2, smoke=True)
    assert result['status'] == 'paused_development'
    saved = load(protocol)
    assert saved['task']['epoch_history'] == []
    second = TinyRuntime(interrupt_validation=True)
    result = run(protocol, second, saved, smoke=True)
    assert result['status'] == 'smoke_completed' and result['completed_epochs'] == 0
    assert first.evaluations == second.evaluations == 0
    out = Path(protocol['output'])
    assert not (out / 'results.csv').exists() and not (out / 'best.pt').exists()
    assert not result['epoch_history'] and not result['history']
    assert all('epoch' not in json.loads(line) for line in (out / 'batches.jsonl').read_text().splitlines())


def test_bad_post_update_preserves_previous_safe_checkpoint(protocol):
    with pytest.raises(ValueError):
        run(protocol, TinyRuntime(corrupt_at=251))
    saved = load(protocol)
    assert saved['counters']['successes'] == 250 and saved['status'] == 'running'
    state = json.loads((Path(protocol['output']) / 'run_state.json').read_text())
    assert state['status'] == 'failed' and state['previous_safe_checkpoint_preserved']


def test_resume_repairs_uncommitted_log_tail(protocol):
    run(protocol, stop_after_updates=17)
    saved = load(protocol)
    out = Path(protocol['output'])
    with (out / 'batches.jsonl').open('a') as stream:
        stream.write('{"step":18,"abandoned":true}\n{broken')
    run(protocol, saved=saved)
    assert list(out.glob('batches.uncommitted-*.jsonl'))
    assert len((out / 'batches.jsonl').read_text().splitlines()) == 1500


@pytest.mark.parametrize('mutation', [
    lambda s: s.update(version=1), lambda s: s.pop('task'),
    lambda s: s['protocol'].update(common_init='changed'),
    lambda s: s['task']['epoch_accumulator'].update(images=1),
    lambda s: s['task'].update(last_lr=.1),
    lambda s: s['selection'].update(last_step=1),
    lambda s: s['task'].update(phase='pending_validation')])
def test_foreign_or_incoherent_resume_rejected(protocol, mutation):
    run(protocol, stop_after_updates=2)
    saved = load(protocol)
    mutation(saved)
    with pytest.raises((ValueError, KeyError)):
        _validate_task_state(saved, protocol)


def test_optimizer_backbone_scaling_and_bias_norm_decay_exclusions(protocol):
    model = torch.nn.Module()
    model.model = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
                                      for _ in range(9)])
    optimizer = build_task_optimizer(model, protocol)
    seen = {}
    for group in optimizer.param_groups:
        for parameter in group['params']:
            assert id(parameter) not in seen
            seen[id(parameter)] = group
    for name, parameter in model.named_parameters():
        group = seen[id(parameter)]
        assert group['lr_scale'] == (.1 if int(name.split('.')[1]) < 8 else 1.)
        assert group['lr'] == pytest.approx(protocol['lr'] * group['lr_scale'])
        assert group['weight_decay'] == (0. if name.endswith('bias') or name.split('.')[2] == '1' else .0001)


def test_attention_projection_bias_has_zero_weight_decay(protocol):
    model = torch.nn.MultiheadAttention(8, 2)
    optimizer = build_task_optimizer(model, protocol)
    groups = {id(p): group for group in optimizer.param_groups for p in group['params']}
    assert groups[id(model.in_proj_bias)]['weight_decay'] == 0.
    assert groups[id(model.out_proj.bias)]['weight_decay'] == 0.
    assert groups[id(model.in_proj_weight)]['weight_decay'] == .0001


def test_resume_rejects_changed_non_tensor_model_metadata(protocol):
    runtime = TinyRuntime()
    runtime.model.names = {0: 'original'}
    runtime.ema.ema.names = {0: 'original'}
    run(protocol, runtime, stop_after_updates=2)
    saved = load(protocol)
    saved['model'].names = {0: 'changed'}
    replacement = TinyRuntime()
    replacement.model.names = replacement.ema.ema.names = {0: 'original'}
    with pytest.raises(ValueError, match='metadata differs'):
        run(protocol, replacement, saved)


def test_public_smoke_roundtrip_uses_two_fresh_runtimes_and_no_epoch_evaluation(protocol, monkeypatch, tmp_path):
    import weather_task_assets as assets
    from weather_task_protocol import default_task_config, build_task_protocol
    from weather_task_training import run_weather_task
    config = default_task_config()
    config.update(common_init_sha256='a' * 64, output=str(tmp_path / '_smoke' / 'isolated'))
    task = build_task_protocol(config)
    task.update(execution_profile='weather_task_smoke_v2', smoke_updates=4)
    monkeypatch.setattr(assets, 'check_task_assets', lambda _: {'ready': True})
    monkeypatch.setattr(assets, 'freeze_task_inputs', lambda *_: {'fixture': 'identity'})
    monkeypatch.setattr(assets, 'verify_task_frozen', lambda _: None)
    runtimes = []
    def factory(_):
        runtime = TinyRuntime(interrupt_validation=True)
        runtimes.append(runtime)
        return runtime
    result = run_weather_task(task, tmp_path / 'config.yaml', smoke_updates=4, runtime_factory=factory)
    assert result['status'] == 'smoke_completed' and result['resume_roundtrip_passed']
    assert result['completed_epochs'] == 0 and result['counters']['successes'] == 4
    assert len(runtimes) == 2 and all(r.evaluations == 0 for r in runtimes)
    assert not (Path(task['output']) / 'results.csv').exists()


@pytest.fixture
def public_task(tmp_path):
    from weather_task_protocol import default_task_config, build_task_protocol
    config = default_task_config()
    config.update(common_init_sha256='a' * 64, output=str(tmp_path / 'public_run'))
    return build_task_protocol(config), tmp_path / 'config.yaml'


def public_resume(task, config_path, resume):
    if not resume:
        return None
    saved_protocol = dict(task, launch_config=str(config_path.resolve()))
    _execute_task(saved_protocol, {'fixture': 'identity'}, TinyRuntime(),
                  verify=lambda _: None, stop_after_updates=2)
    return Path(task['output']) / 'last.pt'


@pytest.mark.parametrize('resume', [False, True])
def test_public_launch_rejects_freeze_failure_before_runtime(public_task, monkeypatch, resume):
    import weather_task_assets as assets
    from weather_task_training import run_weather_task
    task, config_path = public_task
    checkpoint = public_resume(task, config_path, resume)
    events = []
    def redundant_hash(*_):
        pytest.fail('A redundant startup asset hash ran before the authoritative freeze')
    def reject_freeze(*_):
        events.append('freeze')
        raise ValueError('freeze rejected SHA256')
    def factory(_):
        events.append('factory')
        pytest.fail('Invalid immutable inputs reached runtime construction')
    monkeypatch.setattr(assets, 'check_task_assets', redundant_hash)
    monkeypatch.setattr(assets, 'verify_task_frozen', redundant_hash)
    monkeypatch.setattr(assets, 'freeze_task_inputs', reject_freeze)
    with pytest.raises(ValueError, match='freeze rejected SHA256'):
        run_weather_task(task, config_path, resume=checkpoint, runtime_factory=factory)
    assert events == ['freeze']


@pytest.mark.parametrize('resume', [False, True])
def test_public_launch_uses_one_complete_freeze_before_runtime(public_task, monkeypatch, resume):
    import weather_task_assets as assets
    import weather_task_training as training
    task, config_path = public_task
    checkpoint = public_resume(task, config_path, resume)
    frozen = {'fixture': 'identity'}
    events = []
    def redundant_hash(*_):
        pytest.fail('Startup repeated the complete frozen-input hash')
    def freeze(*_):
        events.append('freeze')
        return dict(frozen)
    def factory(_):
        events.append('factory')
        return TinyRuntime()
    def execute(protocol, current_frozen, runtime, saved):
        events.append('execute')
        assert current_frozen == frozen and isinstance(runtime, TinyRuntime)
        assert (saved is not None) is resume
        return {'status': 'controller_boundary_verified'}
    monkeypatch.setattr(assets, 'check_task_assets', redundant_hash)
    monkeypatch.setattr(assets, 'verify_task_frozen', redundant_hash)
    monkeypatch.setattr(assets, 'freeze_task_inputs', freeze)
    monkeypatch.setattr(training, '_execute_task', execute)
    result = training.run_weather_task(task, config_path, resume=checkpoint, runtime_factory=factory)
    assert result['status'] == 'controller_boundary_verified'
    assert events == ['freeze', 'factory', 'execute']


@pytest.mark.parametrize('frozen', [{'fixture': 'changed'}, {'fixture': 'identity', 'new_code': 'digest'}])
def test_public_resume_rejects_changed_frozen_inventory_before_runtime(public_task, monkeypatch, frozen):
    import weather_task_assets as assets
    from weather_task_training import run_weather_task
    task, config_path = public_task
    checkpoint = public_resume(task, config_path, True)
    def redundant_hash(*_):
        pytest.fail('Startup repeated the complete frozen-input hash')
    def factory(_):
        pytest.fail('Changed immutable inputs reached runtime construction')
    monkeypatch.setattr(assets, 'check_task_assets', redundant_hash)
    monkeypatch.setattr(assets, 'verify_task_frozen', redundant_hash)
    monkeypatch.setattr(assets, 'freeze_task_inputs', lambda *_: frozen)
    with pytest.raises(ValueError, match='Task input inventory changed before resume'):
        run_weather_task(task, config_path, resume=checkpoint, runtime_factory=factory)
