"""Pure protocol tests: no CUDA, pixels, detector imports or real checkpoints."""
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def api():
    return importlib.import_module('weather_task_protocol')


def config(tmp_path, configuration='baseline'):
    p = api()
    value = p.default_task_config(configuration=configuration)
    for field in p.PATH_FIELDS:
        if value.get(field) is not None:
            value[field] = str(tmp_path / field)
    value['common_init_sha256'] = 'a' * 64
    if 'c' in configuration and configuration != 'baseline':
        value['teacher_sha256'] = 'b' * 64
    return value


def test_task_profile_is_distinct_and_has_complete_fixed_horizon(tmp_path):
    p = api()
    c = config(tmp_path)
    result = p.build_task_protocol(c, p.RENDERER_VERSION)
    assert result['execution_profile'] == 'weather_task_v2'
    assert result['initialization'] == 'r18vd_imagenet_backbone'
    assert result['epochs'] == 300
    assert result['steps_per_epoch'] == 750
    assert result['total_updates'] == result['updates'] == 225000
    assert result['warmup_updates'] == 3750
    assert result['eval_updates'] == list(range(750, 225001, 750))
    assert result['gate_updates'] == []
    assert result['selection_policy'] == 'pooled_weather_map50_95'
    assert result['max_wall_seconds'] is None
    assert result['test_used'] is False
    assert c == config(tmp_path)


@pytest.mark.parametrize('name', ['baseline', 'h', 'f', 'c', 'hf', 'hc', 'fc', 'hfc'])
def test_factorial_groups_share_student_recipe_and_c_only_teacher(tmp_path, name):
    p = api()
    result = p.build_task_protocol(config(tmp_path, name))
    assert result['use_h'] == ('h' in name and name != 'baseline')
    assert result['use_f'] == ('f' in name and name != 'baseline')
    assert result['use_c'] == ('c' in name and name != 'baseline')
    assert result['consistency_weight'] == (.1 if result['use_c'] else 0.)
    assert bool(result.get('teacher_checkpoint')) == result['use_c']
    assert result['lr'] == .0001 and result['backbone_lr_scale'] == .1
    assert result['optimizer'] == 'AdamW' and result['ema_decay'] == .9999


@pytest.mark.parametrize('field,value', [
    ('profile', 'baseline_formal_v1'), ('initialization', 'b0'),
    ('epochs', 2), ('epochs', True), ('batch', 7), ('batch', 16),
    ('seed', 3), ('warmup_updates', 64), ('warmup_updates', 225000),
    ('lr', 1e-5), ('workers', 2), ('amp', False), ('stop_policy', 'early_stopping'),
    ('selection_policy', 'b0_clear_gate'), ('session_wall_hours', 2),
    ('common_init_sha256', 'auto'), ('initial_amp_scale', float('nan')),
])
def test_recipe_mutations_and_old_budget_cannot_enter_production(tmp_path, field, value):
    c = config(tmp_path); c[field] = value
    with pytest.raises(ValueError):
        api().validate_task_config(c)


def test_teacher_never_becomes_a_student_initializer(tmp_path):
    p = api()
    c = config(tmp_path)
    c.update(teacher_checkpoint='old-b0.pt', teacher_sha256='b' * 64)
    with pytest.raises(ValueError, match='teacher'):
        p.validate_task_config(c)
    c = config(tmp_path, 'c'); c['common_init'] = c['teacher_checkpoint']
    with pytest.raises(ValueError, match='teacher'):
        p.validate_task_config(c)


def test_consistency_uses_completed_source_epochs_and_frozen_ramp(tmp_path):
    p = api(); protocol = p.build_task_protocol(config(tmp_path, 'c'))
    assert [p.consistency_weight(protocol, step) for step in (0, 7499, 7500)] == [0., 0., 0.]
    assert p.consistency_weight(protocol, 11250) == pytest.approx(.05)
    assert p.consistency_weight(protocol, 15000) == pytest.approx(.1)
    assert p.consistency_weight(protocol, 225000) == pytest.approx(.1)
    assert p.consistency_weight(p.build_task_protocol(config(tmp_path)), 225000) == 0.


def test_selection_uses_weather_pool_without_clear_or_b0_gate():
    p = api(); selection = p.TaskWeatherSelection()
    first = selection.observe(750, {'metrics': {'metrics/mAP50-95(B)': .2},
        'groups': {'degraded': {'images': 3000, 'metrics': {'metrics/mAP50-95(B)': .4}},
                   'clear': {'metrics': {'metrics/mAP50-95(B)': .01}}}})
    assert first['selected'] and first['eligible']
    assert selection.best['weather'] == .4
    assert not selection.observe(1500, {'groups': {'degraded': {'images': 3000, 'metrics': {'metrics/mAP50-95(B)': .39}}}})['selected']
    assert selection.observe(2250, {'groups': {'degraded': {'images': 3000, 'metrics': {'metrics/mAP50-95(B)': .41}}}})['selected']
    restored = p.TaskWeatherSelection.from_state_dict(selection.state_dict())
    assert restored.state_dict() == selection.state_dict()
    assert restored.best['step'] == 2250


def test_selection_rejects_partial_pool_and_nonfinite_metrics():
    p = api(); selector = p.TaskWeatherSelection()
    for result in ({'metrics': {'metrics/mAP50-95(B)': .5}},
                   {'groups': {'degraded': {'metrics': {'metrics/mAP50-95(B)': float('nan')}}}}):
        with pytest.raises(ValueError): selector.observe(750, result)
    assert selector.state_dict()['best'] is None


def test_selection_requires_explicit_complete_weather_pool_count():
    p = api()
    for image_count in (None, 1000, 2999, True):
        result = {'groups': {'degraded': {'metrics': {'metrics/mAP50-95(B)': .5}}}}
        if image_count is not None:
            result['groups']['degraded']['images'] = image_count
        with pytest.raises(ValueError):
            p.TaskWeatherSelection().observe(750, result)


def test_resume_protocol_identity_rejects_old_and_changed_horizons(tmp_path):
    p = api(); protocol = p.build_task_protocol(config(tmp_path))
    saved = {'protocol': deepcopy(protocol), 'status': 'paused_user_interrupt'}
    p.validate_resume_protocol(saved, protocol)
    for mutation in (lambda s: s['protocol'].update(execution_profile='baseline_formal_v1'),
                     lambda s: s['protocol'].update(batch=16),
                     lambda s: s['protocol'].update(updates=6000),
                     lambda s: s.update(status='completed')):
        bad = deepcopy(saved); mutation(bad)
        with pytest.raises(ValueError): p.validate_resume_protocol(bad, protocol)


def test_launcher_default_only_checks_and_never_imports_runtime(tmp_path, monkeypatch):
    launcher = importlib.import_module('weather_task_launch')
    c = config(tmp_path)
    calls = []
    monkeypatch.setattr(launcher, 'check_inputs', lambda c: calls.append('check') or {'status': 'ready'})
    monkeypatch.setattr(launcher, 'run_training', lambda *a, **k: pytest.fail('training was not requested'))
    assert launcher.execute(c, tmp_path / 'config.yaml')['status'] == 'ready'
    assert calls == ['check']


def test_protocol_import_never_initializes_tensor_or_image_libraries():
    import subprocess
    script = "import sys; import weather_task_protocol; assert not {'torch','numpy','cv2'} & set(sys.modules)"
    subprocess.run([sys.executable, '-c', script], cwd=ROOT, check=True)


def test_unknown_keys_and_missing_fields_are_rejected(tmp_path):
    p = api()
    c = config(tmp_path); c['weights'] = 'old-b0.pt'
    with pytest.raises(ValueError, match='Unknown'):
        p.validate_task_config(c)
    c = config(tmp_path); del c['common_init_sha256']
    with pytest.raises(ValueError, match='Missing'):
        p.validate_task_config(c)


def test_unpaired_or_multiscale_geometry_cannot_enter_recipe(tmp_path):
    p = api()
    for key, value in [('fliplr', 0.), ('translate', .1), ('multi_scale', True), ('mosaic', 1.)]:
        c = config(tmp_path); c['geometry'][key] = value
        with pytest.raises(ValueError, match='geometry'):
            p.validate_task_config(c)


def test_launcher_smoke_is_isolated_and_requires_two_to_four_updates(tmp_path, monkeypatch):
    launcher = importlib.import_module('weather_task_launch')
    c = config(tmp_path)
    monkeypatch.setattr(launcher, 'check_inputs', lambda c: {'status': 'ready'})
    monkeypatch.setattr(launcher, '_check_task_write_paths', lambda p: None)
    calls = []
    monkeypatch.setattr(launcher, 'run_training', lambda p, *a, **k: calls.append((p, k)) or {'status': 'smoke_completed'})
    launcher.execute(c, tmp_path / 'c.yaml', smoke_updates=3)
    p, options = calls[0]
    assert p['output'] != c['output'] and 'smoke' in p['output']
    assert p['execution_profile'] == 'weather_task_smoke_v2'
    assert p['total_updates'] == 225000 and p['epochs'] == 300
    assert options['smoke_updates'] == 3
    for count in (1, 5, True):
        with pytest.raises(ValueError): launcher.execute(c, tmp_path / 'c.yaml', smoke_updates=count)


def test_relative_config_paths_resolve_from_file_and_output_override(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    c = config(tmp_path); c['common_init'] = '../../weights/backbone.pth'
    path = tmp_path / 'configs' / 'task.yaml'; path.parent.mkdir()
    path.write_text(yaml.safe_dump(c))
    loaded = launcher.load_config(path, output_root=tmp_path / 'runs')
    assert loaded['common_init'] == str((path.parent / '../../weights/backbone.pth').resolve())
    assert Path(loaded['output']).parent == tmp_path / 'runs'
    assert loaded['output'] != loaded['log'] != loaded['lock_file']


def test_hash_preflight_fails_before_creating_output(tmp_path):
    launcher = importlib.import_module('weather_task_launch')
    c = config(tmp_path)
    for name in ('python', 'data', 'manifest', 'train_list', 'common_init', 'protocol_file'):
        Path(c[name]).write_bytes(b'fixture')
    c['python'] = sys.executable
    with pytest.raises(ValueError, match='SHA256'):
        launcher.check_inputs(c)
    assert not Path(c['output']).exists()


def guard_config(tmp_path, monkeypatch):
    """Real path guards, small frozen inventory, and no model/image loading."""
    launcher = importlib.import_module('weather_task_launch')
    assets = importlib.import_module('weather_task_assets')
    training = importlib.import_module('weather_task_training')
    c = config(tmp_path, 'c')
    locations = dict(data='metadata/dev/dataset.yaml', manifest='metadata/dev/manifest.jsonl',
        train_list='metadata/dev/train_sources.txt', common_init='initializations/common.pt',
        teacher_checkpoint='prior-run/weights/best.pt', protocol_file='code/policy.md',
        test_root='metadata/test', output='runs/weather-task-v2-c-s0', log='logs/c.log',
        lock_file='locks/c.lock')
    c.update({field: str(tmp_path / value) for field, value in locations.items()}, python=sys.executable)
    paths = {Path(c[field]) for field in ('data', 'manifest', 'train_list', 'common_init',
                                        'teacher_checkpoint', 'protocol_file')}
    source = tmp_path / 'ResearchData/SVRDD-official-split/train/images/a.jpg'
    test_image = tmp_path / 'ResearchData/SVRDD-weather-online-v2-test-r1/test/images/a.png'
    paths.update((source, test_image))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    c['common_init_sha256'] = c['teacher_sha256'] = hashlib.sha256(b'fixture').hexdigest()
    monkeypatch.setattr(launcher, 'ROOT', tmp_path / 'code')
    monkeypatch.setattr(assets, '_inventory', lambda protocol: (paths, {}, {}))
    monkeypatch.setattr(training, 'check_task_assets', lambda protocol: {'passed': True})
    return launcher, c


@pytest.mark.parametrize('field,relative', [
    ('output', 'ResearchData/SVRDD-official-split/train/images/new-run'),
    ('output', 'ResearchData/SVRDD-official-split/new-run'),
    ('output', 'ResearchData/SVRDD-weather-online-v2-test-r1/another/new-run'),
    ('output', 'initializations/new-run'), ('output', 'prior-run/another/new-run'),
    ('log', 'ResearchData/SVRDD-official-split/new.log'),
    ('lock_file', 'prior-run/new.lock'),
])
def test_launcher_guards_actual_asset_packet_initialization_and_teacher_directories(tmp_path, monkeypatch, field, relative):
    launcher, c = guard_config(tmp_path, monkeypatch)
    c[field] = str(tmp_path / relative)
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher.check_inputs(c)
    assert not Path(c['output']).exists()
    assert not Path(c['log']).exists() and not Path(c['lock_file']).exists()


def test_safe_external_output_passes_the_actual_inventory_guard(tmp_path, monkeypatch):
    launcher, c = guard_config(tmp_path, monkeypatch)
    assert launcher.check_inputs(c)['status'] == 'ready'
    assert not Path(c['output']).exists()


def test_smoke_computed_output_is_guarded_against_frozen_assets(tmp_path, monkeypatch):
    launcher, c = guard_config(tmp_path, monkeypatch)
    # The configured output is safe, but its computed _smoke sibling lies in
    # a frozen input directory. Both effective destinations need the guard.
    image = tmp_path / '_smoke/known.jpg'
    image.parent.mkdir(); image.write_bytes(b'pixel read forbidden')
    assets = importlib.import_module('weather_task_assets')
    monkeypatch.setattr(assets, '_inventory', lambda protocol: ({image}, {}, {}))
    c['output'] = str(tmp_path / 'safe-formal-run')
    monkeypatch.setattr(launcher, 'run_training', lambda *a, **k: pytest.fail('unsafe smoke destination'))
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher.execute(c, tmp_path / 'config.yaml', smoke_updates=2)
    assert list(image.parent.iterdir()) == [image]


def test_write_guard_does_not_repeat_realpath_for_canonical_asset_inventory(tmp_path, monkeypatch):
    launcher, c = guard_config(tmp_path, monkeypatch)
    assets = importlib.import_module('weather_task_assets')
    canonical_root = (tmp_path / 'ResearchData/SVRDD-official-split').resolve()
    inventory = {canonical_root / 'train/images' / f'{i}.jpg' for i in range(1000)}
    monkeypatch.setattr(assets, '_inventory', lambda protocol: (inventory, {}, {}))
    actual_resolve = Path.resolve
    calls = []

    def counted_resolve(path, *args, **kwargs):
        calls.append(path)
        return actual_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', counted_resolve)
    launcher._check_task_write_paths(c)
    assert len(calls) <= 40, f'{len(calls)} realpath calls for an already canonical inventory'
    assert not Path(c['output']).exists()


def test_write_guard_protects_new_paths_inside_source_code_root(tmp_path, monkeypatch):
    launcher, c = guard_config(tmp_path, monkeypatch)
    c['output'] = str(tmp_path / 'code/new/unused/output')
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher._check_task_write_paths(c)


@pytest.mark.parametrize('field,relative', [
    ('log', 'runs/weather-task-v2-c-s0/new.log'),
    ('lock_file', 'runs/weather-task-v2-c-s0/new.lock'),
    ('lock_file', 'logs/c.log'),
])
def test_write_guard_keeps_run_log_and_lock_destinations_separate(tmp_path, monkeypatch, field, relative):
    launcher, c = guard_config(tmp_path, monkeypatch)
    c[field] = str(tmp_path / relative)
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher._check_task_write_paths(c)


def _directory_alias(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as error:
        if sys.platform != 'win32':
            pytest.skip(f'Directory aliases unavailable: {error}')
        result = subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(target)], capture_output=True)
        if result.returncode:
            pytest.skip(f'Directory junctions unavailable: {result.stderr!r}')


def test_write_guard_resolves_output_symlink_and_rechecks_after_retarget(tmp_path, monkeypatch):
    launcher, c = guard_config(tmp_path, monkeypatch)
    safe = tmp_path / 'safe-external';safe.mkdir()
    link = tmp_path / 'destination-link'
    _directory_alias(link, safe)
    c['output'] = str(link / 'new-run')
    launcher._check_task_write_paths(c)
    if link.is_symlink():link.unlink()
    else:link.rmdir()  # Remove only this test-created junction, never its target.
    _directory_alias(link, tmp_path / 'ResearchData/SVRDD-official-split')
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher._check_task_write_paths(c)


@pytest.mark.parametrize('directory', [True, False])
def test_write_guard_preserves_external_repository_symlink_targets(tmp_path, monkeypatch, directory):
    launcher, c = guard_config(tmp_path, monkeypatch)
    external = tmp_path / 'external-source'
    external.mkdir()
    target = external if directory else external / 'module.py'
    if not directory:target.write_text('source')
    link = tmp_path / 'code' / ('external-dir' if directory else 'external.py')
    if directory:
        _directory_alias(link, target)
    else:
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError) as error:
            pytest.skip(f'File symlinks unavailable: {error}')
    c['output'] = str(target / 'new-run') if directory else str(target)
    with pytest.raises(ValueError, match='Unsafe write path'):
        launcher._check_task_write_paths(c)
