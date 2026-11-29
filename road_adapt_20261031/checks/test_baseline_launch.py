"""Launch safety uses private fixtures; never starts real training."""
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def launch():
    return importlib.import_module('baseline_launch')


@pytest.fixture
def config(tmp_path):
    return dict(output=str(tmp_path/'new-run'),log=str(tmp_path/'logs/train.log'),
                lock_file=str(tmp_path/'baseline.lock'), minimum_free_gpu_mb=4600,device='0')


def test_lock_is_exclusive_and_releases(launch,tmp_path):
    lock=tmp_path/'run.lock'
    with launch.RunLock(lock):
        with pytest.raises(RuntimeError,match='already'):
            with launch.RunLock(lock):pass
    with launch.RunLock(lock):pass


def test_tee_keeps_unicode_when_console_cannot(launch,tmp_path):
    class Broken:
        def write(self,text):raise UnicodeEncodeError('ascii',text,0,1,'fixture')
        def flush(self):pass
    log=tmp_path/'unicode.log'
    with log.open('w',encoding='utf8') as stream:
        tee=launch.Tee(Broken(),stream);tee.write('天气训练\n');tee.flush()
    assert log.read_text(encoding='utf8')=='天气训练\n'


def test_check_never_creates_output_log_or_lock(launch,config,monkeypatch):
    monkeypatch.setattr(launch,'check_inputs',lambda *a,**k:dict(configured_ready=True,launch_now_ready=False))
    runner=Mock();monkeypatch.setattr(launch,'run_training',runner)
    result=launch.execute(config,Path('fixture.yaml'),check=True)
    assert result['configured_ready'] and not result['launch_now_ready']
    assert not Path(config['output']).exists() and not Path(config['log']).exists()
    assert not Path(config['lock_file']).exists() and not runner.called


def test_gpu_busy_rejects_before_output_or_runner(launch,config,monkeypatch):
    monkeypatch.setattr(launch,'check_inputs',lambda *a,**k:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:1000)
    runner=Mock();monkeypatch.setattr(launch,'run_training',runner)
    with pytest.raises(RuntimeError,match='4600'):
        launch.execute(config,Path('fixture.yaml'))
    assert not Path(config['output']).exists() and not runner.called


def test_bad_input_paths_rejected_before_lock_file_can_mutate_input(launch,config,tmp_path,monkeypatch):
    source=tmp_path/'empty-source-gt.txt';source.write_bytes(b'')
    config['lock_file']=str(source)
    def bad_paths(*args,**kwargs):raise ValueError('Write path overlaps source input')
    monkeypatch.setattr(launch,'check_inputs',bad_paths)
    with pytest.raises(ValueError,match='overlaps'):launch.execute(config,Path('fixture.yaml'))
    assert source.read_bytes()==b''


def test_existing_output_is_never_overwritten(launch,config,monkeypatch):
    Path(config['output']).mkdir()
    monkeypatch.setattr(launch,'check_inputs',lambda *a,**k:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:6000)
    with pytest.raises(FileExistsError):launch.execute(config,Path('fixture.yaml'))


def test_runner_holds_lock_in_same_process(launch,config,monkeypatch):
    monkeypatch.setattr(launch,'check_inputs',lambda *a,**k:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:6000)
    def runner(*args,**kwargs):
        with pytest.raises(RuntimeError):
            with launch.RunLock(config['lock_file']):pass
        print('fixture training 天气')
        return dict(status='completed')
    monkeypatch.setattr(launch,'run_training',runner)
    assert launch.execute(config,Path('fixture.yaml'))['status']=='completed'
    assert 'fixture training 天气' in Path(config['log']).read_text(encoding='utf8')


def test_runtime_arguments_use_only_declared_profile(launch):
    config={k:'fixture' for k in ('data','manifest','train_list','output','weights','clear_reference','protocol_file')}
    config.update(batch=8,updates=6000,eval_updates=[750,1500,2250,3000,4500,6000],lr=1e-5,lrf=.1,
                  seed=1,device='0',schedule_seed=20261126)
    args=launch.runtime_arguments(config,Path('fixture.yaml'))
    assert args[args.index('--execution-profile')+1]=='baseline_fixed_v1'
    assert args[args.index('--seed')+1]=='1'
    assert '--launch-config' in args and '--resume' not in args
    assert launch.runtime_arguments(config,Path('fixture.yaml'),resume=Path('last.pt'))==['--resume',str(Path('last.pt').resolve())]


def test_relative_config_paths_resolve_from_config_file(launch,tmp_path):
    file=tmp_path/'config.yaml'
    file.write_text(yaml.safe_dump(dict(output='run',python=sys.executable)),encoding='utf8')
    parsed=launch.load_config(file)
    assert Path(parsed['output'])==tmp_path/'run'


def test_unknown_fields_rejected(launch,tmp_path):
    file=tmp_path/'config.yaml';file.write_text('patience: 20\n',encoding='utf8')
    with pytest.raises(ValueError,match='Unknown'):launch.load_config(file)
