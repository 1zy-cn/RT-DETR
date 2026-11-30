"""Formal launch dispatch and refusal paths; no model training."""
import importlib
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


@pytest.fixture
def launch():return importlib.import_module('formal_baseline_launch')


@pytest.fixture
def config(tmp_path):
    return dict(output=str(tmp_path/'run'),log=str(tmp_path/'logs/run.log'),
        lock_file=str(tmp_path/'logs/run.lock'),device='0',minimum_free_gpu_mb=4600,
        minimum_free_disk_gb=1,epochs=300)


def test_check_is_read_only_and_cannot_dispatch_training(launch,config,monkeypatch):
    monkeypatch.setattr(launch,'check_inputs',lambda c:dict(configured_ready=True,launch_now_ready=False))
    run=Mock();monkeypatch.setattr(launch,'run_training',run)
    assert launch.execute(config,Path('private.yaml'),check=True)['configured_ready']
    assert not run.called and not Path(config['output']).exists()
    assert not Path(config['log']).exists() and not Path(config['lock_file']).exists()


def test_launch_owns_lock_and_writes_utf8_log(launch,config,monkeypatch):
    monkeypatch.setattr(launch,'check_inputs',lambda c:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:6000)
    monkeypatch.setattr(launch,'disk_free_gb',lambda path:100)
    def run(config,path,resume=None):
        with pytest.raises(RuntimeError):
            with launch.RunLock(config['lock_file']):pass
        print('正式训练私有桩')
        return {'status':'completed'}
    monkeypatch.setattr(launch,'run_training',run)
    assert launch.execute(config,Path('private.yaml'))['status']=='completed'
    assert '正式训练私有桩' in Path(config['log']).read_text(encoding='utf8')


@pytest.mark.parametrize('resource',['gpu','disk'])
def test_resource_shortage_refuses_before_training(launch,config,monkeypatch,resource):
    monkeypatch.setattr(launch,'check_inputs',lambda c:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:100 if resource=='gpu' else 6000)
    monkeypatch.setattr(launch,'disk_free_gb',lambda path:0 if resource=='disk' else 100)
    run=Mock();monkeypatch.setattr(launch,'run_training',run)
    with pytest.raises(RuntimeError):launch.execute(config,Path('private.yaml'))
    assert not run.called and not Path(config['output']).exists()


def test_existing_output_requires_exact_own_last_checkpoint(launch,config,monkeypatch,tmp_path):
    monkeypatch.setattr(launch,'check_inputs',lambda c:dict(configured_ready=True))
    Path(config['output']).mkdir()
    with pytest.raises(FileExistsError):launch.execute(config,Path('private.yaml'))
    unrelated=tmp_path/'old.pt';unrelated.write_bytes(b'private old horizon')
    with pytest.raises(ValueError,match='last.pt'):
        launch.execute(config,Path('private.yaml'),resume=unrelated)


def test_formal_dispatch_cannot_fall_back_to_6000_update_runner(launch,config,monkeypatch):
    fake=Mock();fake.run_formal.return_value={'status':'fixture'}
    monkeypatch.setitem(sys.modules,'weather_formal_training',fake)
    launch.run_training(config,Path('private.yaml'))
    fake.run_formal.assert_called_once_with(config,Path('private.yaml'),resume=None)


def test_unknown_legacy_budget_fields_are_rejected_before_assets(launch,tmp_path):
    path=tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump(dict(updates=6000)),encoding='utf8')
    with pytest.raises(ValueError,match='Unknown'):launch.load_config(path)


def test_log_cannot_append_to_the_launch_configuration(launch,config,monkeypatch,tmp_path):
    path=tmp_path/'launch.yaml';path.write_bytes(b'private valid config')
    config['log']=str(path)
    monkeypatch.setattr(launch,'check_inputs',lambda c:dict(configured_ready=True))
    monkeypatch.setattr(launch,'gpu_free_mb',lambda device:6000)
    monkeypatch.setattr(launch,'disk_free_gb',lambda path:100)
    monkeypatch.setattr(launch,'run_training',Mock(return_value={'status':'completed'}))
    with pytest.raises(ValueError,match='write path'):
        launch.execute(config,path)
    assert path.read_bytes()==b'private valid config'
    assert not Path(config['lock_file']).exists()


def test_unavailable_filesystem_root_is_rejected_without_looping(launch,monkeypatch):
    class MissingRoot:
        calls=0
        def resolve(self):return self
        def exists(self):
            self.calls+=1
            assert self.calls<3,'disk traversal repeated an unavailable root'
            return False
        @property
        def parent(self):return self
    missing=MissingRoot()
    monkeypatch.setattr(launch,'Path',lambda path:missing)
    with pytest.raises(FileNotFoundError):launch.disk_free_gb('unavailable volume')
