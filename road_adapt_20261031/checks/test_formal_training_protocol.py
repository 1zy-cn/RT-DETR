"""Pure protocol contracts: no data pixels, models, CUDA or optimizer steps."""
from copy import deepcopy
import csv
import importlib
import math
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


@pytest.fixture
def api():
    if not (ROOT/'formal_training_protocol.py').is_file():
        pytest.skip('Awaiting formal epoch protocol implementation')
    return importlib.import_module('formal_training_protocol')


def test_formal_protocol_module_exists():
    assert (ROOT/'formal_training_protocol.py').is_file(),'Formal epoch protocol has not been implemented'


@pytest.fixture
def config(tmp_path):
    paths=('python','data','manifest','train_list','weights','clear_reference','test_root',
           'output','log','lock_file','protocol_file')
    result={name:str(tmp_path/name) for name in paths}
    result.update(version=1,profile='baseline_formal_v1',configuration='baseline',initialization='b0',
        epochs=300,batch=8,workers=0,device='0',imgsz=640,seed=0,schedule_seed=20261126,
        lr=1e-5,lrf=.1,warmup_updates=64,weight_decay=1e-4,gradient_clip=.1,amp=True,
        initial_amp_scale=64.,val_batch=4,eval_every_epochs=1,stop_policy='fixed_epochs',
        patience=20,min_epochs=24,min_delta=.0001,clear_delta=.005,min_weather_gain=.005,
        max_weather_drawdown=.005,max_batch_attempts=8,max_skip_ratio=.1,
        checkpoint_interval_updates=250,save_period_epochs=6,session_wall_hours=None,
        minimum_free_gpu_mb=4600,minimum_free_disk_gb=10)
    return result


def validation():
    metric={'metrics/precision(B)':.7,'metrics/recall(B)':.6,
            'metrics/mAP50(B)':.72,'metrics/mAP50-95(B)':.46,'fitness':.486}
    groups={name:dict(images=(3000 if name=='degraded' else 1000),metrics=dict(metric))
            for name in ('clear','fog','rain','lowlight','degraded')}
    losses=dict(total=2.,giou=.3,cls=.5,l1=.1,region=0.)
    return dict(images=4000,metrics=metric,groups=groups,validation_losses=losses,
        validation_batches=1000,validation_loss_images=4000,
        validation_loss_scope='eval encoder+selected decoder; DN disabled')


def epoch_row(epoch):
    return dict(epoch=epoch,step=epoch*750,train=dict(total=5.,giou=.2,cls=.6,l1=.1,region=0.),
        train_batches=750,train_images=6000,validation=validation(),
        counters=dict(attempts=epoch*750,successes=epoch*750,skips=0,errors=0),lr=1e-5,
        elapsed_seconds=epoch*100.,selection=dict(eligible=True,selected=epoch==1),
        stopper=dict(plateau=False,should_stop=False,stale_epochs=epoch-1,status='running'))


def test_dynamic_epoch_horizon_has_no_old_hidden_update_or_wall_ceiling(api,config):
    protocol=api.build_formal_protocol(config,'fixture-r1')
    assert protocol['steps_per_epoch']==750 and protocol['total_updates']==225000
    assert protocol['updates']==225000 and protocol['eval_updates']==list(range(750,225001,750))
    assert protocol['max_skips']==22500 and protocol['attempt_cap']==247500
    assert protocol['max_wall_seconds'] is None and protocol['session_wall_seconds'] is None
    assert protocol['gate_updates']==[] and protocol['test_used'] is False
    assert protocol['execution_profile']=='baseline_formal_v1'
    assert config['epochs']==300 and 'total_updates' not in config
    config['epochs']=120
    assert api.build_formal_protocol(config,'fixture-r1')['total_updates']==90000


def test_small_private_horizon_and_session_pause_are_explicit(api,config):
    config.update(epochs=2,min_epochs=1,session_wall_hours=.5,max_skip_ratio=0.)
    protocol=api.build_formal_protocol(config,'fixture-r1')
    assert protocol['total_updates']==1500 and protocol['attempt_cap']==1500
    assert protocol['session_wall_seconds']==1800 and protocol['max_wall_seconds'] is None


@pytest.mark.parametrize('key,value',[
    ('epochs',True),('epochs',0),('epochs',3.5),('batch',7),('batch',0),
    ('profile','baseline_fixed_v1'),('initialization','random'),('configuration','hfc'),
    ('workers',2),('imgsz',512),('device',0),('seed',-1),('seed',2**32),
    ('schedule_seed',False),('lr',float('nan')),('lr',0),('lrf',float('inf')),
    ('warmup_updates',0),('warmup_updates',225000),('weight_decay',-.1),
    ('gradient_clip',0),('amp',1),('initial_amp_scale',-1),('val_batch',False),
    ('eval_every_epochs',2),('stop_policy','automatic'),('patience',0),
    ('min_epochs',301),('min_delta',float('nan')),('clear_delta',-1),
    ('min_weather_gain',2),('max_weather_drawdown',float('inf')),
    ('max_batch_attempts',0),('max_skip_ratio',1),('max_skip_ratio',-.1),
    ('checkpoint_interval_updates',0),('save_period_epochs',False),
    ('session_wall_hours',True),('session_wall_hours',0),('session_wall_hours',float('inf')),
    ('minimum_free_gpu_mb',0),('minimum_free_disk_gb',-1),('weights','   '),('python',False)])
def test_invalid_or_silently_ignored_configuration_is_rejected(api,config,key,value):
    config[key]=value
    with pytest.raises(ValueError):api.validate_formal_config(config)


def test_unknown_and_missing_fields_are_rejected_without_any_filesystem_write(api,config,tmp_path):
    before=list(tmp_path.iterdir());bad=dict(config,updates=6000)
    with pytest.raises(ValueError,match='Unknown'):api.validate_formal_config(bad)
    del config['epochs']
    with pytest.raises(ValueError,match='Missing'):api.validate_formal_config(config)
    assert list(tmp_path.iterdir())==before


def test_formal_profile_cannot_enable_early_stopping(api,config):
    config['stop_policy']='early_stopping'
    with pytest.raises(ValueError,match='fixed_epochs'):api.validate_formal_config(config)


def test_protocol_has_standard_library_only_and_independent_public_fields(api,config):
    import subprocess
    script="import sys; import formal_training_protocol; assert 'torch' not in sys.modules; assert 'cv2' not in sys.modules"
    subprocess.run([sys.executable,'-c',script],cwd=ROOT,check=True)
    assert set(config)==api.CONFIG_FIELDS==api.VALID_CONFIG_KEYS
    returned=api.validate_formal_config(config)
    returned['epochs']=1
    assert config['epochs']==300


def test_epoch_accumulator_uses_all_images_and_resumes_partial_epoch(api):
    meter=api.EpochAccumulator()
    meter.add(dict(loss=4.,main_losses=[2.,3.,4.,0.]),batch_images=8)
    restored=api.EpochAccumulator.from_state_dict(meter.state_dict())
    restored.add(dict(loss=10.,main_losses=[8.,9.,10.,6.]),batch_images=2)
    assert restored.batches==2 and restored.images==10
    assert restored.means()==pytest.approx(dict(total=5.2,giou=3.2,cls=4.2,l1=5.2,region=1.2))
    assert meter.batches==1 and meter.images==8
    restored.reset()
    assert restored.batches==restored.images==0
    with pytest.raises(ValueError,match='empty'):restored.means()


@pytest.mark.parametrize('update,count',[
    (dict(loss=math.nan,main_losses=[1.,2.,3.,0.]),8),
    (dict(loss=1.,main_losses=[1.,2.,math.inf,0.]),8),
    (dict(loss=1.,main_losses=[1.,2.,3.]),8),
    (dict(loss=1.,main_losses=[1.,2.,3.,0.]),True),
    (dict(loss=1.,main_losses=[1.,2.,3.,0.]),0)])
def test_invalid_batch_does_not_partially_commit_accumulator(api,update,count):
    meter=api.EpochAccumulator();meter.add(dict(loss=2.,main_losses=[1.,2.,3.,0.]),8)
    before=meter.state_dict()
    with pytest.raises(ValueError):meter.add(update,count)
    assert meter.state_dict()==before


def test_corrupt_partial_epoch_meter_is_rejected(api):
    meter=api.EpochAccumulator();state=meter.state_dict()
    state['images']=3
    with pytest.raises(ValueError):api.EpochAccumulator.from_state_dict(state)
    state=meter.state_dict();state['sums']['total']=float('nan')
    with pytest.raises(ValueError):api.EpochAccumulator.from_state_dict(state)


def test_accumulator_overflow_does_not_commit(api):
    meter=api.EpochAccumulator();before=meter.state_dict()
    with pytest.raises(ValueError):meter.add(dict(loss=1e308,main_losses=[1.,2.,3.,0.]),8)
    assert meter.state_dict()==before


def test_stopper_restore_rejects_counter_mismatch(api):
    stop=api.FormalStopper();stop.observe(1,.4,True)
    state=stop.state_dict();state['stale_epochs']=1
    with pytest.raises(ValueError):api.FormalStopper.from_state_dict(state)


def test_fixed_budget_only_records_plateau(api):
    stop=api.FormalStopper(patience=2,min_epochs=1,min_delta=.001)
    stop.observe(1,.45,True)
    stop.observe(2,.4505,True)
    decision=stop.observe(3,.46,False)
    assert decision['plateau'] and not decision['should_stop']
    assert decision['best_epoch']==1 and decision['best_weather']==.45
    assert decision['status']=='running'


def test_fixed_300_epochs_does_not_terminate_at_epoch_21_or_on_plateau(api):
    stop=api.FormalStopper(patience=20)
    decisions=[stop.observe(epoch,.45 if epoch==1 else .44,True) for epoch in range(1,301)]
    assert not decisions[19]['plateau'] and decisions[20]['plateau']
    assert all(not value['should_stop'] and value['status']=='running' for value in decisions)
    assert stop.state_dict()['last_epoch']==300 and stop.state_dict()['best_epoch']==1


def test_optional_early_stop_is_resumable_and_honors_minimum_epochs(api):
    stop=api.FormalStopper(stop_policy='early_stopping',patience=2,min_epochs=4,min_delta=.001)
    stop.observe(1,.45,True);stop.observe(2,.45,True)
    assert not stop.observe(3,.4505,True)['should_stop']
    stop=api.FormalStopper.from_state_dict(stop.state_dict())
    decision=stop.observe(4,.45,True)
    assert decision['should_stop'] and decision['status']=='early_stopped'


def test_stopper_rejects_skipped_epochs_nonfinite_scores_and_bad_restore(api):
    stop=api.FormalStopper()
    with pytest.raises(ValueError):stop.observe(2,.4,True)
    with pytest.raises(ValueError):stop.observe(1,float('nan'),True)
    with pytest.raises(ValueError):stop.observe(1,.4,1)
    assert stop.state_dict()['last_epoch']==0
    state=stop.state_dict();state['best_epoch']=2
    with pytest.raises(ValueError):api.FormalStopper.from_state_dict(state)


def test_epoch_csv_has_real_means_and_rewrites_without_duplicates(api,tmp_path):
    path=api.write_epoch_results(tmp_path/'run',[epoch_row(1),epoch_row(2)])
    assert path==tmp_path/'run/results.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==2 and rows[0]['epoch']=='1' and rows[-1]['step']=='1500'
    assert float(rows[0]['train/total_loss'])==5 and float(rows[0]['val/total_loss'])==2
    assert float(rows[0]['group/degraded/mAP50-95(B)'])==.46
    api.write_epoch_results(tmp_path/'run',[epoch_row(1)])
    with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
    assert len(rows)==1


def test_initial_reference_does_not_create_fake_epoch_zero_losses(api,tmp_path):
    path=api.write_epoch_results(tmp_path/'empty',[])
    with path.open(encoding='utf-8-sig',newline='') as stream:assert list(csv.DictReader(stream))==[]
    bad=epoch_row(1);bad['epoch']=0
    with pytest.raises(ValueError):api.write_epoch_results(tmp_path/'bad',[bad])
    assert not (tmp_path/'bad').exists()


@pytest.mark.parametrize('mutation',[
    lambda row:row['train'].update(total=float('nan')),
    lambda row:row['validation'].update(validation_loss_images=3999),
    lambda row:row.update(train_images=5992),
    lambda row:row['counters'].update(successes=749),
    lambda row:row.update(step=749)])
def test_incomplete_or_nonfinite_epoch_cannot_overwrite_results(api,tmp_path,mutation):
    path=api.write_epoch_results(tmp_path,[epoch_row(1)])
    before=path.read_bytes();bad=epoch_row(1);mutation(bad)
    with pytest.raises(ValueError):api.write_epoch_results(tmp_path,[bad])
    assert path.read_bytes()==before


def test_csv_rejects_gaps_and_partial_groups_before_creating_output(api,tmp_path):
    with pytest.raises(ValueError):api.write_epoch_results(tmp_path/'gap',[epoch_row(2)])
    assert not (tmp_path/'gap').exists()
    bad=epoch_row(1);bad['validation']['groups']['rain']['images']=999
    with pytest.raises(ValueError):api.write_epoch_results(tmp_path/'partial',[bad])
    assert not (tmp_path/'partial').exists()


def test_atomic_csv_failure_preserves_old_results_and_cleans_temporary(api,tmp_path,monkeypatch):
    path=api.write_epoch_results(tmp_path,[epoch_row(1)]);before=path.read_bytes()
    def fail(*args):raise OSError('publication interrupted')
    monkeypatch.setattr(api.os,'replace',fail)
    with pytest.raises(OSError,match='publication interrupted'):
        api.write_epoch_results(tmp_path,[epoch_row(1),epoch_row(2)])
    assert path.read_bytes()==before
    assert sorted(child.name for child in tmp_path.iterdir())==['results.csv']
