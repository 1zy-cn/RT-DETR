"""CPU control-flow contracts; no model forward, backward, inference or training."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
import yaml

import weather_online_training as online


def result(clear=.5,weather=.4):
    metric=lambda value:{'metrics/mAP50-95(B)':value}
    groups={name:dict(images=1000,instances=1,metrics=metric(clear if name=='clear' else weather))
            for name in ('clear','fog','rain','lowlight')}
    groups['degraded']=dict(images=3000,instances=3,metrics=metric(weather))
    return dict(metrics=metric(weather),groups=groups,images=4000)


@pytest.fixture
def inputs(tmp_path,monkeypatch):
    # Freeze a private fixture code tree: other agents may still be authoring
    # the real launcher, which must not make CPU control-flow tests race.
    code=tmp_path/'code'
    for name in ('weather_online_training.py','weather_online_render.py','weather_hfc_training.py',
            'weather_validation_groups.py','scripts/run_weather_online_local.py','baseline_launch.py',
            'baseline_readiness.py','train.py','Start-Baseline.ps1','ultralytics/cfg/default.yaml',
            'ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml'):
        path=code/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('private CPU fixture\n')
    monkeypatch.setattr(online,'__file__',str(code/'weather_online_training.py'))
    train=tmp_path/'train.txt';train.write_text('source.png\n')
    valid=tmp_path/'val.txt';valid.write_text('valid.png\n')
    manifest=tmp_path/'manifest.jsonl';manifest.write_text('')
    weights=tmp_path/'b0.pt';weights.write_bytes(b'approved CPU control fixture')
    data=tmp_path/'dataset.yaml'
    data.write_text(yaml.safe_dump(dict(path=str(tmp_path),train='train.txt',val='val.txt',
        nc=7,names={i:str(i) for i in range(7)})))
    from weather_online_render import RENDERER_VERSION
    import weather_online_render
    (tmp_path/'preparation_summary.json').write_text(json.dumps(dict(status='completed',
        manifest_sha256=online.file_sha256(manifest),renderer_version=RENDERER_VERSION,
        renderer_sha256=online.file_sha256(weather_online_render.__file__))))
    reference=tmp_path/'clear_reference.json'
    source_state=tmp_path/'source_run_state.json'
    source_state.write_text(json.dumps(dict(history=[dict(step=0,**result())])))
    reference.write_text(json.dumps(dict(version=1,source_weights_sha256=online.file_sha256(weights),
        renderer_version=RENDERER_VERSION,manifest_sha256=online.file_sha256(manifest),
        val_list_sha256=online.file_sha256(valid),reference=result(),source_run_state=str(source_state),
        source_run_state_sha256=online.file_sha256(source_state))))
    return dict(data=data,manifest=manifest,train=train,valid=valid,weights=weights,reference=reference,
                source_state=source_state,output=tmp_path/'run')


def args_for(inputs,profile='baseline_fixed_v1',extra=()):
    argv=['--data',str(inputs['data']),'--manifest',str(inputs['manifest']),
          '--train-list',str(inputs['train']),'--weights',str(inputs['weights']),
          '--output',str(inputs['output']),'--device','cpu']
    if profile:argv+=['--execution-profile',profile]
    if profile=='baseline_fixed_v1':argv+=['--clear-reference',str(inputs['reference'])]
    return online.make_parser().parse_args(argv+list(extra))


def test_fixed_profile_is_opt_in_and_keeps_the_same_numeric_recipe(inputs):
    fixed=online._protocol_from_args(args_for(inputs))
    engineering=online._protocol_from_args(args_for(inputs,profile=None))
    assert fixed['execution_profile']=='baseline_fixed_v1' and engineering['execution_profile']=='engineering_v1'
    assert fixed['gate_updates']==[] and engineering['gate_updates']==[3000,4500,6000]
    assert fixed['max_wall_seconds']==10800 and engineering['max_wall_seconds']==7200
    for key in ('updates','eval_updates','batch','lr','lrf','seed','schedule_seed','warmup_updates',
                'amp','initial_amp_scale','weight_decay','gradient_clip'):
        assert fixed[key]==engineering[key],key


@pytest.mark.parametrize('extra',[['--updates','3000'],['--eval-updates','3000','4500','6000'],
    ['--batch','4'],['--lr','0.0001'],['--lrf','1.0'],['--schedule-seed','0'],['--smoke-updates','16']])
def test_fixed_profile_cannot_silently_change_the_qualified_recipe(inputs,extra):
    with pytest.raises(ValueError):online._protocol_from_args(args_for(inputs,extra=extra))


def test_common_reference_checks_identity_and_is_frozen(inputs):
    protocol=online._protocol_from_args(args_for(inputs))
    reference=online.load_clear_reference(protocol)
    assert reference['reference']['groups']['clear']['metrics']['metrics/mAP50-95(B)']==.5
    assert reference['sha256']==online.file_sha256(inputs['reference'])
    frozen=online._freeze_inputs(protocol)
    assert str(inputs['reference'].resolve()) in frozen
    saved=json.loads(inputs['reference'].read_text())
    for key in ('source_weights_sha256','renderer_version','manifest_sha256','val_list_sha256'):
        broken=deepcopy(saved);broken[key]='wrong';inputs['reference'].write_text(json.dumps(broken))
        with pytest.raises(ValueError):online.load_clear_reference(protocol)
    inputs['reference'].write_text(json.dumps(saved));inputs['valid'].write_text('different.png\n')
    with pytest.raises(ValueError):online.load_clear_reference(protocol)


def test_fixed_freeze_binds_launcher_config_and_measured_source_state(inputs):
    config=inputs['output'].parent/'launch.yaml';config.write_text('private: fixture\n')
    protocol=online._protocol_from_args(args_for(inputs,extra=['--launch-config',str(config)]))
    frozen=online._freeze_inputs(protocol)
    root=Path(online.__file__).parent
    for file in (config,inputs['source_state'],root/'baseline_launch.py',root/'baseline_readiness.py',root/'train.py',root/'Start-Baseline.ps1'):
        assert str(file.resolve()) in frozen
    inputs['source_state'].write_text('changed source evidence\n')
    with pytest.raises(ValueError,match='source run-state'):online.load_clear_reference(protocol)


def test_selector_uses_common_clear_but_actual_current_weather_origin():
    selection=online.WeatherSelection(result(clear=.4996,weather=.42),clear_reference=.5)
    assert not selection.observe(750,result(clear=.4949,weather=.43))['eligible']
    assert selection.observe(1500,result(clear=.4951,weather=.43))['eligible']
    assert selection.assess(result(clear=.4951,weather=.43))['weather_gain']==pytest.approx(.01)
    restored=online.WeatherSelection.from_state_dict(selection.state_dict())
    assert restored.clear_reference==.5 and restored.state_dict()==selection.state_dict()


def test_reference_must_copy_actual_source_u0(inputs):
    ref=json.loads(inputs['reference'].read_text())
    ref['reference']['groups']['clear']['metrics']['metrics/mAP50-95(B)']=.8
    inputs['reference'].write_text(json.dumps(ref))
    with pytest.raises(ValueError,match='source U0'):
        online.load_clear_reference(online._protocol_from_args(args_for(inputs)))


class ControlModel(torch.nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__();self.linear=torch.nn.Linear(1,1);self.names={i:str(i) for i in range(7)}
        self.nc=7;self.yaml={'weather_hfc':dict(haar=False,freq=False,consistency=False)}
    def load(self,source,verbose=False):self.load_state_dict(source.state_dict())
    def forward(self,*args,**kwargs):raise AssertionError('No model forward is authorized in these CPU controller tests')


class ControlDataset:
    def __init__(self,*args,**kwargs):self.epoch=0
    def __len__(self):return 6000
    def set_epoch(self,epoch):self.epoch=epoch
    def __getitem__(self,index):return {'img':torch.zeros(3,1,1,dtype=torch.uint8)}
    @staticmethod
    def collate_fn(samples):return {'img':torch.stack([sample['img'] for sample in samples])}


@pytest.fixture
def controlled_runner(inputs,monkeypatch):
    import weather_hfc_training
    monkeypatch.setattr(online,'APPROVED_B0_SHA256',online.file_sha256(inputs['weights']))
    monkeypatch.setattr(online,'OnlineWeatherDataset',ControlDataset)
    monkeypatch.setattr(weather_hfc_training,'WeatherHFCModel',ControlModel)
    monkeypatch.setattr(weather_hfc_training.WeatherHFCTrainer,'_load_local_model',staticmethod(lambda path:ControlModel()))
    # A single in-memory source object ensures exact load invariance with no forward.
    source=ControlModel()
    monkeypatch.setattr(weather_hfc_training.WeatherHFCTrainer,'_load_local_model',staticmethod(lambda path:source))
    calls=dict(updates=0,evaluations=0,interrupt=None,unsafe=False,initial_clear=.4998)
    def update(model,batch,optimizer,scaler,ema,counters,**kwargs):
        if calls['interrupt'] is not None and counters.successes==calls['interrupt']:
            if calls['unsafe']:raise online.UnsafeUpdateError('preserve previous safe checkpoint')
            raise KeyboardInterrupt()
        calls['updates']+=1;counters.attempts+=1;counters.successes+=1;ema.updates+=1
        return dict(loss=1.,main_losses=[1.,1.,1.,0.],gradient_norm=1.,retries=0,amp_scale=64.)
    monkeypatch.setattr(online,'perform_update',update)
    class Validation:
        def __init__(self,*args):pass
        def evaluate(self,model):
            calls['evaluations']+=1
            return result(calls['initial_clear'],.4) if calls['evaluations']==1 else result(.4949,.399)
    monkeypatch.setattr(online,'OnlineValidation',Validation)
    return calls


def read_state(inputs):return json.loads((inputs['output']/'run_state.json').read_text())


def test_fixed_runner_does_not_stop_on_failed_effect_assessments(inputs,controlled_runner):
    report=online.run_online(args_for(inputs))
    assert report['status']=='completed' and report['counters']['successes']==6000
    assert not report['assessment']['passed'] and controlled_runner['evaluations']==7
    assert report['integrity']['passed'] is True
    assert report['protocol']['common_ref']['sha256']==online.file_sha256(inputs['reference'])


def test_engineering_default_still_stops_on_its_old_quality_gate(inputs,controlled_runner):
    report=online.run_online(args_for(inputs,profile=None))
    assert report['status']=='acceptance_failed' and report['counters']['successes']==3000
    assert report['protocol']['max_wall_seconds']==7200


def test_end_integrity_failure_cannot_be_reported_as_success(inputs,controlled_runner,monkeypatch):
    update=online.perform_update
    def change_input(*args,**kwargs):
        value=update(*args,**kwargs)
        if controlled_runner['updates']==10:inputs['valid'].write_text('changed-during-run.png\n')
        return value
    monkeypatch.setattr(online,'perform_update',change_input)
    with pytest.raises(ValueError,match='Frozen'):
        online.run_online(args_for(inputs,extra=['--stop-at','750']))
    state=read_state(inputs)
    assert state['status']=='integrity_failed' and state['integrity']['passed'] is False


def test_common_reference_rejects_initial_clear_drift_before_updates(inputs,controlled_runner):
    controlled_runner['initial_clear']=.4994
    with pytest.raises(ValueError,match='drift'):online.run_online(args_for(inputs))
    assert controlled_runner['updates']==0


def test_fixed_safe_interrupt_can_resume_without_changing_horizon(inputs,controlled_runner):
    controlled_runner['interrupt']=11
    with pytest.raises(KeyboardInterrupt):online.run_online(args_for(inputs))
    state=read_state(inputs)
    assert state['status']=='paused_user_interrupt' and state['counters']['successes']==11
    assert state['integrity']['passed'] is True
    controlled_runner['interrupt']=None
    resumed=online.run_online(online.make_parser().parse_args(['--resume',str(inputs['output']/'last.pt'),
        '--stop-at','750']))
    assert resumed['status']=='paused_stop_at' and resumed['counters']['successes']==750
    assert resumed['protocol']['updates']==6000 and resumed['protocol']['gate_updates']==[]


def test_interrupt_during_initial_validation_can_resume_and_remeasure_u0(inputs,controlled_runner,monkeypatch):
    Validation=online.OnlineValidation
    interrupt=[True]
    class InterruptedValidation(Validation):
        def evaluate(self,model):
            if interrupt[0]:raise KeyboardInterrupt()
            return super().evaluate(model)
    monkeypatch.setattr(online,'OnlineValidation',InterruptedValidation)
    with pytest.raises(KeyboardInterrupt):online.run_online(args_for(inputs))
    saved=torch.load(inputs['output']/'last.pt',map_location='cpu',weights_only=False)
    assert saved['status']=='paused_user_interrupt' and saved['selection'] is None and saved['history']==[]
    interrupt[0]=False
    resumed=online.run_online(online.make_parser().parse_args(['--resume',str(inputs['output']/'last.pt'),
        '--stop-at','750']))
    assert resumed['status']=='paused_stop_at' and resumed['history'][0]['step']==0
    assert controlled_runner['evaluations']==2 and resumed['counters']['successes']==750


def test_interrupt_during_final_validation_can_finalize_without_extra_updates(inputs,controlled_runner,monkeypatch):
    Validation=online.OnlineValidation;interrupt=[True]
    class InterruptedFinalValidation(Validation):
        def evaluate(self,model):
            if interrupt[0] and controlled_runner['evaluations']==6:raise KeyboardInterrupt()
            return super().evaluate(model)
    monkeypatch.setattr(online,'OnlineValidation',InterruptedFinalValidation)
    with pytest.raises(KeyboardInterrupt):online.run_online(args_for(inputs))
    saved=torch.load(inputs['output']/'last.pt',map_location='cpu',weights_only=False)
    assert saved['counters']['successes']==6000 and saved['history'][-1]['step']==4500
    interrupt[0]=False
    resumed=online.run_online(online.make_parser().parse_args(['--resume',str(inputs['output']/'last.pt')]))
    assert resumed['status']=='completed' and resumed['history'][-1]['step']==6000
    assert controlled_runner['updates']==6000 and resumed['counters']['successes']==6000


def test_fixed_running_evaluation_checkpoint_resume_and_reference_identity(inputs,controlled_runner):
    online.run_online(args_for(inputs,extra=['--stop-at','750']))
    checkpoint=inputs['output']/'checkpoints/step_000750.pt'
    resumed=online.run_online(online.make_parser().parse_args(['--resume',str(checkpoint),'--stop-at','1500']))
    assert resumed['counters']['successes']==1500 and resumed['status']=='paused_stop_at'
    reference=json.loads(inputs['reference'].read_text());reference['source_run_state_sha256']='b'*64
    inputs['reference'].write_text(json.dumps(reference))
    with pytest.raises(ValueError,match='Frozen'):
        online.run_online(online.make_parser().parse_args(['--resume',str(inputs['output']/'last.pt')]))


@pytest.mark.parametrize('phase',['before_checkpoint','before_copy','after_copy'])
@pytest.mark.parametrize('selected_step',[750,6000])
def test_resume_republishes_selected_best_after_interrupted_evaluation(inputs,controlled_runner,monkeypatch,phase,selected_step):
    import shutil
    selected_name=f'step_{selected_step:06}.pt'
    selected_evaluation=2 if selected_step==750 else 7
    stop=1500 if selected_step==750 else 6000
    class ImprovingValidation:
        def __init__(self,*args):pass
        def evaluate(self,model):
            controlled_runner['evaluations']+=1
            return result(.5,.45 if controlled_runner['evaluations']==selected_evaluation else .4)
    monkeypatch.setattr(online,'OnlineValidation',ImprovingValidation)
    atomic=online.atomic_checkpoint;copy=shutil.copyfile;fired=[False]
    def interrupt_checkpoint(path,value):
        if phase=='before_checkpoint' and Path(path).name==selected_name and not fired[0]:
            fired[0]=True;raise KeyboardInterrupt()
        return atomic(path,value)
    def interrupt_copy(source,dest,*args,**kwargs):
        if phase!='before_checkpoint' and Path(source).name==selected_name and not fired[0]:
            fired[0]=True
            if phase=='after_copy':copy(source,dest,*args,**kwargs)
            raise KeyboardInterrupt()
        return copy(source,dest,*args,**kwargs)
    monkeypatch.setattr(online,'atomic_checkpoint',interrupt_checkpoint)
    monkeypatch.setattr(shutil,'copyfile',interrupt_copy)
    with pytest.raises(KeyboardInterrupt):online.run_online(args_for(inputs,extra=['--stop-at',str(stop)]))
    paused=torch.load(inputs['output']/'last.pt',map_location='cpu',weights_only=False)
    assert fired[0] and paused['selection']['best']['step']==selected_step
    resumed=online.run_online(online.make_parser().parse_args(['--resume',str(inputs['output']/'last.pt'),
        '--stop-at',str(stop)]))
    best=torch.load(inputs['output']/'best.pt',map_location='cpu',weights_only=False)
    assert resumed['selection']['best']['step']==selected_step and best['counters']['successes']==selected_step
    assert resumed['counters']['successes']==stop
    assert resumed['status']==('completed' if stop==6000 else 'paused_stop_at')
    assert online.file_sha256(inputs['output']/'best.pt')==online.file_sha256(inputs['output']/'checkpoints'/selected_name)


def test_unsafe_interrupt_preserves_last_complete_evaluation_checkpoint(inputs,controlled_runner):
    controlled_runner.update(interrupt=751,unsafe=True)
    with pytest.raises(online.UnsafeUpdateError):online.run_online(args_for(inputs))
    saved=torch.load(inputs['output']/'last.pt',map_location='cpu',weights_only=False)
    assert saved['status']=='running' and saved['counters']['successes']==750
    assert read_state(inputs)['previous_safe_checkpoint_preserved'] is True


def test_interrupt_between_update_and_cursor_commit_is_not_publishable(inputs,controlled_runner,monkeypatch):
    update=online.perform_update
    def interrupt_after_update(*args,**kwargs):
        value=update(*args,**kwargs)
        if controlled_runner['updates']==751:raise KeyboardInterrupt()
        return value
    monkeypatch.setattr(online,'perform_update',interrupt_after_update)
    with pytest.raises(KeyboardInterrupt):online.run_online(args_for(inputs))
    saved=torch.load(inputs['output']/'last.pt',map_location='cpu',weights_only=False)
    assert saved['status']=='running' and saved['counters']['successes']==750
    state=read_state(inputs)
    assert state['status']=='failed' and state['previous_safe_checkpoint_preserved'] is True


@pytest.mark.parametrize('bad_status',['completed','smoke_completed','failed','acceptance_failed','wall_budget_stop'])
def test_fixed_resume_rejects_completed_failed_or_hard_budget_states(inputs,controlled_runner,bad_status):
    online.run_online(args_for(inputs,extra=['--stop-at','750']))
    checkpoint=inputs['output']/'last.pt';saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    saved['status']=bad_status;torch.save(saved,checkpoint)
    with pytest.raises(ValueError,match='resume'):
        online.run_online(online.make_parser().parse_args(['--resume',str(checkpoint)]))
