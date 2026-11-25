"""CPU-only contracts for online weather sampling and exact stream continuation."""
import importlib
import importlib.util
import json
import random
from copy import deepcopy
from collections import Counter

import cv2
import numpy as np
import pytest
import torch


def module(): return importlib.import_module('weather_online_training')


def test_online_training_module_exists():
    assert importlib.util.find_spec('weather_online_training') is not None, 'online training candidate is missing'


def test_rotation_counts_sources_and_cross_cycle_severities():
    schedule=module().OnlineWeatherSchedule([f'source{i:04}' for i in range(6000)],seed=7)
    seen={name:[] for name in schedule.source_ids}
    for epoch in range(12):
        assignments=[schedule.assignment(name,epoch) for name in schedule.source_ids]
        counts=Counter((condition,severity) for condition,severity,seed in assignments)
        assert counts=={('clear',0):3000,('fog',1):500,('fog',2):500,
                       ('rain',1):500,('rain',2):500,('lowlight',1):500,('lowlight',2):500}
        for name,item in zip(schedule.source_ids,assignments): seen[name].append(item)
    for name,items in seen.items():
        assert Counter(condition for condition,_,_ in items[:6])=={'clear':3,'fog':1,'rain':1,'lowlight':1}
        for weather in ('fog','rain','lowlight'):
            first=[severity for condition,severity,_ in items[:6] if condition==weather][0]
            second=[severity for condition,severity,_ in items[6:] if condition==weather][0]
            assert {first,second}=={1,2}


def test_schedule_is_independent_of_order_and_global_rng():
    ids=[f's{i}' for i in range(24)]
    first=module().OnlineWeatherSchedule(ids,seed=12)
    expected={name:first.assignment(name,8) for name in ids}
    random.seed(91);np.random.seed(92);torch.manual_seed(93)
    shuffled=list(reversed(ids))
    second=module().OnlineWeatherSchedule(shuffled,seed=12)
    assert {name:second.assignment(name,8) for name in shuffled}==expected


def test_stream_resume_replays_next_batch_across_epoch_boundary():
    cls=module().EpochBatchStream
    stream=cls(size=24,batch=8,seed=2)
    first=[]
    for _ in range(2): first.extend(stream.indices());stream.advance()
    state=deepcopy(stream.state_dict())
    expected=[]
    for _ in range(6): expected.append((stream.epoch,stream.indices()));stream.advance()
    resumed=cls(size=24,batch=8,seed=2)
    resumed.load_state_dict(state)
    actual=[]
    for _ in range(6): actual.append((resumed.epoch,resumed.indices()));resumed.advance()
    assert actual==expected
    assert len(set(first))==16
    damaged=deepcopy(state);damaged['permutation'][0]=damaged['permutation'][1]
    with pytest.raises(ValueError): resumed.load_state_dict(damaged)


def test_success_clock_cosine_does_not_change_on_resume():
    lr=module().learning_rate
    assert lr(1,6000,1e-5,.1,64)==pytest.approx(1e-5/64)
    assert lr(64,6000,1e-5,.1,64)==pytest.approx(1e-5)
    assert lr(6000,6000,1e-5,.1,64)==pytest.approx(1e-6)
    assert lr(3001,6000,1e-5,.1,64)>lr(4500,6000,1e-5,.1,64)


def result(clear,weather):
    return {'metrics':{'metrics/mAP50-95(B)':weather},'groups':{
        'clear':{'metrics':{'metrics/mAP50-95(B)':clear}},
        'degraded':{'metrics':{'metrics/mAP50-95(B)':weather}}}}


def test_selection_never_relaxes_clear_guard_or_promotes_zero_step():
    controller=module().WeatherSelection(result(.50,.40),clear_delta=.005,min_gain=.005,max_regression=.005)
    assert not controller.observe(10,result(.494,.41))['eligible']
    assert controller.best['step']==0
    assert controller.observe(20,result(.496,.43))['selected']
    assert not controller.observe(30,result(.497,.42))['selected']
    assert not controller.assess(result(.494,.44))['passed']
    assert not controller.assess(result(.496,.42))['passed']
    assert controller.assess(result(.496,.429))['passed']
    restored=module().WeatherSelection.from_state_dict(controller.state_dict())
    assert restored.best==controller.best


def test_selection_protects_b0_if_all_trained_weather_scores_are_worse():
    controller=module().WeatherSelection(result(.5,.4))
    assert not controller.observe(10,result(.50,.399))['selected']
    assert not controller.observe(20,result(.50,.398))['selected']
    assert controller.best['step']==0 and controller.best['weather']==.4
    assert not controller.assess(result(.5,.398))['passed']


def test_latest_gain_must_pass_even_when_an_earlier_checkpoint_was_good():
    controller=module().WeatherSelection(result(.5,.4))
    controller.observe(10,result(.5,.41))
    controller.observe(20,result(.5,.403))
    assessed=controller.assess(result(.5,.403))
    assert assessed['checks']['weather_gain'] is False
    assert assessed['passed'] is False


def test_drawdown_includes_clear_ineligible_weather_peaks():
    controller=module().WeatherSelection(result(.5,.4))
    controller.observe(10,result(.49,.43))
    controller.observe(20,result(.5,.42))
    assessed=controller.assess(result(.5,.42))
    assert assessed['latest_weather_regression']==pytest.approx(.01)
    assert assessed['checks']['latest_weather_retained'] is False


def test_validation_context_preserves_all_training_rng_and_modes():
    model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2))
    model.train();model[1].eval()
    random.seed(41);np.random.seed(42);torch.manual_seed(43)
    states=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    with module().preserve_training_state(model):
        model.eval();random.random();np.random.rand();torch.rand(4)
    assert model.training and not model[1].training
    assert random.getstate()==states[0]
    assert np.array_equal(np.random.get_state()[1],states[1][1])
    assert torch.equal(torch.get_rng_state(),states[2])


class RememberRGB:
    def __init__(self): self.shapes=[]
    def __call__(self,image,condition,severity,seed):
        self.shapes.append(image.shape)
        return (255-image).copy(),{'input_shape':list(image.shape),'seed':seed}


@pytest.fixture
def source_data(tmp_path):
    rows=[]
    for i in range(12):
        image=tmp_path/'train/images'/f's{i:02}.png';image.parent.mkdir(parents=True,exist_ok=True)
        label=tmp_path/'train/labels'/f's{i:02}.txt';label.parent.mkdir(parents=True,exist_ok=True)
        values=np.zeros((32,48,3),dtype=np.uint8);values[:]=[11,51,101]
        cv2.imwrite(str(image),values)
        label.write_text('' if i==0 else '0 .5 .5 .4 .2\n')
        rows.append(dict(original_id=f's{i:02}',split='train',condition='clear',severity=0,
                         source_image=str(image),output_image=str(image),output_label=str(label),width=48,height=32))
    manifest=tmp_path/'manifest.jsonl';manifest.write_text('\n'.join(json.dumps(row) for row in rows))
    return manifest,rows


def make_dataset(source_data,renderer):
    from ultralytics.cfg import get_cfg
    manifest,rows=source_data
    hyp=get_cfg(overrides={key:0. for key in ('hsv_h','hsv_s','hsv_v','mosaic','mixup','copy_paste',
                      'degrees','translate','scale','shear','perspective','fliplr','flipud')})
    return module().OnlineWeatherDataset(manifest=manifest,split='train',load_reference=False,
        renderer=renderer,renderer_version='cpu-test',schedule_seed=4,img_path=str(manifest.parent/'train/images'),
        imgsz=64,batch_size=2,augment=True,hyp=hyp,rect=False,cache=None,
        data={'nc':7,'names':{i:str(i) for i in range(7)}})


def test_render_happens_at_original_resolution_once_and_metadata_matches(source_data,monkeypatch):
    renderer=RememberRGB();dataset=make_dataset(source_data,renderer)
    index=next(i for i,(row,_) in enumerate(dataset.pair_rows)
               if dataset.schedule.assignment(row['original_id'],0)[0]!='clear')
    path=dataset.im_files[index];before=open(path,'rb').read()
    original_resize=cv2.resize;resizes=[]
    def resize(image,size,*args,**kwargs):
        resizes.append((image.shape,size));return original_resize(image,size,*args,**kwargs)
    monkeypatch.setattr(cv2,'resize',resize)
    sample=dataset[index]
    assert renderer.shapes==[(32,48,3)]
    assert resizes==[((32,48,3),(64,64))]
    expected=dataset.schedule.assignment(sample['original_id'],0)
    assert (sample['condition'],sample['severity'],sample['online_seed'])==expected
    assert sample['img'].shape==(3,64,64) and sample['cls'].ndim==2
    assert sample['img'][:,0,0].tolist()==[154,204,244], 'Format must still emit RGB'
    assert open(path,'rb').read()==before
    assert tuple(sample['ori_shape'])==(32,48)


def test_epoch_changes_are_deterministic_without_stale_weather_cache(source_data):
    renderer=RememberRGB();dataset=make_dataset(source_data,renderer)
    dataset.set_epoch(0);first=[(dataset[i]['condition'],dataset[i]['severity']) for i in range(12)]
    dataset.set_epoch(1);second=[(dataset[i]['condition'],dataset[i]['severity']) for i in range(12)]
    dataset.set_epoch(0);again=[(dataset[i]['condition'],dataset[i]['severity']) for i in range(12)]
    assert first==again and first!=second
    assert dataset[0]['cls'].shape==(0,1)


class TinyBN(torch.nn.Module):
    def __init__(self):
        super().__init__();self.bn=torch.nn.BatchNorm1d(2);self.weight=torch.nn.Parameter(torch.ones(2))
    def forward(self,batch):
        y=self.bn(batch['img']);loss=(y*self.weight+torch.rand_like(y)*.03).square().mean()
        return loss,torch.stack([loss.detach()]*4)


class RetryScaler:
    def __init__(self,skip_first=False):self.value=64.;self.skip_first=skip_first;self.calls=0
    def scale(self,loss):return loss
    def get_scale(self):return self.value
    def unscale_(self,optimizer):pass
    def step(self,optimizer):
        self.calls+=1
        if not(self.skip_first and self.calls==1):optimizer.step()
    def update(self):
        if self.skip_first and self.calls==1:self.value/=2
    def state_dict(self):return dict(value=self.value,calls=self.calls,skip_first=self.skip_first)
    def load_state_dict(self,state):self.value=state['value'];self.calls=state['calls'];self.skip_first=state['skip_first']


def test_transaction_and_checkpoint_controller_are_available():
    assert hasattr(module(),'perform_update'),'transactional same-batch update controller missing'
    assert hasattr(module(),'make_checkpoint'),'complete online checkpoint controller missing'


def test_amp_retry_rolls_back_bn_and_rng_before_replaying_same_batch():
    from ultralytics.utils.torch_utils import ModelEMA
    cls=module();torch.manual_seed(71)
    model=TinyBN();reference=deepcopy(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.01);refopt=torch.optim.AdamW(reference.parameters(),lr=.01)
    ema=ModelEMA(model);refema=ModelEMA(reference)
    batch={'img':torch.tensor([[1.,2.],[3.,5.]])}
    rng=cls.capture_rng();expected_counts=cls.RunCounters()
    cls.perform_update(reference,batch,refopt,RetryScaler(),refema,expected_counts,amp=False)
    expected_rng=torch.get_rng_state()
    cls.restore_rng(rng);counts=cls.RunCounters()
    cls.perform_update(model,batch,opt,RetryScaler(skip_first=True),ema,counts,amp=False)
    assert (counts.attempts,counts.successes,counts.skips)==(2,1,1)
    assert model.bn.num_batches_tracked.item()==1 and ema.updates==1
    for name,value in model.state_dict().items():assert torch.equal(value,reference.state_dict()[name]),name
    assert torch.equal(torch.get_rng_state(),expected_rng)


def test_checkpoint_restores_optimizer_rng_and_next_stream_position():
    from ultralytics.utils.torch_utils import ModelEMA
    cls=module();torch.manual_seed(81)
    model=TinyBN();opt=torch.optim.AdamW(model.parameters(),lr=.01);ema=ModelEMA(model)
    scaler=RetryScaler();stream=cls.EpochBatchStream(24,2,1);counts=cls.RunCounters()
    batch={'img':torch.tensor([[1.,2.],[3.,5.]])}
    for _ in range(2):cls.perform_update(model,batch,opt,scaler,ema,counts,amp=False);stream.advance()
    saved=cls.make_checkpoint(model,ema,opt,scaler,stream,counts,None,[],{'updates':6000},{},0.,'running')
    expected_indices=stream.indices()
    cls.perform_update(model,batch,opt,scaler,ema,counts,amp=False)
    expected={name:value.clone() for name,value in model.state_dict().items()}
    resumed=TinyBN();newopt=torch.optim.AdamW(resumed.parameters(),lr=.5);newema=ModelEMA(resumed)
    newscaler=RetryScaler();newstream=cls.EpochBatchStream(24,2,1);newcounts=cls.RunCounters()
    cls.restore_checkpoint(saved,resumed,newema,newopt,newscaler,newstream,newcounts)
    assert newstream.indices()==expected_indices and newcounts.successes==2
    assert newopt.param_groups[0]['lr']==.01
    cls.perform_update(resumed,batch,newopt,newscaler,newema,newcounts,amp=False)
    for name,value in resumed.state_dict().items():assert torch.equal(value,expected[name]),name


def test_completed_input_marker_is_required_and_bound_to_renderer(tmp_path):
    import weather_online_render
    manifest=tmp_path/'manifest.jsonl';manifest.write_text('{}\n')
    summary=dict(status='running',manifest_sha256=module().file_sha256(manifest),
        renderer_version=weather_online_render.RENDERER_VERSION,
        renderer_sha256=module().file_sha256(weather_online_render.__file__))
    marker=tmp_path/'preparation_summary.json';marker.write_text(json.dumps(summary))
    with pytest.raises(ValueError):module().validate_prepared_inputs(manifest)
    summary['status']='completed';summary['renderer_sha256']='wrong';marker.write_text(json.dumps(summary))
    with pytest.raises(ValueError):module().validate_prepared_inputs(manifest)
    summary['renderer_sha256']=module().file_sha256(weather_online_render.__file__);marker.write_text(json.dumps(summary))
    assert module().validate_prepared_inputs(manifest)['status']=='completed'


def test_persistent_workers_observe_epoch_changes_without_rng_dependence(source_data):
    dataset=make_dataset(source_data,RememberRGB())
    loader=torch.utils.data.DataLoader(dataset,batch_size=4,num_workers=2,persistent_workers=True,
        collate_fn=dataset.collate_fn,generator=torch.Generator().manual_seed(8))
    try:
        dataset.set_epoch(0)
        first=[item for batch in loader for item in zip(batch['condition'],batch['severity'])]
        dataset.set_epoch(1)
        second=[item for batch in loader for item in zip(batch['condition'],batch['severity'])]
        expected=[dataset.schedule.assignment(row['original_id'],1)[:2] for row,_ in dataset.pair_rows]
        assert second==expected and second!=first
    finally:
        if loader._iterator is not None:loader._iterator._shutdown_workers()


def test_final_quality_gate_is_part_of_the_frozen_protocol(tmp_path):
    args=module().make_parser().parse_args(['--data',str(tmp_path/'data.yaml'),
        '--manifest',str(tmp_path/'manifest.jsonl'),'--train-list',str(tmp_path/'train.txt'),
        '--output',str(tmp_path/'out')])
    protocol=module()._protocol_from_args(args)
    assert protocol['gate_updates']==[3000,4500,6000]
    assert protocol['schedule_seed']==20261126 and protocol['seed']==0


def test_main_pause_requires_an_evaluated_checkpoint_boundary(tmp_path):
    args=module().make_parser().parse_args(['--data',str(tmp_path/'data.yaml'),
        '--manifest',str(tmp_path/'manifest.jsonl'),'--train-list',str(tmp_path/'train.txt'),
        '--output',str(tmp_path/'out'),'--stop-at','100'])
    with pytest.raises(ValueError,match='evaluation boundary'):
        module().run_online(args)


class PartiallyFailingAdamW(torch.optim.AdamW):
    def step(self,closure=None):
        super().step(closure)
        raise RuntimeError('simulated partial optimizer failure')


class FailingPostStepZeroAdamW(torch.optim.AdamW):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.zero_calls = 0
    def zero_grad(self, *args, **kwargs):
        self.zero_calls += 1
        if self.zero_calls == 2:
            raise RuntimeError('post-step gradient cleanup failed')
        return super().zero_grad(*args, **kwargs)


def test_post_optimizer_cleanup_failure_cannot_publish_unsafe_checkpoint():
    from ultralytics.utils.torch_utils import ModelEMA
    cls = module(); model = TinyBN(); ema = ModelEMA(model)
    optimizer = FailingPostStepZeroAdamW(model.parameters(), lr=.01)
    counters = cls.RunCounters()
    with pytest.raises(cls.UnsafeUpdateError, match='safe checkpoint'):
        cls.perform_update(model, {'img': torch.tensor([[1., 2.], [3., 5.]])},
                           optimizer, RetryScaler(), ema, counters, amp=False)


def test_checkpoint_rejects_incomplete_attempt_accounting():
    from ultralytics.utils.torch_utils import ModelEMA
    cls = module(); model = TinyBN(); ema = ModelEMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    counters = cls.RunCounters(attempts=1)
    with pytest.raises(cls.UnsafeUpdateError):
        cls.make_checkpoint(model, ema, optimizer, RetryScaler(), cls.EpochBatchStream(24, 2),
                            counters, None, [], {'updates': 6000}, {}, 0., 'failed')


def test_main_eval_schedule_cannot_skip_predeclared_quality_gates(tmp_path):
    args = module().make_parser().parse_args(['--data', str(tmp_path / 'data.yaml'),
        '--manifest', str(tmp_path / 'manifest.jsonl'), '--train-list', str(tmp_path / 'train.txt'),
        '--output', str(tmp_path / 'out'), '--eval-updates', '6000'])
    with pytest.raises(ValueError, match='gate'):
        module()._protocol_from_args(args)


def test_input_freeze_includes_validation_list_and_rejects_train_mismatch(tmp_path):
    import yaml
    cls = module()
    train = tmp_path / 'train.txt'; train.write_text('source.png\n')
    valid = tmp_path / 'val.txt'; valid.write_text('fixed_view.png\n')
    manifest = tmp_path / 'manifest.jsonl'; manifest.write_text('')
    weights = tmp_path / 'weights.pt'; weights.write_bytes(b'fixture')
    (tmp_path / 'preparation_summary.json').write_text('{}')
    data = tmp_path / 'dataset.yaml'
    config = {'path': str(tmp_path), 'train': 'train.txt', 'val': 'val.txt'}
    data.write_text(yaml.safe_dump(config))
    protocol = dict(data=str(data), manifest=str(manifest), train_list=str(train),
                    weights=str(weights), protocol_file=None)
    frozen = cls._freeze_inputs(protocol)
    assert str(valid.resolve()) in frozen
    valid.write_text('changed_fixed_view.png\n')
    with pytest.raises(ValueError, match='Frozen'):
        cls._verify_frozen(frozen)
    config['train'] = 'different_train.txt'; data.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='train'):
        cls._freeze_inputs(protocol)


def test_partial_optimizer_failure_is_explicitly_not_checkpoint_safe():
    from ultralytics.utils.torch_utils import ModelEMA
    cls=module();model=TinyBN();optimizer=PartiallyFailingAdamW(model.parameters(),lr=.01)
    assert hasattr(cls,'UnsafeUpdateError'),'partially updated weights must never overwrite the previous safe checkpoint'
    counts=cls.RunCounters()
    with pytest.raises(cls.UnsafeUpdateError,match='previous safe checkpoint'):
        cls.perform_update(model,{'img':torch.tensor([[1.,2.],[3.,5.]])},optimizer,
            RetryScaler(),ModelEMA(model),counts,amp=False)
    assert counts.successes==0 and counts.errors==1
