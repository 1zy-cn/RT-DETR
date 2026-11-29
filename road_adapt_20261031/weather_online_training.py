"""Opt-in online-weather baseline, independent of legacy weather experiments."""
from contextlib import contextmanager
from copy import deepcopy
from collections import Counter
from dataclasses import dataclass,asdict
import hashlib
import json
import math
from pathlib import Path
import random

import cv2
import numpy as np
import torch

from weather_hfc_training import PairedWeatherDataset

STREAM_VERSION = 1
APPROVED_B0_SHA256 = 'faf76f76820986b8affaa2de9d91c0c7c3a76c105de3814430d87735d1bcd69b'


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,parts)).encode()).digest()[:8],'big') % (2**63-1)


class OnlineWeatherSchedule:
    """Six source blocks: three clear slots and one slot for each weather."""
    def __init__(self,source_ids,seed=0,renderer_version='online-source-v1'):
        self.source_ids=list(source_ids)
        if (not self.source_ids or len(set(self.source_ids))!=len(self.source_ids)
                or len(self.source_ids)%12):
            raise ValueError('Online schedule requires distinct source IDs and a count divisible by 12')
        self.seed=int(seed)
        self.renderer_version=str(renderer_version)
        ranked=sorted(self.source_ids,key=lambda name:hashlib.sha256(f'online-source-v1:{seed}:{name}'.encode()).digest())
        self.ranks={name:index for index,name in enumerate(ranked)}
        self.block_size=len(ranked)//6

    def assignment(self,source_id,epoch):
        if type(epoch) is not int or epoch<0: raise ValueError('epoch must be a nonnegative integer')
        rank=self.ranks[source_id]
        slot=(rank//self.block_size+epoch)%6
        condition=('clear','clear','clear','fog','rain','lowlight')[slot]
        severity=0 if condition=='clear' else 1+((rank%self.block_size)//(self.block_size//2)+epoch//6)%2
        seed=_seed(self.renderer_version,self.seed,epoch,source_id,condition,severity)
        return condition,severity,seed


class OnlineWeatherDataset(PairedWeatherDataset):
    """Render at original resolution, then apply the native square resize once.

    Cached clear images are safe to reuse. Weather images never enter the native
    RAM buffer, so neither an epoch change nor worker order can reuse stale noise.
    """
    def __init__(self,*args,schedule_seed=0,epoch=0,renderer=None,renderer_version=None,**kwargs):
        if kwargs.get('split')!='train' or kwargs.get('load_reference',True):
            raise ValueError('Online baseline dataset requires split=train and load_reference=False')
        if kwargs.get('cache') not in (None,False):
            raise ValueError('Online dataset disallows image caching modes')
        if renderer is None:
            from weather_online_render import render_weather,RENDERER_VERSION
            renderer,renderer_version=render_weather,RENDERER_VERSION
        self.renderer=renderer
        self.renderer_version=str(renderer_version)
        self._epoch_shared=torch.tensor([epoch],dtype=torch.int64).share_memory_()
        self._render_parameters={}
        super().__init__(*args,**kwargs)
        rows=[row for row,_ in self.pair_rows]
        if any(row['condition']!='clear' or row['severity']!=0 for row in rows):
            raise ValueError('Online training list must contain only original clear-reference rows')
        self.schedule=OnlineWeatherSchedule([row['original_id'] for row in rows],schedule_seed,self.renderer_version)
        self.set_epoch(epoch)

    def set_epoch(self,epoch):
        if type(epoch) is not int or epoch<0:raise ValueError('epoch must be a nonnegative integer')
        self._epoch_shared[0]=epoch

    @property
    def epoch(self):return int(self._epoch_shared.item())

    def load_image(self,i,rect_mode=False):
        if rect_mode:raise ValueError('Online weather requires native square-stretched geometry')
        row=self._pair_for(self.im_files[i])[0]
        condition,severity,seed=self.schedule.assignment(row['original_id'],self.epoch)
        if condition=='clear':
            self._render_parameters[i]={}
            return super().load_image(i,rect_mode=False)
        if Path(self.im_files[i]).with_suffix('.npy').exists():
            raise ValueError('Existing NPY sidecar is unsupported and left unchanged')
        image=cv2.imread(self.im_files[i])
        if image is None:raise FileNotFoundError(self.im_files[i])
        original_hw=image.shape[:2]
        rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        transformed,parameters=self.renderer(rgb,condition,severity,seed)
        if not isinstance(transformed,np.ndarray) or transformed.dtype!=np.uint8 or transformed.shape!=rgb.shape:
            raise ValueError('Renderer violated the same-shape RGB uint8 contract')
        image=cv2.cvtColor(transformed,cv2.COLOR_RGB2BGR)
        if image.shape[:2]!=(self.imgsz,self.imgsz):
            image=cv2.resize(image,(self.imgsz,self.imgsz),interpolation=cv2.INTER_LINEAR)
        self._render_parameters[i]=deepcopy(parameters)
        return image,original_hw,image.shape[:2]

    def __getitem__(self,index):
        sample=super().__getitem__(index)
        condition,severity,seed=self.schedule.assignment(sample['original_id'],self.epoch)
        sample.update(condition=condition,severity=severity,online_seed=seed,
            online_epoch=self.epoch,renderer_version=self.renderer_version,
            weather_params=deepcopy(self._render_parameters[index]),
            consistency_eligible=condition!='clear')
        return sample


class EpochBatchStream:
    """A reproducible permutation plus an explicit next-batch cursor."""
    def __init__(self,size,batch,seed=0):
        if type(size) is not int or type(batch) is not int or size<1 or batch<1 or size%batch:
            raise ValueError('Source count must be positive and divisible by the physical batch')
        self.size,self.batch,self.seed=size,batch,int(seed)
        self.epoch=self.batch_position=0
        self.permutation=self._permutation(0)

    def _permutation(self,epoch):
        generator=torch.Generator().manual_seed(_seed('online-stream-v1',self.seed,epoch))
        return torch.randperm(self.size,generator=generator).tolist()

    def indices(self):
        start=self.batch_position*self.batch
        return self.permutation[start:start+self.batch]

    def advance(self):
        self.batch_position+=1
        if self.batch_position==self.size//self.batch:
            self.epoch+=1;self.batch_position=0;self.permutation=self._permutation(self.epoch)

    def state_dict(self):
        return dict(version=STREAM_VERSION,size=self.size,batch=self.batch,seed=self.seed,
                    epoch=self.epoch,batch_position=self.batch_position,permutation=list(self.permutation))

    def load_state_dict(self,state):
        for key,value in [('version',STREAM_VERSION),('size',self.size),('batch',self.batch),('seed',self.seed)]:
            if state.get(key)!=value:raise ValueError('Incompatible online stream '+key)
        epoch,position=state.get('epoch'),state.get('batch_position')
        if type(epoch) is not int or epoch<0 or type(position) is not int or not 0<=position<self.size//self.batch:
            raise ValueError('Invalid online stream cursor')
        expected=self._permutation(epoch)
        if state.get('permutation')!=expected:raise ValueError('Saved online stream permutation differs')
        self.epoch,self.batch_position,self.permutation=epoch,position,expected


def learning_rate(step,total,lr,lrf,warmup=64):
    if not 1<=step<=total or not 0<warmup<total or not 0<lr or not 0<lrf<=1:
        raise ValueError('Invalid successful-update LR schedule')
    if step<=warmup:return lr*step/warmup
    phase=(step-warmup)/(total-warmup)
    return lr*(lrf+(1-lrf)*(1+math.cos(math.pi*phase))/2)


def capture_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:torch.cuda.set_rng_state_all(state['cuda'])


@contextmanager
def preserve_training_state(*models):
    state=capture_rng()
    modes={id(module):(module,module.training) for model in models for module in model.modules()}
    try:yield
    finally:
        restore_rng(state)
        for module,training in modes.values():module.training=training


class WeatherSelection:
    """Predeclared weather objective constrained by unchanged clear-AP retention."""
    def __init__(self,initial,clear_delta=.005,min_gain=.005,max_regression=.005,clear_reference=None):
        self.initial=deepcopy(initial)
        self.clear_delta=float(clear_delta);self.min_gain=float(min_gain);self.max_regression=float(max_regression)
        if min(self.clear_delta,self.min_gain,self.max_regression)<0:raise ValueError('Invalid selection margins')
        clear,weather=self.scores(initial)
        self.clear_reference=clear if clear_reference is None else float(clear_reference)
        if not math.isfinite(self.clear_reference) or not 0<=self.clear_reference<=1:
            raise ValueError('Invalid shared clear reference')
        self.best=dict(step=0,clear=clear,weather=weather,result=deepcopy(initial))
        self.maximum_weather=weather

    @staticmethod
    def scores(result):
        key='metrics/mAP50-95(B)'
        clear=float(result['groups']['clear']['metrics'][key])
        weather=float(result['groups']['degraded']['metrics'][key])
        if not math.isfinite(clear) or not math.isfinite(weather):raise ValueError('Nonfinite selection score')
        return clear,weather

    def observe(self,step,result):
        if type(step) is not int or step<1:raise ValueError('Only trained checkpoints can be selected')
        clear,weather=self.scores(result);start_clear=self.clear_reference
        self.maximum_weather=max(self.maximum_weather,weather)
        eligible=clear>=start_clear-self.clear_delta-1e-12
        selected=eligible and weather>self.best['weather']
        if selected:self.best=dict(step=step,clear=clear,weather=weather,result=deepcopy(result))
        return dict(eligible=eligible,selected=selected,clear=clear,weather=weather,
                    minimum_clear=start_clear-self.clear_delta)

    def assess(self,latest):
        clear,weather=self.scores(latest);_,start_weather=self.scores(self.initial);start_clear=self.clear_reference
        trained_best=self.best['step']>0
        gain=weather-start_weather
        regression=max(self.maximum_weather,weather)-weather
        checks=dict(eligible_trained_checkpoint=trained_best,
            weather_gain=trained_best and gain>=self.min_gain-1e-12,
            latest_clear_preserved=clear>=start_clear-self.clear_delta-1e-12,
            latest_weather_retained=trained_best and regression<=self.max_regression+1e-12)
        return dict(passed=all(checks.values()),checks=checks,weather_gain=gain,
                    latest_weather_regression=regression,clear_delta=self.clear_delta,
                    scope='Single-seed bounded engineering validation, not final thesis efficacy')

    def state_dict(self):
        return dict(initial=deepcopy(self.initial),clear_delta=self.clear_delta,min_gain=self.min_gain,
                    max_regression=self.max_regression,best=deepcopy(self.best),maximum_weather=self.maximum_weather,
                    clear_reference=self.clear_reference)

    @classmethod
    def from_state_dict(cls,state):
        instance=cls(state['initial'],state['clear_delta'],state['min_gain'],state['max_regression'],state.get('clear_reference'))
        instance.best=deepcopy(state['best'])
        instance.maximum_weather=float(state['maximum_weather'])
        return instance


@dataclass
class RunCounters:
    attempts:int=0
    successes:int=0
    skips:int=0
    errors:int=0

    def state_dict(self):return asdict(self)

    def load_state_dict(self,state):
        if (set(state)!=set(asdict(self)) or any(type(value) is not int or value<0 for value in state.values())
                or state['attempts']!=state['successes']+state['skips']+state['errors']):
            raise ValueError('Invalid successful-update counters')
        for key,value in state.items():setattr(self,key,value)


class TrainingSafetyStop(RuntimeError):pass
class NonFiniteTrainingError(TrainingSafetyStop):pass
class UnsafeUpdateError(TrainingSafetyStop):pass


def _bn_snapshot(model):
    return [(buffer,buffer.detach().clone()) for layer in model.modules()
        if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm)
        for buffer in layer.buffers(recurse=False) if buffer is not None]


def _restore_bn(snapshot):
    with torch.no_grad():
        for buffer,value in snapshot:buffer.copy_(value)


def perform_update(model,batch,optimizer,scaler,ema,counters,amp=True,
                   max_attempts=8,attempt_cap=6600,max_skips=600,clip=.1):
    """Retry the same batch after an AMP skip, restoring BN and training RNG.

    The lower scaler is deliberately retained. Optimizer/EMA and the caller's
    stream cursor advance only on a successful update. A nonfinite forward
    aborts immediately, with pre-batch BN/RNG restored for the safety checkpoint.
    """
    snapshot=_bn_snapshot(model);rng=capture_rng()
    for retry in range(max_attempts):
        if counters.attempts>=attempt_cap:raise TrainingSafetyStop('Global optimizer-attempt cap reached')
        counters.attempts+=1
        optimizer_started=False
        try:
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):loss,items=model(batch)
            if not torch.isfinite(loss).item():raise NonFiniteTrainingError('Nonfinite forward loss')
            before=scaler.get_scale()
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
            if not amp and not torch.isfinite(norm):raise NonFiniteTrainingError('Nonfinite FP32 gradient')
            statistics=dict(loss=float(loss.detach()),main_losses=[float(value) for value in items.detach()],
                            gradient_norm=float(norm),retries=retry)
            optimizer_started=True
            scaler.step(optimizer);scaler.update()
            skipped=scaler.get_scale()<before
            if skipped:
                # A known skip did not mutate optimizer parameters. Account for
                # it before cleanup, so failures still have complete counters.
                optimizer_started=False
                counters.skips+=1
                _restore_bn(snapshot);restore_rng(rng)
                optimizer.zero_grad(set_to_none=True)
                if counters.skips>max_skips:raise TrainingSafetyStop('Global AMP-skip cap reached')
                continue
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            result=dict(**statistics,amp_scale=float(scaler.get_scale()))
            counters.successes+=1
            return result
        except BaseException as exc:
            if counters.attempts>counters.successes+counters.skips+counters.errors:
                counters.errors+=1
            if optimizer_started:
                raise UnsafeUpdateError('Optimizer/EMA commit may be partial; preserve the previous safe checkpoint') from exc
            _restore_bn(snapshot);restore_rng(rng)
            optimizer.zero_grad(set_to_none=True)
            raise
    raise TrainingSafetyStop('Same-batch AMP retry limit reached')


def make_checkpoint(model,ema,optimizer,scaler,stream,counters,selection,history,protocol,frozen,elapsed,status):
    try:RunCounters().load_state_dict(counters.state_dict())
    except ValueError as exc:
        raise UnsafeUpdateError('Incomplete attempt accounting; preserve the previous safe checkpoint') from exc
    if counters.successes!=stream.epoch*(stream.size//stream.batch)+stream.batch_position:
        raise UnsafeUpdateError('Update/cursor commit differs; preserve the previous safe checkpoint')
    if int(ema.updates)!=counters.successes:
        raise UnsafeUpdateError('EMA/update commit differs; preserve the previous safe checkpoint')
    return dict(version=1,model=deepcopy(model).cpu().float(),ema=deepcopy(ema.ema).cpu().float(),
        optimizer=deepcopy(optimizer.state_dict()),scaler=deepcopy(scaler.state_dict()),
        ema_updates=int(ema.updates),stream=stream.state_dict(),counters=counters.state_dict(),rng=capture_rng(),
        selection=selection.state_dict() if selection is not None else None,history=deepcopy(history),
        protocol=deepcopy(protocol),frozen=deepcopy(frozen),elapsed_wall_seconds=float(elapsed),status=status)


def restore_checkpoint(saved,model,ema,optimizer,scaler,stream,counters):
    if saved.get('version')!=1:raise ValueError('Unsupported online checkpoint version')
    model.load_state_dict(saved['model'].float().state_dict(),strict=True)
    ema.ema.load_state_dict(saved['ema'].float().state_dict(),strict=True)
    optimizer.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
    stream.load_state_dict(saved['stream']);counters.load_state_dict(saved['counters'])
    ema.updates=int(saved['ema_updates'])
    if ema.updates!=counters.successes:raise ValueError('EMA count differs from successful updates')
    restore_rng(saved['rng'])
    return WeatherSelection.from_state_dict(saved['selection']) if saved['selection'] is not None else None


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(1048576),b''):digest.update(block)
    return digest.hexdigest()


def atomic_json(path,value):
    import os,tempfile
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,suffix='.tmp',delete=False) as stream:
        temporary=Path(stream.name);json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    try:os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()


def atomic_checkpoint(path,value):
    import os,tempfile
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.tmp',delete=False) as stream:temporary=Path(stream.name)
    try:torch.save(value,temporary);os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()


@contextmanager
def prevent_sleep():
    """Keep only the system awake; release the dedicated thread's request finally."""
    import os,threading
    if os.name!='nt':yield;return
    stop=threading.Event()
    def hold():
        import ctypes
        setter=ctypes.windll.kernel32.SetThreadExecutionState
        try:
            setter(0x80000001)
            while not stop.wait(20):setter(0x80000001)
        finally:setter(0x80000000)
    worker=threading.Thread(target=hold,name='online-weather-awake',daemon=True);worker.start()
    try:yield
    finally:stop.set();worker.join(timeout=5)


def validate_prepared_inputs(manifest):
    from weather_online_render import RENDERER_VERSION
    import weather_online_render
    manifest=Path(manifest)
    summary=json.loads((manifest.parent/'preparation_summary.json').read_text(encoding='utf-8'))
    if (summary.get('status')!='completed' or summary.get('manifest_sha256')!=file_sha256(manifest)
            or summary.get('renderer_version')!=RENDERER_VERSION
            or summary.get('renderer_sha256')!=file_sha256(weather_online_render.__file__)):
        raise ValueError('Prepared validation is incomplete or differs from the frozen renderer/manifest')
    return summary


class OnlineValidation:
    def __init__(self,data,manifest,device):self.data,self.manifest,self.device=str(data),Path(manifest),device;self.loader=None

    def evaluate(self,model):
        import gc
        from weather_validation_groups import ConditionWeatherValidator
        settings=dict(data=self.data,device=str(self.device.index or 0) if self.device.type=='cuda' else 'cpu',
            imgsz=640,batch=4,workers=0,half=False,rect=False,split='val',conf=.001,max_det=300,
            plots=False,save_json=False,save_txt=False,verbose=False,cache=False,multi_scale=False,
            **{key:0. for key in ('hsv_h','hsv_s','hsv_v','mosaic','mixup','copy_paste','degrees',
                                 'translate','scale','shear','perspective','fliplr','flipud')})
        probe=validator=None
        with preserve_training_state(model):
            try:
                probe=deepcopy(model).float().eval()
                if self.loader is not None and hasattr(self.loader,'reset'):self.loader.reset()
                validator=ConditionWeatherValidator(dataloader=self.loader,manifest=self.manifest,
                    args=settings,save_dir=self.manifest.parent/'diagnostic_validation')
                metrics=validator(model=probe)
                self.loader=validator.dataloader
                groups=deepcopy(validator.condition_metrics)
                if validator.seen!=4000 or any(groups[name]['images']!=1000 for name in ('clear','fog','rain','lowlight')):
                    raise ValueError('Validation must contain the frozen 4000 views, 1000 per condition')
                if groups['degraded']['images']!=3000:raise ValueError('Pooled-weather count differs')
                metrics={key:float(value) for key,value in metrics.items()}
                if not all(math.isfinite(value) for value in metrics.values()):raise ValueError('Nonfinite validation metrics')
                return dict(metrics=metrics,groups=groups,images=4000)
            finally:
                del validator,probe;gc.collect()
                if torch.cuda.is_initialized():torch.cuda.empty_cache()


def make_parser():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','manifest','train-list','output'):parser.add_argument('--'+key,type=Path)
    parser.add_argument('--weights',type=Path,default=Path(r'D:\Users\86186\ResearchData\SVRDD-local-runs\svrdd-r18-baseline-officialsplit-local-amp-b8-p20-s0\weights\best.pt'))
    parser.add_argument('--batch',type=int,default=8);parser.add_argument('--updates',type=int,default=6000)
    parser.add_argument('--eval-updates',type=int,nargs='+',default=[750,1500,2250,3000,4500,6000])
    parser.add_argument('--lr',type=float,default=1e-5);parser.add_argument('--lrf',type=float,default=.1)
    parser.add_argument('--seed',type=int,default=0);parser.add_argument('--device',default='0')
    parser.add_argument('--schedule-seed',type=int,default=20261126)
    parser.add_argument('--resume',type=Path);parser.add_argument('--stop-at',type=int)
    parser.add_argument('--smoke-updates',type=int,default=0)
    parser.add_argument('--protocol-file',type=Path)
    parser.add_argument('--execution-profile',choices=('engineering_v1','baseline_fixed_v1'),default='engineering_v1')
    parser.add_argument('--clear-reference',type=Path)
    parser.add_argument('--launch-config',type=Path)
    return parser


def _protocol_from_args(args):
    from weather_online_render import RENDERER_VERSION
    if any(getattr(args,key) is None for key in ('data','manifest','train_list','output')):
        raise ValueError('Fresh runs require --data --manifest --train-list --output')
    if not 64<args.updates<=6000 or args.batch<1 or 6000%args.batch:
        raise ValueError('Bounded run requires 64<updates<=6000 and batch dividing 6000')
    if not 0<args.lr<1 or not 0<args.lrf<=1:raise ValueError('Invalid learning rates')
    if args.device!='cpu' and not args.device.isdecimal():raise ValueError('One local device only')
    if args.smoke_updates and not 2<=args.smoke_updates<=64:raise ValueError('Mechanism smoke must have 2..64 updates')
    evaluations=sorted(set(args.eval_updates))
    if any(step<1 or step>args.updates for step in evaluations) or args.updates not in evaluations:
        raise ValueError('Evaluation points must fit the unchanged LR horizon and include its end')
    if not args.smoke_updates and not {3000,4500,6000}.issubset(evaluations):
        raise ValueError('Main evaluation schedule must include every predeclared quality gate: 3000/4500/6000')
    fixed=args.execution_profile=='baseline_fixed_v1'
    if fixed:
        if (args.updates!=6000 or evaluations!=[750,1500,2250,3000,4500,6000] or args.batch!=8
                or args.lr!=1e-5 or args.lrf!=.1 or args.schedule_seed!=20261126 or args.smoke_updates):
            raise ValueError('baseline_fixed_v1 requires the unchanged qualified 6000-update batch8 recipe and evaluation schedule')
        if args.clear_reference is None:raise ValueError('baseline_fixed_v1 requires --clear-reference')
    elif args.clear_reference is not None:raise ValueError('--clear-reference is only used by baseline_fixed_v1')
    return dict(version=1,mode='mechanism_smoke' if args.smoke_updates else 'online_weather_main',
        execution_profile=args.execution_profile,clear_reference=str(args.clear_reference.resolve()) if args.clear_reference else None,
        launch_config=str(args.launch_config.resolve()) if args.launch_config else None,
        **{key:str(getattr(args,key).resolve()) for key in ('data','manifest','train_list','output','weights')},
        renderer_version=RENDERER_VERSION,batch=args.batch,updates=args.updates,eval_updates=evaluations,
        lr=args.lr,lrf=args.lrf,seed=args.seed,schedule_seed=args.schedule_seed,device=args.device,warmup_updates=64,amp=True,initial_amp_scale=64.,
        weight_decay=1e-4,gradient_clip=.1,clear_delta=.005,min_weather_gain=.005,max_weather_drawdown=.005,
        gate_updates=[] if fixed else sorted(set([3000,4500,args.updates])),attempt_cap=6600,max_batch_attempts=8,max_skips=600,
        max_wall_seconds=10800 if fixed else 7200,
        smoke_updates=args.smoke_updates,protocol_file=str(args.protocol_file.resolve()) if args.protocol_file else None,
        render_resolution='original source geometry before one native square resize to640',test_used=False)


def _freeze_inputs(protocol):
    import yaml
    root=Path(__file__).resolve().parent
    paths=[Path(protocol[key]) for key in ('data','manifest','train_list','weights')]
    if protocol.get('clear_reference'):paths.append(Path(protocol['clear_reference']))
    if protocol.get('launch_config'):paths.append(Path(protocol['launch_config']))
    if protocol.get('execution_profile')=='baseline_fixed_v1':
        paths.extend(root/name for name in ('baseline_launch.py','baseline_readiness.py','train.py','Start-Baseline.ps1'))
        reference=protocol.get('common_ref') or load_clear_reference(protocol)
        paths.append(Path(reference['source_run_state']))
    data_path=Path(protocol['data']).resolve()
    data=yaml.safe_load(data_path.read_text(encoding='utf-8'))
    base=Path(data.get('path',data_path.parent))
    if not base.is_absolute():base=data_path.parent/base
    data_lists={}
    for key in ('train','val'):
        value=data.get(key)
        if not isinstance(value,str) or Path(value).suffix.lower()!='.txt':
            raise ValueError('Online development requires a fixed '+key+' text list')
        path=Path(value)
        data_lists[key]=(path if path.is_absolute() else base/path).resolve()
    if data_lists['train']!=Path(protocol['train_list']).resolve():
        raise ValueError('data.yaml train list differs from the actual --train-list')
    paths.append(data_lists['val'])
    paths.append(Path(protocol['manifest']).parent/'preparation_summary.json')
    if protocol['protocol_file']:paths.append(Path(protocol['protocol_file']))
    paths.extend((root/'ultralytics').rglob('*.py'))
    paths.extend(root/name for name in ('weather_hfc_training.py','weather_validation_groups.py',
        'weather_online_training.py','weather_online_render.py','scripts/run_weather_online_local.py',
        'ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml','ultralytics/cfg/default.yaml'))
    rows=[json.loads(line) for line in Path(protocol['manifest']).read_text(encoding='utf-8').splitlines() if line.strip()]
    for row in rows:
        if row['split'] not in ('train','valid'):raise ValueError('Online development manifest cannot include test')
        for key,hash_key in [('output_image','output_sha256'),('output_label','label_sha256')]:
            path=Path(row[key]);path=path if path.is_absolute() else Path(protocol['manifest']).parent/path
            if hash_key in row and file_sha256(path)!=row[hash_key]:raise ValueError('Source/output bytes differ: '+str(path))
            paths.append(path)
    return {str(path.resolve()):file_sha256(path) for path in dict.fromkeys(paths)}


def _verify_frozen(frozen):
    for filename,expected in frozen.items():
        if not Path(filename).is_file() or file_sha256(filename)!=expected:raise ValueError('Frozen input/code changed: '+filename)


def load_clear_reference(protocol):
    """Bind a prior measured B0 reference to this exact development evaluation."""
    import yaml
    path=Path(protocol['clear_reference']).resolve()
    value=json.loads(path.read_text(encoding='utf-8'))
    data_path=Path(protocol['data']).resolve()
    data=yaml.safe_load(data_path.read_text(encoding='utf-8'))
    base=Path(data.get('path',data_path.parent))
    if not base.is_absolute():base=data_path.parent/base
    val=Path(data['val']);val=val if val.is_absolute() else base/val
    expected=dict(version=1,source_weights_sha256=file_sha256(protocol['weights']),
        renderer_version=protocol['renderer_version'],manifest_sha256=file_sha256(protocol['manifest']),
        val_list_sha256=file_sha256(val))
    if any(value.get(key)!=wanted for key,wanted in expected.items()):
        raise ValueError('Shared clear reference identity differs from B0/renderer/manifest/validation list')
    reference=value.get('reference',{})
    try:
        if reference['images']!=4000 or reference['groups']['clear']['images']!=1000 or reference['groups']['degraded']['images']!=3000:
            raise ValueError('Shared clear reference must use the exact valid4000 group sizes')
        WeatherSelection.scores(reference)
        if not reference['metrics'] or not all(math.isfinite(float(item)) for item in reference['metrics'].values()):
            raise ValueError('Shared reference metrics must be finite')
        source_hash=value['source_run_state_sha256']
        if not isinstance(source_hash,str) or len(source_hash)!=64 or any(c not in '0123456789abcdef' for c in source_hash):
            raise ValueError('Shared reference requires a source run-state SHA256')
        source_path=Path(value['source_run_state'])
        if not source_path.is_absolute() or file_sha256(source_path)!=source_hash:
            raise ValueError('Shared clear reference source run-state path/SHA differs')
        state=json.loads(source_path.read_text(encoding='utf-8'))
        first=state.get('history',[{}])[0]
        if first.get('step')!=0 or any(first.get(key)!=reference.get(key) for key in ('metrics','groups','images')):
            raise ValueError('Shared clear reference differs from measured source U0')
    except (KeyError,TypeError) as exc:raise ValueError('Invalid measured shared clear reference schema') from exc
    return dict(path=str(path),sha256=file_sha256(path),**value)


def _validate_resume_status(saved):
    protocol=saved['protocol']
    fixed=protocol.get('execution_profile','engineering_v1')=='baseline_fixed_v1'
    allowed={'running','paused_stop_at','paused_user_interrupt'} if fixed else {'paused_stop_at'}
    if saved.get('status') not in allowed or protocol['mode']!='online_weather_main':
        raise ValueError('Cannot resume completed, failed, smoke, unsafe or hard-budget states')
    if fixed:
        if (protocol['updates']!=6000 or protocol['gate_updates'] or protocol['batch']!=8
                or protocol['eval_updates']!=[750,1500,2250,3000,4500,6000]
                or protocol['max_wall_seconds']!=10800):raise ValueError('Cannot resume a changed fixed baseline budget/profile')
        counts=RunCounters();counts.load_state_dict(saved['counters'])
        stream=EpochBatchStream(6000,8,protocol['seed']);stream.load_state_dict(saved['stream'])
        if (counts.successes!=stream.epoch*750+stream.batch_position or saved['ema_updates']!=counts.successes
                or counts.successes>6000):raise ValueError('Cannot resume an incoherent or over-budget update cursor')
        if saved['status']=='running' and (not saved['history'] or saved['history'][-1]['step']!=counts.successes
                or counts.successes not in [0,*protocol['eval_updates']]):
            raise ValueError('Running resume requires a complete saved evaluation boundary')
        for name in ('model','ema'):
            model=saved[name]
            if model.nc!=7 or model.yaml.get('weather_hfc')!=dict(haar=False,freq=False,consistency=False):
                raise ValueError('Fixed baseline resume cannot change model factors or classes')


def run_online(args):
    """Root invokes this only after CPU, data/ROI and GPU-smoke approval."""
    import gc,shutil,time
    import yaml
    from ultralytics.cfg import get_cfg
    from ultralytics.engine.trainer import BaseTrainer
    from ultralytics.utils.torch_utils import ModelEMA
    from weather_hfc_training import WeatherHFCModel,WeatherHFCTrainer
    root=Path(__file__).resolve().parent
    saved=None
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu',weights_only=False)
        _validate_resume_status(saved)
        protocol=saved['protocol'];output=Path(protocol['output'])
        if not args.resume.resolve().is_relative_to(output.resolve()):raise ValueError('Checkpoint is outside its output directory')
        _verify_frozen(saved['frozen'])
        for filename in (root/'weather_online_training.py',root/'scripts/run_weather_online_local.py',root/'weather_online_render.py'):
            if saved['frozen'].get(str(filename.resolve()))!=file_sha256(filename):raise ValueError('Resume entrypoint moved or changed')
    else:
        protocol=_protocol_from_args(args);output=Path(protocol['output'])
        if output.exists():raise FileExistsError('Output already exists; choose a fresh path or explicit --resume')
    stop_at=args.stop_at or protocol['updates']
    previous=saved['counters']['successes'] if saved else 0
    finalizing=(saved is not None and protocol.get('execution_profile')=='baseline_fixed_v1'
                and previous==stop_at==protocol['updates'])
    if not (previous<stop_at<=protocol['updates'] or finalizing):
        raise ValueError('stop-at must advance within the fixed LR horizon')
    if protocol['mode']=='online_weather_main' and stop_at not in protocol['eval_updates']:
        raise ValueError('Main stop-at must be a frozen evaluation boundary')
    validate_prepared_inputs(protocol['manifest'])
    if file_sha256(protocol['weights'])!=APPROVED_B0_SHA256:raise ValueError('Initialization must be the approved original B0, never weather-best')
    fixed=protocol.get('execution_profile','engineering_v1')=='baseline_fixed_v1'
    common_ref=load_clear_reference(protocol) if fixed else None
    if saved and fixed and protocol.get('common_ref')!=common_ref:
        raise ValueError('Cannot resume with a changed shared clear reference identity')
    if fixed:protocol['common_ref']=common_ref
    frozen=saved['frozen'] if saved else _freeze_inputs(protocol)
    config=yaml.safe_load(Path(protocol['data']).read_text(encoding='utf-8'))
    if 'test' in config:raise ValueError('This development data YAML must have no test entry')
    hyp=get_cfg(overrides=dict(imgsz=640,batch=protocol['batch'],workers=0,rect=False,cache=False,multi_scale=False,
        **{key:0. for key in ('hsv_h','hsv_s','hsv_v','mosaic','mixup','copy_paste','degrees','translate',
                             'scale','shear','perspective','fliplr','flipud')}))
    dataset=OnlineWeatherDataset(manifest=protocol['manifest'],split='train',load_reference=False,
        schedule_seed=protocol['schedule_seed'],img_path=protocol['train_list'],imgsz=640,batch_size=protocol['batch'],
        augment=True,hyp=hyp,rect=False,cache=None,data=config)
    if len(dataset)!=6000:raise ValueError('Expected exactly 6000 distinct training sources')
    random.seed(protocol['seed']);np.random.seed(protocol['seed']);torch.manual_seed(protocol['seed'])
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False
    device=torch.device('cpu' if protocol['device']=='cpu' else 'cuda:'+protocol['device'])
    if device.type=='cuda':torch.cuda.manual_seed_all(protocol['seed'])
    source=WeatherHFCTrainer._load_local_model(protocol['weights'])
    model=WeatherHFCModel(str(root/'ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml'),nc=7,verbose=False)
    model.load(source,verbose=False);model.names=source.names;model.nc=7;model.args=hyp
    if set(source.state_dict())!=set(model.state_dict()) or any(not torch.equal(value,model.state_dict()[key]) for key,value in source.state_dict().items()):
        raise ValueError('B0 baseline load invariance failed')
    del source;gc.collect()
    model.requires_grad_(True).to(device).train();ema=ModelEMA(model)
    optimizer=BaseTrainer.build_optimizer(BaseTrainer.__new__(BaseTrainer),model,name='AdamW',
        lr=protocol['lr'],momentum=.9,decay=protocol['weight_decay'],iterations=protocol['updates'])
    scaler=torch.cuda.amp.GradScaler(init_scale=64.,enabled=device.type=='cuda')
    stream=EpochBatchStream(len(dataset),protocol['batch'],protocol['seed']);counters=RunCounters()
    validation=OnlineValidation(protocol['data'],protocol['manifest'],device)
    history=[];progress=[];selection=None;elapsed_before=0.
    if saved:
        selection=restore_checkpoint(saved,model,ema,optimizer,scaler,stream,counters)
        if fixed and counters.successes==0 and not saved['history']:selection=None
        if fixed and ((selection is None and (counters.successes or saved['history']))
                or (selection is not None and selection.clear_reference!=WeatherSelection.scores(common_ref['reference'])[0])):
            raise ValueError('Cannot resume with a changed selector clear reference')
        history=saved['history'];elapsed_before=saved['elapsed_wall_seconds'];del saved;gc.collect()
    else:output.mkdir(parents=True)
    started=time.monotonic()
    def elapsed():return elapsed_before+time.monotonic()-started
    report=dict(status='running',protocol=protocol,history=history,progress=progress,
                model_load_invariant=True,source_sha256=APPROVED_B0_SHA256)
    def record_status(status):
        report.update(status=status,counters=counters.state_dict(),stream=stream.state_dict(),
                      elapsed_wall_seconds=elapsed(),selection=selection.state_dict() if selection else None)
        atomic_json(output/'run_state.json',report)
    def checkpoint(status,path=None):
        value=make_checkpoint(model,ema,optimizer,scaler,stream,counters,selection,history,protocol,frozen,elapsed(),status)
        target=path or output/'last.pt';atomic_checkpoint(target,value)
        if target!=output/'last.pt':atomic_checkpoint(output/'last.pt',value)
        return target
    def publish_best(path):
        temporary=output/'best.pt.tmp';shutil.copyfile(path,temporary);temporary.replace(output/'best.pt')
    def recover_selected_best():
        # A pause can commit selection/history before the selected file is copied.
        # Replay publication from a full matching validation checkpoint on resume.
        if selection is None:return
        step=selection.best['step'];path=output/'checkpoints'/f'step_{step:06}.pt'
        if not path.is_file():
            if step!=counters.successes or not history or history[-1]['step']!=step:
                raise ValueError('Selected best validation checkpoint is missing')
            checkpoint('running',path)
        candidate=torch.load(path,map_location='cpu',weights_only=False)
        entry=candidate.get('history',[])[-1] if candidate.get('history') else {}
        measured=selection.best['result']
        valid=(candidate.get('protocol')==protocol and candidate.get('frozen')==frozen
            and candidate.get('counters',{}).get('successes')==step
            and entry.get('step')==step and candidate.get('selection',{}).get('best',{}).get('step')==step
            and all(entry.get(key)==measured.get(key) for key in ('metrics','groups','images')))
        del candidate;gc.collect()
        if not valid:raise ValueError('Selected best checkpoint identity/history differs')
        publish_best(path)
    def evaluate():
        nonlocal selection
        measured=validation.evaluate(ema.ema)
        entry=dict(step=counters.successes,epoch=stream.epoch,batch_position=stream.batch_position,**measured)
        if selection is None:
            clear_anchor=WeatherSelection.scores(common_ref['reference'])[0] if fixed else None
            if fixed and abs(WeatherSelection.scores(measured)[0]-clear_anchor)>.0005+1e-12:
                raise ValueError('Actual B0 initial clear drift exceeds the shared reference tolerance')
            selection=WeatherSelection(measured,protocol['clear_delta'],protocol['min_weather_gain'],protocol['max_weather_drawdown'],clear_anchor)
            decision=dict(eligible=True,selected=True,reference_only=True)
        else:decision=selection.observe(counters.successes,measured)
        entry['selection']=decision;history.append(entry)
        path=checkpoint('running',output/'checkpoints'/f'step_{counters.successes:06}.pt')
        if decision['selected']:
            publish_best(path)
        record_status('running')
        print('ONLINE_VALIDATION '+json.dumps(entry,ensure_ascii=False,allow_nan=False),flush=True)
        return measured
    smoke=protocol['mode']=='mechanism_smoke'
    limit=protocol['smoke_updates'] if smoke else min(stop_at,protocol['updates'])
    status='running'
    with prevent_sleep():
        try:
            if args.resume and fixed:recover_selected_best()
            if not history and not smoke:evaluate()
            elif (fixed and counters.successes in protocol['eval_updates']
                    and history[-1]['step']!=counters.successes):evaluate()
            if smoke and not history:checkpoint('smoke_running')
            while counters.successes<limit:
                if elapsed()>=protocol['max_wall_seconds']:
                    status='wall_budget_stop';break
                dataset.set_epoch(stream.epoch)
                indices=stream.indices()
                samples=[dataset[index] for index in indices]
                batch=dataset.collate_fn(samples)
                batch['img']=batch['img'].to(device,non_blocking=True).float()/255
                rate=learning_rate(counters.successes+1,protocol['updates'],protocol['lr'],protocol['lrf'],protocol['warmup_updates'])
                for group in optimizer.param_groups:group['lr']=rate
                actual=perform_update(model,batch,optimizer,scaler,ema,counters,amp=device.type=='cuda',
                    max_attempts=protocol['max_batch_attempts'],attempt_cap=protocol['attempt_cap'],max_skips=protocol['max_skips'])
                stream.advance();del batch,samples
                if counters.successes%64==0 or counters.successes==1:
                    progress.append(dict(step=counters.successes,attempts=counters.attempts,skips=counters.skips,
                        lr=rate,epoch=stream.epoch,batch_position=stream.batch_position,**actual))
                    print('ONLINE_PROGRESS '+json.dumps(progress[-1],allow_nan=False),flush=True);record_status('running')
                if smoke and counters.successes==max(1,limit//2):
                    path=checkpoint('smoke_running')
                    before=stream.state_dict()
                    loaded=torch.load(path,map_location='cpu',weights_only=False)
                    restore_checkpoint(loaded,model,ema,optimizer,scaler,stream,counters)
                    if stream.state_dict()!=before:raise ValueError('Smoke checkpoint stream continuation differs')
                    report['smoke_checkpoint_reloaded_at']=counters.successes
                    del loaded
                if not smoke and counters.successes in protocol['eval_updates']:
                    latest=evaluate();assessment=selection.assess(latest);report['assessment']=assessment
                    if counters.successes in protocol['gate_updates'] and not assessment['passed']:
                        status='acceptance_failed';break
            if status=='running':
                status='smoke_completed' if smoke else ('paused_stop_at' if counters.successes<protocol['updates'] else 'completed')
            checkpoint(status);record_status(status)
        except BaseException as exc:
            report['error']=dict(type=type(exc).__name__,message=str(exc))
            status='paused_user_interrupt' if fixed and isinstance(exc,KeyboardInterrupt) else 'failed'
            try:
                if isinstance(exc,UnsafeUpdateError):raise exc
                checkpoint(status)
            except UnsafeUpdateError:
                status='failed'
                report['previous_safe_checkpoint_preserved']=True
            record_status(status);raise
        finally:
            import sys
            pending_exception=sys.exc_info()[0] is not None
            try:
                _verify_frozen(frozen)
            except Exception as exc:
                report['integrity']=dict(passed=False,files=len(frozen),error_type=type(exc).__name__,message=str(exc))
                status='integrity_failed';record_status(status)
                if not pending_exception:raise
            else:
                report['integrity']=dict(passed=True,files=len(frozen))
                record_status(status)
    if not smoke and history:
        report['assessment']=selection.assess(history[-1]);record_status(status)
    print('ONLINE_RUN_FINISHED '+json.dumps(dict(status=status,counters=counters.state_dict(),
        assessment=report.get('assessment'),output=str(output)),ensure_ascii=False,allow_nan=False),flush=True)
    return report


def main(argv=None):
    import sys
    parser=make_parser();arguments=sys.argv[1:] if argv is None else argv
    args=parser.parse_args(arguments)
    if args.resume:
        allowed={'--resume','--stop-at'}
        if any(token.startswith('--') and token.split('=')[0] not in allowed for token in arguments):
            parser.error('Resume restores the frozen protocol; only --resume and operational --stop-at are allowed')
    return run_online(args)
