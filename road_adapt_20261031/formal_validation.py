"""Single-pass FP32 validation with genuine losses and unchanged native AP.

The validator uses only the valid manifest split. It evaluates a fused copy of
the supplied EMA/model, never the live training object. Validation total loss
has eval-mode semantics (no denoising; selected decoder), so it is recorded
separately from the training total with auxiliary/denoising terms.
"""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from weather_online_training import preserve_training_state
from weather_validation_groups import ConditionWeatherValidator

EXPECTED_CONDITION_IMAGES={'clear':1000,'fog':1000,'rain':1000,'lowlight':1000}
LOSS_NAMES=('total','giou','cls','l1','region')
LOSS_SCOPE=('FP32 eval predictions: encoder and selected decoder; denoising off. '
            'Training total includes auxiliary/denoising terms and is not directly comparable.')


def _require(condition,message):
    if not condition:raise ValueError(message)


class _LossAccumulator:
    def __init__(self):
        self.images=0;self.batches=0;self.sums={name:0. for name in LOSS_NAMES}

    def add(self,total,items,images):
        _require(type(images) is int and images>0,'Validation loss requires positive image count')
        _require(torch.is_tensor(total) and total.numel()==1,'Validation loss total must be a scalar tensor')
        _require(torch.is_tensor(items) and items.ndim==1 and items.numel()==4,
                 'Validation loss must contain four main loss items')
        values=[float(total.detach().cpu()),*map(float,items.detach().cpu().tolist())]
        _require(all(math.isfinite(value) for value in values),'Validation loss contains nonfinite values')
        for name,value in zip(LOSS_NAMES,values):self.sums[name]+=value*images
        self.images+=images;self.batches+=1

    def means(self):
        _require(self.images>0 and self.batches>0,'Validation loss coverage is empty')
        return {name:value/self.images for name,value in self.sums.items()}


class _FormalConditionValidator(ConditionWeatherValidator):
    """Capture full precision before the native trainer return rounds to 5 d.p."""
    def get_stats(self):
        values=super().get_stats()
        self.unrounded_metrics={name:float(value) for name,value in values.items()}
        return values


class FormalOnlineValidation:
    def __init__(self,data,manifest,device,batch=4,save_dir=None):
        _require(type(batch) is int and batch>0,'Validation batch must be a positive integer')
        self.data=Path(data).resolve();self.manifest=Path(manifest).resolve()
        self.device=torch.device(device);self.batch=batch;self.loader=None
        self.save_dir=(Path(save_dir) if save_dir is not None else
                       Path(__file__).resolve().parent/'runs/weather_formal/validation').resolve()
        _require(not any(self.save_dir.is_relative_to(root) for root in (self.data.parent,self.manifest.parent)),
                 'Validation output must stay outside data/manifest directories')

    def _data_config(self):
        try:value=yaml.safe_load(self.data.read_text(encoding='utf-8-sig'))
        except yaml.YAMLError as error:raise ValueError('Invalid validation YAML') from error
        _require(isinstance(value,dict) and isinstance(value.get('val'),str),'Validation YAML requires a val list')
        _require('test' not in value,'Formal validation data must not expose a test entry')
        return value

    @staticmethod
    def _loss_labels(items,prefix='val'):
        return {f'{prefix}/{name}_loss':float(value) for name,value in
                zip(('giou','cls','l1','region'),items)}

    def evaluate(self,model):
        data=self._data_config()
        expected=dict(EXPECTED_CONDITION_IMAGES)
        expected_images=sum(expected.values())
        _require(set(expected)=={'clear','fog','rain','lowlight'}
                 and all(type(value) is int and value>=0 for value in expected.values())
                 and expected_images>0,'Invalid validation coverage contract')
        settings=dict(data=str(self.data),device='cpu' if self.device.type=='cpu' else str(self.device.index or 0),
            imgsz=640,batch=self.batch,workers=0,half=False,rect=False,split='val',conf=.001,max_det=300,
            plots=False,save_json=False,save_txt=False,save_hybrid=False,verbose=False,
            cache=False,multi_scale=False,augment=False,
            **{name:0. for name in ('hsv_h','hsv_s','hsv_v','mosaic','mixup','copy_paste','degrees',
                                   'translate','scale','shear','perspective','fliplr','flipud')})
        probe=validator=None
        with preserve_training_state(model):
            try:
                # Match the old standalone AutoBackend FP32 fused inference path.
                # All casts/fusion/mode changes belong to this detached copy.
                probe=deepcopy(model).to(self.device).float().eval()
                _require(callable(getattr(probe,'fuse',None)),'Validation model must provide the native fuse interface')
                probe=probe.fuse(verbose=False).eval()
                meter=_LossAccumulator();native_loss=probe.loss
                def captured_loss(batch,preds=None):
                    _require(preds is not None,'Validation loss must reuse the existing forward predictions')
                    total,items=native_loss(batch,preds)
                    meter.add(total,items,len(batch['img']))
                    return total,items
                probe.loss=captured_loss
                if self.loader is not None and hasattr(self.loader,'reset'):self.loader.reset()
                validator=_FormalConditionValidator(dataloader=self.loader,manifest=self.manifest,
                    args=settings,save_dir=self.save_dir)
                # Native trainer validation does not build a loader. Construct it
                # once with the same valid-only paired loader, then reuse/reset it.
                validator.device=self.device;validator.data=data;validator.training=True
                if validator.dataloader is None:
                    validator.dataloader=validator.get_dataloader(data['val'],self.batch)
                    self.loader=validator.dataloader
                _require(len(validator.dataloader)>0,'Validation loader is empty')
                facade=SimpleNamespace(device=self.device,data=data,model=probe,ema=SimpleNamespace(ema=probe),
                    args=SimpleNamespace(amp=False),loss_items=torch.zeros(4,device=self.device),
                    stopper=SimpleNamespace(possible_stop=False),epoch=0,epochs=1,label_loss_items=self._loss_labels)
                # Disable any outer training AMP scope as well as native half.
                with torch.cuda.amp.autocast(enabled=False):validator(trainer=facade)
                self.loader=validator.dataloader
                groups=deepcopy(validator.condition_metrics)
                _require(validator.seen==expected_images
                    and all(groups.get(name,{}).get('images')==count for name,count in expected.items())
                    and groups.get('degraded',{}).get('images')==expected_images-expected['clear'],
                    'Validation condition/image coverage differs from the fixed valid split')
                _require(meter.images==expected_images and meter.batches==len(validator.dataloader),
                         'Validation loss coverage differs from AP coverage')
                metrics=deepcopy(validator.unrounded_metrics)
                _require(metrics and all(math.isfinite(float(value)) for value in metrics.values()),
                         'Validation metrics contain nonfinite values')
                _require(all(math.isfinite(float(value)) for group in groups.values()
                    for value in group['metrics'].values()),'Validation group metrics contain nonfinite values')
                return dict(metrics=metrics,groups=groups,images=expected_images,
                    validation_losses=meter.means(),validation_batches=meter.batches,
                    validation_loss_images=meter.images,validation_loss_scope=LOSS_SCOPE,
                    validation_precision='fp32',validation_fused=True)
            finally:
                # captured_loss closes over the bound native_loss method. Break
                # that cycle promptly so a validation copy does not retain GPU
                # memory until an unrelated cyclic-GC run.
                if probe is not None and 'loss' in probe.__dict__:
                    del probe.loss
                del validator,probe
