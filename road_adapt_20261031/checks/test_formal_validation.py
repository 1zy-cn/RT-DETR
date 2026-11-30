"""Native validator control flow on private fake tensors; no real model/data/GPU."""
from copy import deepcopy
import importlib
from pathlib import Path
import random
import sys
import weakref

import numpy as np
import pytest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
NAMES={index:f'class{index}' for index in range(7)}


class FakeRTDETR(torch.nn.Module):
    calls=[]
    def __init__(self):
        super().__init__();self.bn=torch.nn.BatchNorm2d(3);self.dropout=torch.nn.Dropout(.5)
        self.weight=torch.nn.Parameter(torch.ones(()));self.names=NAMES;self.nc=7
        self.yaml={'weather_hfc':dict(haar=False,freq=False,consistency=False)}
        self.stride=torch.tensor([32.]);self.fused=False
    def fuse(self,verbose=False):
        type(self).calls.append(('fuse',id(self),self.training));self.fused=True
        return self
    def forward(self,images,augment=False):
        type(self).calls.append(('forward',id(self),self.training,images.dtype,torch.is_grad_enabled(),len(images)))
        assert self.fused and not self.training
        feature=self.dropout(self.bn(images))
        boxes=images.new_tensor([.5,.5,.2,.2]).reshape(1,1,4).expand(len(images),1,4)
        scores=images.new_zeros((len(images),1,7));scores[:,:,0]=.95+feature.mean()*0
        return torch.cat((boxes,scores),-1),('private eval predictions',)
    def loss(self,batch,preds=None):
        type(self).calls.append(('loss',id(self),preds is not None,len(batch['img'])))
        assert preds is not None and preds[1]==('private eval predictions',)
        value=batch['img'].mean()+1
        items=torch.stack((value,value*2,value*3,value*0))
        return value*11,items


class PrivateLoader:
    def __init__(self,conditions=None):
        conditions=conditions or ['clear','clear','fog','fog','rain','rain','lowlight','lowlight']
        self.conditions=conditions;self.dataset=range(len(conditions));self.resets=0
    def __len__(self):return (len(self.conditions)+2)//3
    def reset(self):self.resets+=1
    def __iter__(self):
        for number,start in enumerate(range(0,len(self.conditions),3)):
            conditions=self.conditions[start:start+3];size=len(conditions)
            yield dict(img=torch.full((size,3,32,32),32*(number+1),dtype=torch.uint8),
                condition=tuple(conditions),cls=torch.zeros(size,1),
                bboxes=torch.tensor([[.5,.5,.2,.2]]*size),batch_idx=torch.arange(size),
                ori_shape=[(32,32)]*size,ratio_pad=[((1.,1.),(0.,0.))]*size,
                im_file=[f'private_{start+i}.png' for i in range(size)])


@pytest.fixture
def fixture(tmp_path,monkeypatch):
    module=importlib.import_module('formal_validation')
    monkeypatch.setattr(module,'EXPECTED_CONDITION_IMAGES',dict(clear=2,fog=2,rain=2,lowlight=2))
    data_dir=tmp_path/'data';data_dir.mkdir()
    data=data_dir/'dataset.yaml';data.write_text(yaml.safe_dump(dict(nc=7,names=NAMES,
        train='unused-train.txt',val='unused-valid.txt')),encoding='utf8')
    manifest=data_dir/'manifest.jsonl';manifest.write_text('private manifest is not read by the supplied loader\n')
    validation=module.FormalOnlineValidation(data,manifest,'cpu',batch=4,save_dir=tmp_path/'validation')
    validation.loader=PrivateLoader()
    model=FakeRTDETR().train();model.bn.bias.requires_grad_(False)
    FakeRTDETR.calls=[]
    return module,validation,model,data,manifest


def test_native_single_pass_has_genuine_image_weighted_losses_and_exact_metrics(fixture):
    module,val,model,_,_=fixture
    measured=val.evaluate(model)
    # Three unequal batches establish image weighting rather than unweighted means.
    base=(3*(1+32/255)+3*(1+64/255)+2*(1+96/255))/8
    assert measured['validation_losses']==pytest.approx(dict(total=base*11,giou=base,cls=base*2,l1=base*3,region=0),abs=2e-6)
    assert measured['validation_batches']==3 and measured['validation_loss_images']==measured['images']==8
    assert all(measured['groups'][name]['images']==2 for name in ('clear','fog','rain','lowlight'))
    assert measured['groups']['degraded']['images']==6
    forwards=[row for row in FakeRTDETR.calls if row[0]=='forward']
    losses=[row for row in FakeRTDETR.calls if row[0]=='loss']
    assert len(forwards)==len(losses)==3
    assert all(row[1]!=id(model) and not row[2] and row[3]==torch.float32 and row[4] is False for row in forwards)
    assert val.loader.resets==1
    assert measured['metrics']['metrics/mAP50-95(B)']>0
    assert measured['validation_fused'] is True and measured['validation_precision']=='fp32'
    assert 'denoising' in measured['validation_loss_scope']
    assert not torch.cuda.is_initialized()


def test_model_bn_modes_grad_flags_and_python_numpy_torch_rng_are_unchanged(fixture):
    _,val,model,_,_=fixture
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    before=(random.getstate(),deepcopy(np.random.get_state()),torch.get_rng_state().clone())
    tensors={key:value.clone() for key,value in model.state_dict().items()}
    flags=[(part.training) for part in model.modules()]
    grads=[parameter.requires_grad for parameter in model.parameters()]
    val.evaluate(model)
    assert random.getstate()==before[0]
    after=np.random.get_state();assert after[0]==before[1][0] and np.array_equal(after[1],before[1][1]) and after[2:]==before[1][2:]
    assert torch.equal(torch.get_rng_state(),before[2])
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in tensors.items())
    assert [part.training for part in model.modules()]==flags
    assert [parameter.requires_grad for parameter in model.parameters()]==grads
    assert not model.fused and 'loss' not in model.__dict__


def test_repeated_evaluation_reuses_and_resets_loader_without_stale_metrics(fixture):
    _,val,model,_,_=fixture
    first=val.evaluate(model);second=val.evaluate(model)
    assert first==second and val.loader.resets==2


def test_incomplete_condition_coverage_is_rejected(fixture):
    _,val,model,_,_=fixture
    val.loader=PrivateLoader(['clear','clear','fog','fog','rain','rain','lowlight'])
    with pytest.raises(ValueError,match='coverage'):val.evaluate(model)


@pytest.mark.parametrize('bad',('total','items','length'))
def test_nonfinite_or_wrong_loss_is_rejected_and_original_state_preserved(fixture,monkeypatch,bad):
    _,val,model,_,_=fixture
    old=FakeRTDETR.loss
    def corrupt(self,batch,preds=None):
        total,items=old(self,batch,preds)
        if bad=='total':total=total*float('nan')
        elif bad=='items':items[0]=float('inf')
        else:items=items[:3]
        return total,items
    monkeypatch.setattr(FakeRTDETR,'loss',corrupt)
    before={key:value.clone() for key,value in model.state_dict().items()}
    with pytest.raises(ValueError,match='loss'):val.evaluate(model)
    assert model.training and not model.fused
    assert all(torch.equal(value,model.state_dict()[key]) for key,value in before.items())


def test_test_data_key_is_rejected_before_loader_or_model_forward(fixture):
    _,val,model,data,_=fixture
    value=yaml.safe_load(data.read_text(encoding='utf8'));value['test']='forbidden-test.txt'
    data.write_text(yaml.safe_dump(value),encoding='utf8')
    with pytest.raises(ValueError,match='test'):val.evaluate(model)
    assert not FakeRTDETR.calls


def test_data_directory_cannot_be_used_as_diagnostic_output(fixture):
    module,_,model,data,manifest=fixture
    with pytest.raises(ValueError,match='output'):
        module.FormalOnlineValidation(data,manifest,'cpu',save_dir=manifest.parent/'diagnostic')


def test_empty_loader_is_rejected(fixture):
    _,val,model,_,_=fixture
    val.loader=PrivateLoader();val.loader.conditions=[];val.loader.dataset=[]
    with pytest.raises(ValueError,match='empty'):val.evaluate(model)


def test_detached_validation_model_is_released_without_waiting_for_cyclic_gc(fixture,monkeypatch):
    _,val,model,_,_=fixture
    probes=[];original=FakeRTDETR.fuse
    def track(self,verbose=False):
        probes.append(weakref.ref(self))
        return original(self,verbose)
    monkeypatch.setattr(FakeRTDETR,'fuse',track)
    val.evaluate(model)
    assert probes and probes[0]() is None
