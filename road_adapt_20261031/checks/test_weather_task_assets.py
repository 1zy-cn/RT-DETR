import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml


def _module():
    import weather_task_assets
    return weather_task_assets


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _packet(tmp_path, monkeypatch):
    module = _module()
    monkeypatch.setattr(module, 'SOURCE_COUNTS', {'train': 2, 'valid': 2, 'test': 2})
    rows=[]
    for split in ('train','valid','test'):
        for i in range(2):
            source=tmp_path/'source'/split/f'{split}{i}.jpg'
            source.parent.mkdir(parents=True,exist_ok=True)
            source.write_bytes(f'{split}{i}-original'.encode())
            label=source.with_suffix('.txt');label.write_text('0 0.5 0.5 0.1 0.1\n')
            views=[('clear',0)]
            if split=='valid':views += [(c,1+i) for c in ('fog','rain','lowlight')]
            if split=='test':views += [(c,s) for c in ('fog','rain','lowlight') for s in (1,2)]
            for c,s in views:
                image=source;outlabel=label
                if c!='clear':
                    image=tmp_path/split/f'{split}{i}_{c}{s}.png';image.parent.mkdir(exist_ok=True)
                    image.write_bytes(f'{split}{i}_{c}{s}'.encode());outlabel=image.with_suffix('.txt')
                    outlabel.write_bytes(label.read_bytes())
                rows.append(dict(split=split,original_id=f'{split}{i}',condition=c,severity=s,
                    source_image=str(source),source_label=str(label),output_image=str(image),
                    output_label=str(outlabel),source_sha256=_sha(source),output_sha256=_sha(image),
                    label_sha256=_sha(label),height=1024,width=1024))
    dev=tmp_path/'dev';test=tmp_path/'testpacket';dev.mkdir();test.mkdir()
    for folder,selected in ((dev,[r for r in rows if r['split']!='test']),
                            (test,[r for r in rows if r['split']=='test'])):
        manifest=folder/'manifest.jsonl'
        manifest.write_text('\n'.join(json.dumps(r) for r in selected),encoding='utf8')
        (folder/'preparation_summary.json').write_text(json.dumps(dict(status='completed',
            renderer_version=module.RENDERER_VERSION,renderer_sha256=module.file_sha256(module.RENDERER),
            manifest_sha256=_sha(manifest))))
    train=dev/'train_sources.txt';val=dev/'val_selection.txt'
    train.write_text('\n'.join(r['output_image'] for r in rows if r['split']=='train'))
    val.write_text('\n'.join(r['output_image'] for r in rows if r['split']=='valid'))
    data=dev/'dataset.yaml';data.write_text(yaml.safe_dump(dict(train=str(train),val=str(val),nc=7,
        names={i:n for i,n in enumerate(module.CLASS_NAMES)}),allow_unicode=True),encoding='utf8')
    init=tmp_path/'common.pt';init.write_bytes(b'p7')
    init.with_suffix('.json').write_text(json.dumps(dict(checkpoint_sha256=_sha(init),seed=0,
        profile='r18vd-imagenet-v1',initialization_scope='ImageNet backbone only',
        detector_classes=7,full_coco_detector=False,missing_backbone_keys=[])))
    policy=tmp_path/'protocol.md';policy.write_text('fixed policy')
    snapshot=test/'source_snapshot.json'
    snapshot.write_text(json.dumps([r for r in rows if r['split']=='test' and r['condition']=='clear']))
    lock=test/'generation_lock.json';lock.write_text(json.dumps(dict(no_severe=True)))
    summary=json.loads((test/'preparation_summary.json').read_text())
    summary.update(no_severe=True,source_snapshot_sha256=_sha(snapshot),generation_lock_sha256=_sha(lock),
        lists={},list_sha256={},config_sha256={})
    for group in ('all','primary','clear','fog','rain','lowlight'):
        listing=test/f'test_{group}.txt'
        selected=[r['output_image'] for r in rows if r['split']=='test' and (group=='all'
            or group=='primary' and r['condition']!='clear' or group==r['condition'])]
        listing.write_text('\n'.join(selected),encoding='utf8')
        config=test/'configs'/f'test_{group}.yaml';config.parent.mkdir(exist_ok=True)
        config.write_text(yaml.safe_dump(dict(path=str(test),train=str(train),val=str(val),
            test=str(listing),nc=7,names=list(module.CLASS_NAMES)),allow_unicode=True),encoding='utf8')
        summary['lists'][group]=str(listing);summary['list_sha256'][group]=_sha(listing)
        summary['config_sha256'][group]=_sha(config)
    (test/'preparation_summary.json').write_text(json.dumps(summary),encoding='utf8')
    return dict(data=str(data),manifest=str(dev/'manifest.jsonl'),train_list=str(train),
        common_init=str(init),common_init_sha256=_sha(init),seed=0,configuration='baseline',
        teacher_checkpoint=None,teacher_sha256=None,test_root=str(test),protocol_file=str(policy))


def test_assets_cover_complete_dev_test_without_tensor_import(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch)
    result=_module().check_task_assets(p)
    assert result['source_counts']=={'train':2,'valid':2,'test':2}
    assert result['validation_views']==8 and result['test_views']==14
    assert result['test_model_inference'] is False


def test_assets_reject_corrupted_weather_bytes(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch)
    rows=[json.loads(r) for r in Path(p['manifest']).read_text().splitlines()]
    changed=next(r for r in rows if r['condition']=='rain')
    Path(changed['output_image']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='SHA256'):_module().check_task_assets(p)


def test_assets_reject_incomplete_test_source_combinations(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch);folder=Path(p['test_root']);mf=folder/'manifest.jsonl'
    lines=mf.read_text().splitlines();mf.write_text('\n'.join(lines[:-1]))
    summary=json.loads((folder/'preparation_summary.json').read_text())
    summary['manifest_sha256']=_sha(mf);(folder/'preparation_summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='coverage|combination'):_module().check_task_assets(p)


def test_assets_reject_cross_split_source_identity(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch);mf=Path(p['manifest'])
    rows=[json.loads(r) for r in mf.read_text().splitlines()]
    for row in rows:
        if row['original_id']=='valid0':row['original_id']='train0'
    mf.write_text('\n'.join(json.dumps(r) for r in rows))
    summary=json.loads((mf.parent/'preparation_summary.json').read_text());summary['manifest_sha256']=_sha(mf)
    (mf.parent/'preparation_summary.json').write_text(json.dumps(summary))
    with pytest.raises(ValueError,match='overlap'):_module().check_task_assets(p)


def test_frozen_input_rejects_changed_code_or_data(tmp_path):
    path=tmp_path/'input.txt';path.write_text('old')
    frozen={str(path):_sha(path)}
    _module().verify_task_frozen(frozen)
    path.write_text('new')
    with pytest.raises(ValueError,match='Frozen'):_module().verify_task_frozen(frozen)


def test_init_manifest_must_match_seed_and_scope(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch);meta=Path(p['common_init']).with_suffix('.json')
    value=json.loads(meta.read_text());value['seed']=1;meta.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='initialization'):_module().check_task_assets(p)


@pytest.mark.parametrize('relative',['source_snapshot.json','generation_lock.json',
    'test_primary.txt','configs/test_rain.yaml'])
def test_assets_reject_changed_test_metadata_bindings(tmp_path,monkeypatch,relative):
    p=_packet(tmp_path,monkeypatch)
    path=Path(p['test_root'])/relative
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='SHA256'):_module().check_task_assets(p)


def test_frozen_inputs_include_test_lists_configs_and_provenance(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch)
    frozen=_module().freeze_task_inputs(p,__file__)
    for relative in ('source_snapshot.json','generation_lock.json','test_primary.txt','configs/test_rain.yaml'):
        assert str((Path(p['test_root'])/relative).resolve()) in frozen
    (Path(p['test_root'])/'configs/test_rain.yaml').write_text('changed')
    with pytest.raises(ValueError,match='Frozen'):_module().verify_task_frozen(frozen)


@pytest.mark.parametrize('field',['source_snapshot_sha256','generation_lock_sha256',
    'list_sha256','config_sha256'])
def test_assets_require_nonnull_test_metadata_digests(tmp_path,monkeypatch,field):
    p=_packet(tmp_path,monkeypatch)
    path=Path(p['test_root'])/'preparation_summary.json';summary=json.loads(path.read_text())
    if field in ('list_sha256','config_sha256'):summary[field]['all']=None
    else:summary[field]=None
    path.write_text(json.dumps(summary),encoding='utf8')
    with pytest.raises(ValueError,match='SHA256'):_module().check_task_assets(p)


def test_inventory_resolves_and_checks_each_unique_path_once(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch)
    resolves=Counter();exists=Counter()
    original_resolve=Path.resolve;original_is_file=Path.is_file
    def resolve(path,*args,**kwargs):
        resolves[str(path)]+=1
        return original_resolve(path,*args,**kwargs)
    def is_file(path):
        exists[str(path)]+=1
        return original_is_file(path)
    monkeypatch.setattr(Path,'resolve',resolve)
    monkeypatch.setattr(Path,'is_file',is_file)
    paths,_,receipt=_module()._inventory(p)
    assert receipt['source_counts']=={'train':2,'valid':2,'test':2}
    assert sum(resolves.values())<=len(paths)+4
    assert max(resolves.values())==1
    assert max(exists.values())==1


def test_inventory_rechecks_missing_files_in_every_invocation(tmp_path,monkeypatch):
    p=_packet(tmp_path,monkeypatch)
    _module()._inventory(p)
    rows=[json.loads(line) for line in Path(p['manifest']).read_text().splitlines()]
    Path(rows[0]['source_image']).unlink()
    with pytest.raises(ValueError,match='Missing input'):_module()._inventory(p)
