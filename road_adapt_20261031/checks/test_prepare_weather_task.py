import importlib
import json
from pathlib import Path
import pytest


def test_config_generation_pins_all_groups_and_never_starts_training(tmp_path,monkeypatch):
    prep=importlib.import_module('prepare_weather_task')
    root=tmp_path/'research';root.mkdir();output=tmp_path/'runs';configs=tmp_path/'configs'
    common={}
    for seed in (0,1,2):
        path=root/f'common_p7_seed{seed}.pt';path.write_bytes(f'p7-{seed}'.encode())
        path.with_suffix('.json').write_text(json.dumps({'seed':seed,'checkpoint_sha256':prep.sha256(path)}))
        common[seed]=path
    teacher=root/'teacher.pt';teacher.write_bytes(b'teacher')
    packet=dict(data=str(root/'dataset.yaml'),manifest=str(root/'manifest.jsonl'),train_list=str(root/'train.txt'))
    policy=root/'policy.md';policy.write_text('policy')
    monkeypatch.setattr(prep,'ensure_common_initializations',lambda *_a,**_k:common)
    monkeypatch.setattr(prep,'prepare_packets',lambda *_a,**_k:(packet,str(root/'test')))
    receipt=prep.prepare_experiments(root,output,configs,teacher_checkpoint=teacher,protocol_file=policy)
    assert receipt['training_started'] is False and len(receipt['configurations'])==24
    assert not output.exists()
    from weather_task_launch import load_config
    baseline=load_config(configs/'weather_task_baseline.local.yaml')
    hfc=load_config(configs/'weather_task_hfc.s0.local.yaml')
    assert baseline['teacher_checkpoint'] is None
    assert hfc['teacher_sha256']==prep.sha256(teacher)
    for p in receipt['configurations']:
        cfg=load_config(p)
        assert cfg['epochs']==300 and cfg['common_init_sha256']==prep.sha256(common[cfg['seed']])


def test_prepare_reuses_legacy_receipt_when_only_cache_status_changes(tmp_path,monkeypatch):
    prep=importlib.import_module('prepare_weather_task')
    root=tmp_path/'research';root.mkdir();output=tmp_path/'runs';configs=tmp_path/'configs'
    common={}
    for seed in (0,1,2):
        path=root/f'common_p7_seed{seed}.pt';path.write_bytes(f'p7-{seed}'.encode());common[seed]=path
    teacher=root/'teacher.pt';teacher.write_bytes(b'teacher')
    policy=root/'policy.md';policy.write_text('policy')
    packet=dict(data=str(root/'dataset.yaml'),manifest=str(root/'manifest.jsonl'),
        train_list=str(root/'train.txt'),cache_reused=False)
    monkeypatch.setattr(prep,'ensure_common_initializations',lambda *_a,**_k:common)
    monkeypatch.setattr(prep,'prepare_packets',lambda *_a,**_k:(dict(packet),str(root/'test')))
    first=prep.prepare_experiments(root,output,configs,teacher_checkpoint=teacher,protocol_file=policy)
    receipt_path=configs/'weather_task_preparation.local.json'
    # An in-flight preparation using the old version may leave this legacy receipt.
    legacy=dict(first,data=dict(first['data'],cache_reused=False))
    receipt_path.write_text(json.dumps(legacy,indent=2)+'\n',encoding='utf8')
    before={path:(path.read_bytes(),path.stat().st_mtime_ns) for path in configs.iterdir()}
    packet['cache_reused']=True
    second=prep.prepare_experiments(root,output,configs,teacher_checkpoint=teacher,protocol_file=policy)
    assert len(second['configurations'])==24 and 'cache_reused' not in second['data']
    assert before=={path:(path.read_bytes(),path.stat().st_mtime_ns) for path in configs.iterdir()}
    assert not output.exists()


def test_new_preparation_receipt_excludes_transient_cache_status(tmp_path,monkeypatch):
    prep=importlib.import_module('prepare_weather_task')
    root=tmp_path/'research';root.mkdir();configs=tmp_path/'configs'
    common={seed:root/f'common_p7_seed{seed}.pt' for seed in (0,1,2)}
    for seed,path in common.items():path.write_bytes(f'p7-{seed}'.encode())
    teacher=root/'teacher.pt';teacher.write_bytes(b'teacher')
    policy=root/'policy.md';policy.write_text('policy')
    packet=dict(data=str(root/'dataset.yaml'),manifest=str(root/'manifest.jsonl'),
        train_list=str(root/'train.txt'),cache_reused=False)
    monkeypatch.setattr(prep,'ensure_common_initializations',lambda *_a,**_k:common)
    monkeypatch.setattr(prep,'prepare_packets',lambda *_a,**_k:(packet,str(root/'test')))
    prep.prepare_experiments(root,tmp_path/'runs',configs,teacher_checkpoint=teacher,protocol_file=policy)
    receipt=json.loads((configs/'weather_task_preparation.local.json').read_text(encoding='utf8'))
    assert 'cache_reused' not in receipt['data']
    receipt['teacher_sha256']='0'*64
    receipt_path=configs/'weather_task_preparation.local.json'
    receipt_path.write_text(json.dumps(receipt),encoding='utf8');before=receipt_path.read_bytes()
    with pytest.raises(FileExistsError):
        prep.prepare_experiments(root,tmp_path/'runs',configs,teacher_checkpoint=teacher,protocol_file=policy)
    assert receipt_path.read_bytes()==before


def test_prepare_refuses_to_replace_different_local_configuration(tmp_path):
    prep=importlib.import_module('prepare_weather_task')
    path=tmp_path/'config.yaml';path.write_text('old')
    with pytest.raises(FileExistsError):prep.write_identical_or_new(path,'new')
    assert path.read_text()=='old'
