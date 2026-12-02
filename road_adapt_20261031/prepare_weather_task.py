"""Prepare portable route-B metadata, shared initializations and 24 configs; never train."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

import yaml

ROOT=Path(__file__).resolve().parent
AUTHOR_URL='https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth'
AUTHOR_SHA='911a745b62e173c8f4b9af513c2ea295428cf23f1bbfe9048381500f140fd720'


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def write_identical_or_new(path,text):
    path=Path(path)
    if path.exists():
        if path.read_text(encoding='utf8')!=text:raise FileExistsError(f'Refusing to replace different configuration: {path}')
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='\n') as f:f.write(text)


def write_preparation_receipt(path,receipt):
    """Ignore cache-hit status when comparing immutable preparation identity."""
    def identity(value):
        stable=dict(value)
        stable['data']={k:v for k,v in value['data'].items() if k!='cache_reused'}
        return stable
    path=Path(path);stable=identity(receipt)
    if path.exists():
        # Old, already prepared receipts may retain the first cache-miss flag.
        if identity(json.loads(path.read_text(encoding='utf8')))!=stable:
            raise FileExistsError(f'Refusing to replace different configuration: {path}')
    else:
        write_identical_or_new(path,json.dumps(stable,ensure_ascii=False,indent=2)+'\n')
    return stable


def ensure_common_initializations(research_data_root,*,author_weights=None,download=False,proxy=None):
    root=Path(research_data_root)/'SVRDD-initialization/r18vd-imagenet-20261201'
    root.mkdir(parents=True,exist_ok=True)
    weights=Path(author_weights) if author_weights else root/'ResNet18_vd_pretrained_from_paddle.pth'
    if not weights.is_file():
        if not download:raise FileNotFoundError(f'Provide --author-weights or --download-backbone: {weights}')
        weights.parent.mkdir(parents=True,exist_ok=True);temporary=weights.with_suffix('.download')
        if temporary.exists():raise FileExistsError(temporary)
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({'http':proxy,'https':proxy}) if proxy else urllib.request.ProxyHandler())
        try:
            with opener.open(AUTHOR_URL,timeout=60) as response,temporary.open('xb') as out:
                while block:=response.read(2**20):out.write(block)
            if sha256(temporary)!=AUTHOR_SHA:raise ValueError('Author weight SHA256 differs')
            if weights.exists():raise FileExistsError(weights)
            os.replace(temporary,weights)
        finally:
            if temporary.exists():temporary.unlink()
    if sha256(weights)!=AUTHOR_SHA:raise ValueError('Author weight SHA256 differs')
    from weather_task_initialization import create_common_initialization
    values={}
    for seed in (0,1,2):
        path=root/f'common_p7_seed{seed}.pt';meta=path.with_suffix('.json')
        if path.exists() or meta.exists():
            if not path.is_file() or not meta.is_file():raise ValueError('Incomplete common initialization: '+str(path))
            record=json.loads(meta.read_text(encoding='utf8'))
            if record.get('seed')!=seed or record.get('checkpoint_sha256')!=sha256(path):
                raise ValueError('Common initialization identity differs: '+str(path))
        else:create_common_initialization(weights,path,seed)
        values[seed]=path.resolve()
    return values


def prepare_packets(research_data_root,cache_root):
    from weather_task_launch import rebase_prepared_metadata,rebase_prepared_test_metadata
    dev=rebase_prepared_metadata(research_data_root,cache_root)
    test=rebase_prepared_test_metadata(research_data_root,cache_root)
    return dev,test['test_root']


def prepare_experiments(research_data_root,output_root,config_dir,*,author_weights=None,
                        teacher_checkpoint=None,protocol_file=None,download=False,proxy=None):
    from weather_task_protocol import CONFIGURATIONS,default_task_config,validate_task_config
    data_root=Path(research_data_root).resolve();output_root=Path(output_root).resolve()
    config_dir=Path(config_dir).resolve()
    common=ensure_common_initializations(data_root,author_weights=author_weights,download=download,proxy=proxy)
    dev,test=prepare_packets(data_root,data_root/'SVRDD-experiment-inputs/weather-task-v2')
    teacher=Path(teacher_checkpoint).resolve() if teacher_checkpoint else data_root/'SVRDD-local-runs/svrdd-r18-baseline-officialsplit-local-amp-b8-p20-s0/weights/best.pt'
    if not teacher.is_file():raise FileNotFoundError('C groups require the explicit original-image teacher: '+str(teacher))
    teacher_sha=sha256(teacher)
    policy=Path(protocol_file).resolve() if protocol_file else ROOT/'docs/experiments/weather_task_v2_design_20261201.md'
    if not policy.is_file():raise FileNotFoundError(policy)
    configurations=[]
    for seed in (0,1,2):
        for name in CONFIGURATIONS:
            cfg=default_task_config(configuration=name,seed=seed)
            run=f'weather-task-v2-{name}-s{seed}'
            cfg.update(python=str(Path(sys.executable).resolve()),data=dev['data'],manifest=dev['manifest'],
                train_list=dev['train_list'],common_init=str(common[seed]),common_init_sha256=sha256(common[seed]),
                teacher_checkpoint=str(teacher) if 'c' in name else None,
                teacher_sha256=teacher_sha if 'c' in name else None,test_root=str(test),
                output=str(output_root/run),log=str(output_root/'logs'/f'{run}.log'),
                lock_file=str(output_root/'locks/weather-task-v2.lock'),protocol_file=str(policy),
                save_period_epochs=25)
            cfg=validate_task_config(cfg)
            text=yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False)
            target=config_dir/f'weather_task_{name}.s{seed}.local.yaml'
            write_identical_or_new(target,text);configurations.append(str(target))
            if seed==0:write_identical_or_new(config_dir/f'weather_task_{name}.local.yaml',text)
    receipt=dict(training_started=False,route='weather_task_v2',formal_epochs=300,
        initialization='author ImageNet R18vd backbone + common seeded new seven-class neck/head',
        configurations=configurations,data=dev,test_root=str(test),output_root=str(output_root),
        teacher_checkpoint=str(teacher),teacher_sha256=teacher_sha)
    return write_preparation_receipt(config_dir/'weather_task_preparation.local.json',receipt)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--research-data-root',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--config-dir',type=Path,default=ROOT/'configs/chapter4')
    p.add_argument('--author-weights',type=Path);p.add_argument('--teacher',type=Path)
    p.add_argument('--download-backbone',action='store_true');p.add_argument('--proxy')
    a=p.parse_args(argv)
    result=prepare_experiments(a.research_data_root,a.output_root,a.config_dir,
        author_weights=a.author_weights,teacher_checkpoint=a.teacher,download=a.download_backbone,proxy=a.proxy)
    print('WEATHER_EXPERIMENT_PREPARED '+json.dumps(result,ensure_ascii=False),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
