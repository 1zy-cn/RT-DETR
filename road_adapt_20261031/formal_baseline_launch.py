"""Start the 300-epoch chapter-four baseline; --check never starts a run."""
import argparse
from contextlib import redirect_stdout,redirect_stderr
import json
import os
from pathlib import Path
import shutil
import sys

import yaml

from baseline_launch import RunLock,Tee,gpu_free_mb
from formal_training_protocol import PATH_FIELDS,CONFIG_FIELDS,validate_formal_config

ROOT=Path(__file__).resolve().parent
DEFAULT_CONFIG=ROOT/'configs/chapter4/baseline_formal.local.yaml'


def load_config(path):
    path=Path(path).resolve()
    config=yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    if not isinstance(config,dict):raise ValueError('Expected a YAML configuration mapping')
    unknown=set(config)-set(CONFIG_FIELDS)
    if unknown:raise ValueError('Unknown configuration fields: '+', '.join(sorted(unknown)))
    for name in PATH_FIELDS:
        if name in config:
            value=Path(config[name])
            config[name]=str((value if value.is_absolute() else path.parent/value).resolve())
    return validate_formal_config(config)


def check_inputs(config):
    config=validate_formal_config(config)
    if config['epochs']!=300:
        raise ValueError('The formal launch profile requires 300 full epochs')
    if Path(sys.executable).resolve()!=Path(config['python']).resolve():
        raise ValueError('Use the configured Python interpreter or Start-Baseline.ps1')
    from baseline_readiness import check_baseline_assets
    result=check_baseline_assets(config,ROOT,full_hash=True)
    result.update(recipe_checked=True,formal_epochs=300,stop_policy=config['stop_policy'])
    return result


def disk_free_gb(path):
    target=Path(path).resolve()
    while not target.exists():
        parent=target.parent
        if parent==target:raise FileNotFoundError('Filesystem root is unavailable: '+str(target))
        target=parent
    return shutil.disk_usage(target).free/(1024**3)


def run_training(config,config_path,resume=None):
    # Import only after UTF-8 logging is active.
    from weather_formal_training import run_formal
    return run_formal(config,config_path,resume=resume)


def execute(config,config_path,*,check=False,resume=None):
    from baseline_readiness import _check_write_paths
    # Protect the actual launch YAML and non-Python sources too, before lock/log
    # creation. Asset verification alone cannot know the config_path argument.
    source_files=[path for path in ROOT.rglob('*') if path.is_file()]
    _check_write_paths({name:Path(config[name]).resolve() for name in ('output','log','lock_file')},
                       inputs=[Path(config_path).resolve(),*source_files])
    result=check_inputs(config)
    if check:
        print('FORMAL_BASELINE_READINESS '+json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        return result
    output=Path(config['output']).resolve()
    if resume:
        resume=Path(resume).resolve()
        if resume!=output/'last.pt':raise ValueError('Resume must use this configuration output/last.pt')
        if not resume.is_file():raise FileNotFoundError(resume)
    elif output.exists():
        raise FileExistsError('Output already exists; use its last.pt to resume an eligible formal run: '+str(output))
    with RunLock(config['lock_file']):
        free=gpu_free_mb(config['device'])
        if free<config['minimum_free_gpu_mb']:
            raise RuntimeError(f'Free GPU memory {free}MB is below {config["minimum_free_gpu_mb"]}MB')
        disk=disk_free_gb(output)
        if disk<config['minimum_free_disk_gb']:
            raise RuntimeError(f'Free disk space {disk:.1f}GB is below {config["minimum_free_disk_gb"]}GB')
        log=Path(config['log']);log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a',encoding='utf-8',buffering=1) as stream:
            with redirect_stdout(Tee(sys.stdout,stream)),redirect_stderr(Tee(sys.stderr,stream)):
                print('FORMAL_BASELINE_START '+json.dumps(dict(pid=os.getpid(),config=str(Path(config_path).resolve()),
                    resume=str(resume) if resume else None,epochs=config['epochs'],free_gpu_mb=free,
                    free_disk_gb=disk,readiness=result),ensure_ascii=False),flush=True)
                try:return run_training(config,config_path,resume)
                except BaseException as error:
                    print('FORMAL_BASELINE_EXIT '+json.dumps(dict(type=type(error).__name__,message=str(error)),
                        ensure_ascii=False),flush=True)
                    raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args(argv)
    try:result=execute(load_config(args.config),args.config,check=args.check,resume=args.resume)
    except KeyboardInterrupt:return 130
    except Exception as error:
        print(f'FORMAL_BASELINE_REFUSED {type(error).__name__}: {error}',file=sys.stderr,flush=True)
        return 1
    return 0 if args.check or result.get('status')=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
