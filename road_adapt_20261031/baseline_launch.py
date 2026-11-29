"""Manual local B baseline. --check reads inputs without starting a run."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT/'configs/chapter4/baseline_local.yaml'
PATH_FIELDS = ('python','data','manifest','train_list','weights','clear_reference','test_root',
               'output','log','lock_file','protocol_file')
FIELDS = set(PATH_FIELDS) | {'version','profile','configuration','seed','schedule_seed','batch',
    'workers','device','imgsz','updates','lr','lrf','eval_updates','minimum_free_gpu_mb'}


def load_config(path):
    path=Path(path).resolve()
    config=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(config,dict):raise ValueError('Expected a YAML configuration mapping')
    unknown=set(config)-FIELDS
    if unknown:raise ValueError('Unknown configuration fields: '+', '.join(sorted(unknown)))
    for key in PATH_FIELDS:
        if key in config:
            value=Path(config[key]);config[key]=str((value if value.is_absolute() else path.parent/value).resolve())
    return config


class RunLock:
    """OS lock held by the training process itself; stale PID files are harmless."""
    def __init__(self,path):self.path=Path(path);self.stream=None
    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open('a+b')
        self.stream.seek(0,2)
        if self.stream.tell()==0:self.stream.write(b' ');self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close();self.stream=None
            raise RuntimeError('A baseline launcher is already running; duplicate start rejected') from exc
        return self
    def __exit__(self,*args):
        if self.stream:
            self.stream.seek(0)
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.stream,fcntl.LOCK_UN)
            self.stream.close();self.stream=None


class Tee:
    def __init__(self,console,log):self.console,self.log=console,log
    def write(self,value):
        self.log.write(value);self.log.flush()
        try:self.console.write(value);self.console.flush()
        except UnicodeError:pass
        return len(value)
    def flush(self):
        self.log.flush()
        try:self.console.flush()
        except UnicodeError:pass
    def isatty(self):return False
    @property
    def encoding(self):return 'utf-8'


def check_inputs(config):
    if str(Path(sys.executable).resolve()).casefold()!=str(Path(config['python']).resolve()).casefold():
        raise ValueError('Use the configured Python interpreter or Start-Baseline.ps1')
    from baseline_readiness import check_baseline_inputs
    return check_baseline_inputs(config,ROOT,full_hash=True)


def gpu_free_mb(device):
    result=subprocess.run(['nvidia-smi',f'--id={device}','--query-gpu=memory.free',
        '--format=csv,noheader,nounits'],capture_output=True,text=True,encoding='utf-8',errors='replace',check=True,timeout=15)
    return int(result.stdout.strip())


def runtime_arguments(config,config_path,resume=None):
    if resume:return ['--resume',str(Path(resume).resolve())]
    args=['--execution-profile','baseline_fixed_v1','--launch-config',str(Path(config_path).resolve())]
    for key in ('data','manifest','train_list','output','weights','clear_reference','protocol_file',
                'batch','updates','lr','lrf','seed','device','schedule_seed'):
        args.extend(['--'+key.replace('_','-'),str(config[key])])
    args.extend(['--eval-updates',*map(str,config['eval_updates'])])
    return args


def run_training(config,config_path,resume=None):
    # Import after the log is open so the native logger uses the same UTF-8 tee.
    from weather_online_training import main as run_online
    return run_online(runtime_arguments(config,config_path,resume))


def execute(config,config_path,*,check=False,resume=None):
    if check:
        result=check_inputs(config)
        print('BASELINE_READINESS '+json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        return result
    # Validate every write destination before even creating the lock file.
    result=check_inputs(config)
    # Lock spans CUDA creation and all training; no detached child is spawned.
    with RunLock(config['lock_file']):
        output=Path(config['output'])
        if resume:
            resume=Path(resume).resolve()
            if resume!=output/'last.pt':raise ValueError('Resume must use this configuration output/last.pt')
            if not resume.is_file():raise FileNotFoundError(resume)
        elif output.exists():
            raise FileExistsError('Output already exists; inspect it and use --resume for an eligible paused run: '+str(output))
        free=gpu_free_mb(config['device'])
        minimum=config['minimum_free_gpu_mb']
        if free<minimum:raise RuntimeError(f'Free GPU memory {free}MB is below {minimum}MB; close other GPU applications and retry')
        log=Path(config['log']);log.parent.mkdir(parents=True,exist_ok=True)
        with log.open('a',encoding='utf-8',buffering=1) as stream:
            with redirect_stdout(Tee(sys.stdout,stream)),redirect_stderr(Tee(sys.stderr,stream)):
                print('BASELINE_MANUAL_START '+json.dumps(dict(pid=os.getpid(),resume=str(resume) if resume else None,
                    config=str(Path(config_path).resolve()),free_gpu_mb=free,readiness=result),ensure_ascii=False),flush=True)
                try:return run_training(config,config_path,resume)
                except BaseException as exc:
                    print('BASELINE_EXIT '+json.dumps(dict(type=type(exc).__name__,message=str(exc)),ensure_ascii=False),flush=True)
                    raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--resume',type=Path)
    args=parser.parse_args(argv)
    try:
        result=execute(load_config(args.config),args.config,check=args.check,resume=args.resume)
    except KeyboardInterrupt:return 130
    except Exception as exc:
        print(f'BASELINE_REFUSED {type(exc).__name__}: {exc}',file=sys.stderr,flush=True);return 1
    if args.check:return 0
    return 0 if result.get('status')=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
