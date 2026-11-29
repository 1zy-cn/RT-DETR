"""Exercise real subprocess decoders under UTF-8 mode with legacy native output."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('target',['readiness','launch'])
def test_gpu_probe_tolerates_gbk_output_in_utf8_python(target):
    # Fake only the command selection. The bytes, pipes, reader threads and
    # text decoder are real, which reproduces the Windows nvidia-smi failure.
    script=r'''
import json,subprocess,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import baseline_readiness as readiness
import baseline_launch as launch
real_run=subprocess.run
def native_output(args,**kwargs):
    if any('--query-gpu=index,' in str(arg) for arg in args):
        output=b'0, NVIDIA GeForce RTX 3060 Laptop GPU, 610.88, 6144, 5222\n'
    elif '--query-gpu=memory.free' in args:
        output=b'5222\n'
    else:
        output=('CUDA Version: 11.8\nProcesses: 中文进程\n').encode('gbk')
    stderr='中文诊断\n'.encode('gbk')
    child='import sys;sys.stdout.buffer.write(bytes.fromhex('+repr(output.hex())+'));sys.stderr.buffer.write(bytes.fromhex('+repr(stderr.hex())+'))'
    return real_run([sys.executable,'-c',child],**kwargs)
subprocess.run=native_output
readiness.shutil.which=lambda name:'private-fake-nvidia-smi'
assert sys.flags.utf8_mode==1
if sys.argv[2]=='readiness':
    result=readiness._query_gpu('0')
    assert result['available'] and result['free_mb']==5222
    assert result['cuda_version_reported']=='11.8'
    assert result['cuda_context_initialized'] is False
else:
    assert launch.gpu_free_mb('0')==5222
print('NATIVE_GPU_DECODE_PASSED')
'''
    env=dict(os.environ,PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    result=subprocess.run([sys.executable,'-X','utf8','-c',script,str(ROOT),target],cwd=ROOT,
        env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=30)
    assert result.returncode==0,result.stdout+'\n'+result.stderr
    assert 'UnicodeDecodeError' not in result.stderr,result.stderr
    assert 'NATIVE_GPU_DECODE_PASSED' in result.stdout
