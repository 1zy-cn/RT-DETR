"""A CPU validation timer must not create a CUDA context on GPU hosts."""
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from ultralytics.utils.ops import Profile


def test_cpu_timer_never_synchronizes_available_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    sync=Mock();monkeypatch.setattr(torch.cuda,'synchronize',sync)
    with Profile(device=torch.device('cpu')) as timer:pass
    assert timer.dt>=0 and not sync.called


def test_cuda_timer_explicitly_synchronizes(monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda:True)
    sync=Mock();monkeypatch.setattr(torch.cuda,'synchronize',sync)
    with Profile(device=torch.device('cuda:0')):pass
    assert sync.call_count==2
