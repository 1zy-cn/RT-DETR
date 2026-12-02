"""R18-vd route-B contracts: author parity, reproducible common initialization and H/F sharing."""
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'ultralytics/cfg/models/rt-detr/weather-r18vd'
WEIGHTS = Path(os.environ.get('R18VD_AUTHOR_WEIGHTS', 'D:/Users/86186/ResearchData/SVRDD-initialization/r18vd-imagenet-20261201/ResNet18_vd_pretrained_from_paddle.pth'))

@pytest.fixture(autouse=True)
def cpu_runtime():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)

def implementation():
    name = 'ultralytics.nn.Addmodules.Chapter4R18VD'
    assert importlib.util.find_spec(name), 'Independent official R18-vd implementation is missing'
    return importlib.import_module(name)

def test_official_shortcut_handles_odd_inputs_without_changing_legacy_b():
    module = implementation()
    stage = module.R18VDStage(64, 128, 2, 'BasicBlock', 3).eval()
    from ultralytics.nn.Addmodules.ResNet import ConvNormLayer
    legacy = ConvNormLayer(3, 32, 3, 2)
    assert legacy.conv.bias is not None
    assert stage.blocks[0].short.pool.ceil_mode
    assert all(m.bias is None for m in stage.modules() if isinstance(m, torch.nn.Conv2d))
    with torch.no_grad():
        assert stage(torch.randn(1, 64, 15, 17)).shape == (1, 128, 8, 9)

def test_vd_haar_shares_transform_and_preserves_remaining_residual_block():
    block = implementation().R18VDHaarStage(64, 128, 2, 'BasicBlock', 3).eval().blocks[0]
    seen = []
    a = block.branch2a.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
    b = block.short.register_forward_pre_hook(lambda m, x: seen.append(x[0]))
    with torch.no_grad():
        y = block(torch.randn(1, 64, 15, 17))
    a.remove(); b.remove()
    assert len(seen) == 2 and seen[0].data_ptr() == seen[1].data_ptr()
    assert y.shape == (1, 128, 8, 9)

def reference_backbone(directory):
    # Execute the pinned, unedited author source; only replace its unrelated registry decorator.
    package = types.ModuleType('_author_r18vd'); package.__path__ = [str(directory)]
    sys.modules['_author_r18vd'] = package
    core = types.ModuleType('src.core'); core.register = lambda cls: cls
    previous = sys.modules.get('src.core')
    sys.modules['src.core'] = core
    try:
        spec = importlib.util.spec_from_file_location('_author_r18vd.presnet', directory/'presnet.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    finally:
        if previous is None: sys.modules.pop('src.core', None)
        else: sys.modules['src.core'] = previous
    return module.PResNet(18, variant='d', freeze_norm=False, return_idx=[0, 1, 2, 3])

@pytest.mark.skipif(not WEIGHTS.is_file(), reason='Opt-in downloaded author ImageNet weights required')
def test_real_author_weights_backbone_forward_parity():
    implementation()
    from weather_task_initialization import load_author_backbone_weights, restore_r18vd_bn_metadata
    from weather_hfc_training import WeatherHFCModel
    directory = os.environ.get('R18VD_REFERENCE_ROOT')
    if not directory:
        pytest.skip('Set R18VD_REFERENCE_ROOT to immutable pinned author source directory')
    author = reference_backbone(Path(directory)).eval()
    author.load_state_dict(torch.load(WEIGHTS, map_location='cpu'), strict=True)
    student = WeatherHFCModel(str(CONFIGS/'baseline.yaml')).eval()
    restore_r18vd_bn_metadata(student)
    audit = load_author_backbone_weights(student, WEIGHTS)
    assert not audit['missing_backbone_keys'] and not audit['unused_author_keys']
    for size in ((64, 64), (65, 67)):
        x = torch.linspace(-1, 1, 3*size[0]*size[1]).reshape(1, 3, *size)
        actual = []
        with torch.inference_mode():
            expected = author(x)
            for i, layer in enumerate(student.model[:8]):
                x = layer(x)
                if i >= 4: actual.append(x)
        for left, right in zip(actual, expected):
            torch.testing.assert_close(left, right, rtol=1e-5, atol=1e-6)

@pytest.mark.skipif(not WEIGHTS.is_file(), reason='Opt-in downloaded author ImageNet weights required')
def test_common_initialization_preserves_head_weights_and_only_adds_factor_parameters(tmp_path):
    implementation()
    from weather_task_initialization import create_common_initialization, initialize_student
    from ultralytics.nn.Addmodules.WeatherHFC import WeatherFrequencySelection
    snapshot = tmp_path/'seed7.pt'
    manifest = create_common_initialization(WEIGHTS, snapshot, 7)
    assert manifest['seed'] == 7 and manifest['initialization_scope'] == 'ImageNet backbone only'
    baseline = initialize_student('baseline', snapshot).eval()
    assert baseline.model[-1].nc == 7
    assert all(m.eps == 1e-5 and m.momentum == .1 for layer in baseline.model[:8]
               for m in layer.modules() if isinstance(m, torch.nn.BatchNorm2d))
    baseline_state = baseline.state_dict()
    h_projections = None
    for factor in ('baseline', 'h', 'f', 'c', 'hf', 'hc', 'fc', 'hfc'):
        audit_path = tmp_path/f'{factor}.json'
        model = initialize_student(factor, snapshot, audit_path=audit_path).eval()
        state = model.state_dict()
        for key, value in baseline_state.items():
            if key in state and state[key].shape == value.shape:
                torch.testing.assert_close(state[key], value, rtol=0, atol=0)
        assert model.consistency_enabled == ('c' in factor and factor != 'baseline')
        assert audit_path.is_file()
        if factor != 'baseline' and 'h' in factor:
            projections = {k: v for k, v in state.items() if k.startswith('model.5.blocks.0.')
                           and ('branch2a.conv' in k or k.startswith('model.5.blocks.0.short.conv'))}
            if h_projections is None: h_projections = projections
            for key, value in projections.items():
                torch.testing.assert_close(value, h_projections[key], rtol=0, atol=0)
        for module in model.modules():
            if isinstance(module, WeatherFrequencySelection):
                x = torch.randn(1, module.in_channels, 7, 9)
                with torch.no_grad(): torch.testing.assert_close(module(x), x, atol=1e-6, rtol=1e-5)
    # Rebuilding with the same seed must exactly reproduce every trainable parameter.
    second = tmp_path/'seed7_again.pt'
    create_common_initialization(WEIGHTS, second, 7)
    for key, value in initialize_student('baseline', second).state_dict().items():
        torch.testing.assert_close(value, baseline_state[key], rtol=0, atol=0)

@pytest.mark.skipif(not WEIGHTS.is_file(), reason='Opt-in downloaded author ImageNet weights required')
def test_h_initialization_audit_includes_new_batch_counter(tmp_path):
    from weather_task_initialization import create_common_initialization, initialize_student
    common = tmp_path/'p7.pt'
    create_common_initialization(WEIGHTS, common, 0)
    model = initialize_student('h', common)
    # PyTorch's backward-compatible loader suppresses absent BN counter keys;
    # provenance still has to inventory this new state entry explicitly.
    assert 'model.5.blocks.0.short.norm.num_batches_tracked' in model.weather_task_initialization['new_keys']
