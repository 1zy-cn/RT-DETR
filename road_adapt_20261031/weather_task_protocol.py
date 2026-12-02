"""Pure, versioned full-weather-task recipe; never imports a model framework.

The v2 student starts from an ImageNet R18-vd backbone and a seeded new P7 head.
The original B0 is exclusively a frozen reference teacher for C treatments.
"""
from copy import deepcopy
import math
from numbers import Real
import re

SOURCE_IMAGES = 6000
VALID_IMAGES = 4000
WEATHER_IMAGES = 3000
CONFIGURATIONS = ('baseline', 'h', 'f', 'c', 'hf', 'hc', 'fc', 'hfc')
RENDERER_VERSION = 'svrdd-online-rgb-20261126-r1'
PATH_FIELDS = ('python', 'data', 'manifest', 'train_list', 'common_init',
               'teacher_checkpoint', 'test_root', 'output', 'log', 'lock_file', 'protocol_file')
GEOMETRY = dict(fliplr=.5, translate=.05, scale=.2, degrees=0., shear=0.,
                perspective=0., flipud=0., hsv_h=0., hsv_s=0., hsv_v=0.,
                mosaic=0., mixup=0., copy_paste=0.)
FIXED = dict(version=2, profile='weather_task_v2',
    initialization='r18vd_imagenet_backbone', epochs=300, batch=8, workers=0,
    imgsz=640, schedule_seed=20261126, lr=.0001, backbone_lr_scale=.1,
    optimizer='AdamW', lrf=.1, warmup_updates=3750, weight_decay=.0001,
    gradient_clip=.1, amp=True, initial_amp_scale=64., ema_decay=.9999,
    ema_tau=2000, val_batch=4, eval_every_epochs=1, stop_policy='fixed_epochs',
    selection_policy='pooled_weather_map50_95', consistency_target=.1,
    consistency_start_epoch=10, consistency_ramp_epochs=10,
    session_wall_hours=None)
DEFAULTS = dict(FIXED, seed=0, configuration='baseline', device='0',
    common_init_sha256='REPLACE_WITH_PINNED_64_HEX_SHA256', teacher_sha256=None,
    geometry=GEOMETRY, max_batch_attempts=8, max_skip_ratio=.1,
    checkpoint_interval_updates=250, save_period_epochs=6,
    minimum_free_gpu_mb=4600, minimum_free_disk_gb=40,
    patience=20, min_epochs=1, min_delta=.0001,
    clear_delta=.005, min_weather_gain=.005, max_weather_drawdown=.005)
CONFIG_FIELDS = frozenset(DEFAULTS) | frozenset(PATH_FIELDS)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name, minimum=None, maximum=None):
    _require(isinstance(value, Real) and not isinstance(value, bool), f'Invalid {name}')
    value = float(value)
    _require(math.isfinite(value) and (minimum is None or value >= minimum)
             and (maximum is None or value <= maximum), f'Invalid {name}')
    return value


def default_task_config(*, configuration='baseline', seed=0):
    """Return an explicit template. SHA placeholders intentionally fail preflight."""
    _require(configuration in CONFIGURATIONS, 'Invalid configuration')
    value = deepcopy(DEFAULTS)
    value.update(configuration=configuration, seed=seed)
    for field in PATH_FIELDS:
        value[field] = f'/absolute/path/to/{field}'
    if 'c' in configuration:
        value['teacher_sha256'] = 'REPLACE_WITH_ORIGINAL_B0_64_HEX_SHA256'
    else:
        value['teacher_checkpoint'] = None
    return value


def validate_task_config(config):
    """Reject foreign profiles, unregistered recipes and ambiguous initializers."""
    _require(isinstance(config, dict), 'Expected a configuration mapping')
    _require(not set(config) - CONFIG_FIELDS,
             f'Unknown configuration fields: {sorted(set(config) - CONFIG_FIELDS)}')
    _require(not CONFIG_FIELDS - set(config),
             f'Missing configuration fields: {sorted(CONFIG_FIELDS - set(config))}')
    for key, expected in FIXED.items():
        _require(type(config[key]) is type(expected) and config[key] == expected,
                 f'{key} is frozen to {expected!r} in weather_task_v2')
    _require(config['configuration'] in CONFIGURATIONS, 'Invalid configuration')
    _require(type(config['seed']) is int and config['seed'] in (0, 1, 2), 'seed must be 0, 1 or 2')
    _require(isinstance(config['device'], str)
             and (config['device'] == 'cpu' or config['device'].isdecimal()), 'Invalid device')
    _require(config['geometry'] == GEOMETRY, 'geometry differs from the frozen shared-pair policy')
    has_c = 'c' in config['configuration']
    for key in PATH_FIELDS:
        if key == 'teacher_checkpoint' and not has_c:
            _require(config[key] is None, 'teacher_checkpoint is only allowed for C groups')
        else:
            _require(isinstance(config[key], str) and config[key].strip(), f'Missing {key} path')
    for key in ('common_init_sha256', 'teacher_sha256'):
        if key == 'teacher_sha256' and not has_c:
            _require(config[key] is None, 'teacher_sha256 is only allowed for C groups')
        else:
            _require(isinstance(config[key], str)
                     and re.fullmatch('[0-9a-f]{64}', config[key]) is not None,
                     f'{key} must be an explicit lowercase SHA256 digest')
    _require(not has_c or config['common_init'] != config['teacher_checkpoint'],
             'Student common_init must differ from the B0 teacher')
    _require(SOURCE_IMAGES % config['batch'] == 0, 'batch must divide 6000 sources')
    _require(0 < config['warmup_updates'] < config['epochs'] * SOURCE_IMAGES // config['batch'],
             'Warmup must be shorter than the complete full-training budget')
    for name in ('max_batch_attempts', 'checkpoint_interval_updates', 'save_period_epochs',
                 'minimum_free_gpu_mb', 'patience', 'min_epochs'):
        _require(type(config[name]) is int and config[name] > 0, f'Invalid {name}')
    _require(config['min_epochs'] <= 300, 'Invalid min_epochs')
    _require(_number(config['max_skip_ratio'], 'max_skip_ratio', 0., 1.) < 1., 'Invalid max_skip_ratio')
    _require(_number(config['minimum_free_disk_gb'], 'minimum_free_disk_gb', 0.) > 0., 'Invalid disk threshold')
    for name in ('min_delta', 'clear_delta', 'min_weather_gain', 'max_weather_drawdown'):
        _number(config[name], name, 0., 1.)
    return deepcopy(config)


def build_task_protocol(config, renderer_version=RENDERER_VERSION):
    value = validate_task_config(config)
    _require(renderer_version == RENDERER_VERSION, 'Unregistered renderer_version')
    steps = SOURCE_IMAGES // value['batch']
    total = value['epochs'] * steps
    use_c = 'c' in value['configuration']
    value.update(mode='online_weather_main', execution_profile='weather_task_v2',
        launch_config=None, renderer_version=renderer_version, steps_per_epoch=steps,
        source_images=SOURCE_IMAGES, validation_images=VALID_IMAGES,
        weather_validation_images=WEATHER_IMAGES, total_updates=total, updates=total,
        eval_updates=list(range(steps, total + 1, steps)), gate_updates=[],
        max_skips=math.floor(total * value['max_skip_ratio']),
        attempt_cap=total + math.floor(total * value['max_skip_ratio']),
        max_wall_seconds=None, session_wall_seconds=None, smoke_updates=0, test_used=False,
        use_h='h' in value['configuration'], use_f='f' in value['configuration'], use_c=use_c,
        consistency_weight=value['consistency_target'] if use_c else 0.,
        teacher_frozen=True, teacher_cost_policy='separate_pretraining_excluded_from_student_budget',
        head_initialization='seeded_new_P7_shared_across_treatments',
        pretrained_scope='ImageNet_backbone_only_not_full_COCO_detector',
        render_resolution='original source geometry before one native square resize to640')
    return value


def consistency_weight(protocol, completed_updates):
    """Continuous ramp after ten fully completed source epochs; uses saved cursor."""
    _require(type(completed_updates) is int and 0 <= completed_updates <= protocol['total_updates'],
             'Invalid completed_updates')
    if not protocol['use_c']:
        return 0.
    start = protocol['consistency_start_epoch'] * protocol['steps_per_epoch']
    ramp = protocol['consistency_ramp_epochs'] * protocol['steps_per_epoch']
    return protocol['consistency_target'] * min(1., max(0., (completed_updates - start) / ramp))


def validate_resume_protocol(saved, protocol):
    _require(isinstance(saved, dict) and saved.get('status') in
             {'running', 'paused_session', 'paused_user_interrupt', 'paused_development'},
             'Cannot resume completed, failed or foreign task checkpoints')
    _require(isinstance(saved.get('protocol'), dict)
             and saved['protocol'].get('execution_profile') == 'weather_task_v2',
             'Old B0/bounded checkpoints cannot resume weather_task_v2')
    _require(saved['protocol'] == protocol, 'Frozen task protocol or full LR horizon changed')


class TaskWeatherSelection:
    """Best trained checkpoint by pooled fog+rain+lowlight AP50:95, without gates."""
    def __init__(self):
        self.best = None
        self.last_step = 0

    @staticmethod
    def score(result):
        try:
            group = result['groups']['degraded']
            _require(type(group.get('images')) is int and group['images'] == WEATHER_IMAGES,
                     'Selection requires all 3000 pooled weather validation images')
            return _number(group['metrics']['metrics/mAP50-95(B)'], 'pooled weather AP50:95', 0., 1.)
        except (KeyError, TypeError) as exc:
            raise ValueError('Selection requires the pooled weather validation result') from exc

    def observe(self, step, result):
        _require(type(step) is int and step > self.last_step, 'Selection steps must increase after training')
        weather = self.score(result)
        selected = self.best is None or weather > self.best['weather']
        if selected:
            self.best = dict(step=step, weather=weather, result=deepcopy(result))
        self.last_step = step
        return dict(eligible=True, selected=selected, weather=weather, clear_gate=False,
                    policy='pooled_weather_map50_95')

    def state_dict(self):
        return dict(version=2, policy='pooled_weather_map50_95', last_step=self.last_step,
                    best=deepcopy(self.best))

    @classmethod
    def from_state_dict(cls, state):
        _require(isinstance(state, dict) and set(state) == {'version', 'policy', 'last_step', 'best'}
                 and state['version'] == 2 and state['policy'] == 'pooled_weather_map50_95',
                 'Foreign selection state')
        instance = cls()
        _require(type(state['last_step']) is int and state['last_step'] >= 0, 'Invalid selection cursor')
        best = state['best']
        if best is None:
            _require(state['last_step'] == 0, 'Missing best trained selection')
        else:
            _require(isinstance(best, dict) and set(best) == {'step', 'weather', 'result'}
                     and type(best['step']) is int and 0 < best['step'] <= state['last_step'],
                     'Invalid best selection cursor')
            _require(cls.score(best['result']) == best['weather'], 'Selection score differs from its metrics')
        instance.best, instance.last_step = deepcopy(best), state['last_step']
        return instance
