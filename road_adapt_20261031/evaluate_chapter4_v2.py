"""Inspect or evaluate a frozen Chapter 4 v2 pair once on the main and optional S3 views."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import yaml

from weather_task_assets import CLASS_NAMES, RENDERER, RENDERER_VERSION, file_sha256
from weather_task_protocol import CONFIGURATIONS, FIXED


SOURCE_COUNT = 1000
WEATHERS = ('fog', 'rain', 'lowlight')
MAIN_VIEWS = (('clear', 0), *((weather, severity) for weather in WEATHERS for severity in (1, 2)))
PATH_KEYS = ('source_image', 'source_label', 'output_image', 'output_label')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_text(path):
    return path.read_text(encoding='utf-8-sig')


def read_json(path):
    return json.loads(read_text(path))


def class_names(names):
    if isinstance(names, dict) and len(names) == len(CLASS_NAMES):
        return tuple(names.get(i, names.get(str(i))) for i in range(len(CLASS_NAMES)))
    return tuple(names) if isinstance(names, (list, tuple)) else ()


def row_key(row):
    return row['original_id'], row['condition'], row['severity']


def source_binding(row):
    return tuple(row[key] for key in ('source_image', 'source_label', 'source_sha256', 'label_sha256'))


def load_main_packet(root):
    """Inspect paths and frozen metadata without reading image or label bytes."""
    root = Path(root).resolve(strict=True)
    manifest = root/'manifest.jsonl'
    summary_path = root/'preparation_summary.json'
    summary = read_json(summary_path)
    manifest_hash = file_sha256(manifest)
    require(summary.get('status') == 'completed' and summary.get('no_severe') is True
            and not (root/'failure.json').exists(), 'Expected the completed light/moderate main packet')
    require(summary.get('renderer_version') == RENDERER_VERSION
            and summary.get('renderer_sha256') == file_sha256(RENDERER)
            and summary.get('manifest_sha256') == manifest_hash, 'Main manifest/renderer digest mismatch')
    listing = Path(summary['lists']['all'])
    listing = (root/listing).resolve(strict=True)
    config_path = root/'configs/test_all.yaml'
    require(listing.parent == root and file_sha256(listing) == summary['list_sha256']['all']
            and file_sha256(config_path) == summary['config_sha256']['all'],
            'Main list/config digest mismatch')
    config = yaml.safe_load(read_text(config_path))
    require(config.get('nc') == 7 and class_names(config.get('names')) == CLASS_NAMES,
            'Main seven-class order differs')

    canonical = {}
    bindings = {str(p): file_sha256(p) for p in (manifest, summary_path, listing, config_path)}

    def bind(value, digest):
        require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'Missing asset SHA256')
        if value not in canonical:
            path = (root/value).resolve(strict=True)
            require(path.is_file(), f'Missing frozen test input: {path}')
            canonical[value] = str(path)
        name = canonical[value]
        require(name not in bindings or bindings[name] == digest, f'Conflicting input digest: {name}')
        bindings[name] = digest
        return name

    rows, views, clear, outputs = [], defaultdict(set), {}, set()
    for line in read_text(manifest).splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        source, condition, severity = row_key(row)
        view = condition, severity
        require(isinstance(source, str) and source and row['split'] == 'test'
                and type(severity) is int and view in MAIN_VIEWS
                and row['width'] == 1024 and row['height'] == 1024,
                'Invalid main source/view metadata')
        require(view not in views[source], 'Duplicate main source/view')
        views[source].add(view)
        for key, digest in zip(PATH_KEYS, ('source_sha256', 'label_sha256', 'output_sha256', 'label_sha256')):
            row[key] = bind(row[key], row[digest])
        require(row['output_image'] not in outputs, 'Duplicate main output image')
        outputs.add(row['output_image'])
        if condition == 'clear':
            require(row['source_image'] == row['output_image'] and row['source_label'] == row['output_label'],
                    'Main original view differs from its source')
            clear[source] = row
        rows.append(row)
    require(len(views) == SOURCE_COUNT and all(value == set(MAIN_VIEWS) for value in views.values()),
            'Incomplete main source/condition/strength coverage')
    require(len({row['source_image'] for row in clear.values()}) == SOURCE_COUNT,
            'Several main sources refer to the same original path')
    require(all(source_binding(row) == source_binding(clear[row['original_id']]) for row in rows),
            'Main paired source binding differs')
    listed = [(root/line.strip()).resolve(strict=True) if line.strip() not in canonical
              else Path(canonical[line.strip()]) for line in read_text(listing).splitlines() if line.strip()]
    require(len(listed) == len(outputs) and {str(path) for path in listed} == outputs,
            'Main all-list does not select exactly the frozen views')
    return dict(rows=rows, summary=summary, bindings=bindings, manifest=manifest)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-root', type=Path, required=True, help='Frozen v2 main metadata directory used for training')
    parser.add_argument('--stress-root', type=Path, help='Optional independent, reviewed S3 packet')
    parser.add_argument('--baseline', type=Path, help='Formal baseline run best.pt')
    parser.add_argument('--candidate', type=Path, help='Modified run best.pt. Use alone for one ablation or with the matched baseline.')
    parser.add_argument('--output', type=Path, required=True, help='New evaluation output directory')
    parser.add_argument('--device', default='0', help='GPU device index or cpu')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--evaluate', action='store_true', help='Verify payloads and evaluate the explicit checkpoints')
    return parser


def build_plan(args):
    root = args.test_root.resolve()
    stress_root = args.stress_root.resolve() if args.stress_root is not None else None
    output = args.output.resolve()
    weights = {}
    if args.baseline is not None:
        weights['baseline'] = args.baseline.resolve()
    if args.candidate is not None:
        weights['candidate'] = args.candidate.resolve()
    require(weights, 'Provide a baseline or candidate best.pt')
    require(stress_root is None or 'baseline' in weights, 'S3 requires the baseline, with the final candidate when retained')
    require(all(path.name == 'best.pt' for path in weights.values())
            and len(set(weights.values())) == len(weights), 'Use distinct formal best.pt checkpoint paths')
    require(type(args.batch) is int and args.batch > 0, 'Batch must be positive')
    require(args.device == 'cpu' or args.device.isdecimal(), 'Select cpu or one GPU index')
    require(not output.exists(), 'Evaluation output must be a new directory')
    main = load_main_packet(root)
    stress = None
    if stress_root is not None:
        from weather_task_stress_assets import load_stress_packet
        stress = load_stress_packet(stress_root, root, expected_sources=SOURCE_COUNT, verify_payloads=False)
    stress_rows = [] if stress is None else stress['rows']
    rows = main['rows'] + stress_rows
    require(len({row_key(row) for row in rows}) == len(rows), 'Main and stress views overlap')
    require(len({row['output_image'] for row in rows}) == len(rows), 'Evaluation image paths overlap')
    protected = {root, *(p.parent for p in weights.values())}
    if stress_root is not None:
        protected.add(stress_root)
    for row in rows:
        protected.update(Path(row[key]).parent.parent for key in PATH_KEYS)
    require(not any(output.is_relative_to(p) or p.is_relative_to(output) for p in protected),
            'Evaluation output overlaps a frozen packet, data tree or training run')
    return dict(test_root=root, stress_root=stress_root, output=output, weights=weights,
                rows=rows, main=main, stress=stress, batch=args.batch, device=args.device)


def preview(plan):
    checkpoints = {}
    for role, path in plan['weights'].items():
        exists = path.is_file() and (path.parent/'run_state.json').is_file()
        checkpoints[role] = dict(path=str(path), status='present_unverified' if exists else 'missing_checkpoint_or_run_state')
    stress = plan['stress']
    return dict(mode='preview', model_inference=False, test_pixels_decoded=False,
                test_root=str(plan['test_root']), stress_root=str(plan['stress_root']) if stress else None,
                output=str(plan['output']), checkpoints=checkpoints,
                images=dict(main=len(plan['main']['rows']), primary=6*SOURCE_COUNT,
                            stress=0 if stress is None else len(stress['rows'])),
                main_manifest_sha256=plan['main']['summary']['manifest_sha256'],
                stress_manifest_sha256=stress['summary']['manifest_sha256'] if stress else None)


def check_selected_checkpoint(payload, state, path, plan, role):
    require(isinstance(payload, dict), 'Checkpoint is not a formal v2 student EMA')
    protocol = payload.get('protocol', {})
    require(payload.get('version') == 2 and protocol.get('execution_profile') == 'weather_task_v2'
            and protocol.get('test_used') is not True and state.get('test_used') is not True
            and payload.get('teacher_included') is False and payload.get('ema') is not None,
            'Checkpoint is not a formal v2 student EMA')
    require(Path(protocol['output']).resolve() == path.parent and path.name == 'best.pt'
            and Path(protocol['test_root']).resolve() == plan['test_root'], 'Checkpoint run/test path differs')
    config = protocol.get('configuration')
    expected = ('baseline',) if role == 'baseline' else CONFIGURATIONS[1:]
    require(config in expected, f'Invalid student configuration for {role}')
    require(state.get('status') == 'completed' and state.get('budget_completed') is True
            and state.get('completed_epochs') == 300 and state.get('protocol') == protocol
            and state.get('counters', {}).get('successes') == protocol['total_updates'] == 225000
            and state.get('integrity', {}).get('passed') is True,
            'Formal run has not completed its 300-epoch budget and integrity check')
    best = payload.get('selection', {}).get('best')
    step = best.get('step') if isinstance(best, dict) else None
    require(type(step) is int and 0 < step <= protocol['total_updates'] and step % protocol['steps_per_epoch'] == 0
            and best == state.get('selection', {}).get('best')
            and payload.get('counters', {}).get('successes') == step,
            'best.pt does not contain the validation-selected student step')
    require(isinstance(best['weather'], (int, float)) and math.isfinite(best['weather'])
            and 0 <= best['weather'] <= 1, 'Invalid best weather validation AP')
    frozen = payload.get('frozen_inputs', {})
    require(all(frozen.get(name) == digest for name, digest in plan['main']['bindings'].items()),
            'Main asset digests are not the digests frozen with this checkpoint')
    return dict(configuration=config, seed=protocol['seed'], best_step=step, best_epoch=step//protocol['steps_per_epoch'],
                validation_weather_map50_95=best['weather'])


def check_shared_protocol(baseline, candidate):
    keys = set(FIXED) | {'seed', 'common_init_sha256', 'data', 'manifest', 'train_list', 'geometry'}
    require(all(baseline[key] == candidate[key] for key in keys),
            'Baseline and candidate must share the full-task recipe, seed, initialization and data')


def write_evaluation_inputs(output, rows):
    """Write one evaluation-only manifest with its required original-reference rows."""
    manifest = output/'manifest.jsonl'
    listing = output/'views.txt'
    config = output/'evaluation.yaml'
    unused = output/'unused_train_val.txt'
    manifest.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows), encoding='utf-8')
    listing.write_text(''.join(row['output_image']+'\n' for row in rows), encoding='utf-8')
    # The native YOLO schema requires train/val keys even when the loader uses
    # only test. The empty list keeps held-out samples out of both keys.
    unused.touch(exist_ok=False)
    config.write_text(yaml.safe_dump(dict(path=str(output), train=str(unused), val=str(unused),
        test=str(listing), nc=7, names=list(CLASS_NAMES)), allow_unicode=True), encoding='utf-8')
    return manifest, config


def run_validation(model, manifest, config, output, rows, device, batch):
    import numpy as np
    from ultralytics.data.utils import img2label_paths
    from weather_hfc_training import GEOMETRY_SETTINGS, WeatherHFCValidator
    from weather_validation_groups import ConditionWeatherValidator, STAT_KEYS, group_detection_statistics

    labels = img2label_paths([row['output_image'] for row in rows])
    require(all(Path(native).resolve() == Path(row['output_label']) for native, row in zip(labels, rows)),
            'Native loader label paths differ from the frozen manifest')

    class TestValidator(ConditionWeatherValidator):
        def build_dataset(self, img_path, mode='val', batch=None):
            require(not self.training and self.args.split == 'test', 'Evaluation must use the test-only loader')
            return WeatherHFCValidator.build_dataset(self, img_path, mode, batch)

        def init_metrics(self, evaluation_model):
            super().init_metrics(evaluation_model)
            self.view_counts = Counter()
            self.stat_views = []

        def update_metrics(self, preds, data):
            require(len(preds) == len(data['original_id']) == len(data['condition']) == len(data['severity']),
                    'Invalid per-image test metadata')
            keys = list(zip(data['original_id'], data['condition'], data['severity']))
            batch_index = data['batch_idx'].reshape(-1)
            self.stat_views.extend(key for i, (key, pred) in enumerate(zip(keys, preds))
                                   if len(pred) or bool((batch_index == i).any()))
            self.view_counts.update(keys)
            super().update_metrics(preds, data)

        def get_stats(self):
            require(self.view_counts == Counter(map(row_key, rows)), 'Evaluated source/view coverage differs')
            require(len(self.stat_views) == len(self._condition_stats_labels), 'Test statistics are not view-aligned')
            overall = super().get_stats()
            self.stratified = {}
            for group, levels in (('main', (0,1,2)), ('s1', (1,)), ('s2', (2,)), ('s3', (3,))):
                indices = [i for i, (_, _, level) in enumerate(self.stat_views) if level in levels]
                counts = Counter(condition for _, condition, level in self.view_counts if level in levels)
                if not counts:
                    continue
                values = group_detection_statistics(
                    {key: [self.stats[key][i] for i in indices] for key in STAT_KEYS},
                    [self.stat_views[i][1] for i in indices], counts, self.names)
                self.stratified[group] = {name: result for name, result in values.items() if result['images']}
            return overall

        def print_results(self):
            from ultralytics.utils import LOGGER
            for scope in ('main', 's3'):
                pooled = self.stratified.get(scope, {}).get('degraded')
                if pooled:
                    LOGGER.info('%s pooled weather AP50:95 (%d): %.6f', scope, pooled['images'],
                                pooled['metrics']['metrics/mAP50-95(B)'])

    args = dict(data=str(config), split='test', imgsz=640, batch=batch, workers=0, device=device,
                half=False, conf=.001, max_det=300, rect=False, cache=False, augment=False,
                multi_scale=False, plots=False, save_json=False, save_txt=False, save_hybrid=False,
                **dict.fromkeys(GEOMETRY_SETTINGS, 0.))
    validator = TestValidator(manifest=manifest,args=args,save_dir=output)
    validator(model=model.float().eval().requires_grad_(False))
    require(all(np.isfinite(list(group['metrics'].values())).all() for groups in validator.stratified.values()
                for group in groups.values()), 'Evaluation produced nonfinite metrics')
    return validator.stratified


def evaluate(plan):
    import torch
    from weather_online_training import atomic_json
    from weather_task_assets import _hash_inventory
    from weather_task_training import _model_metadata

    states, checkpoints, models, protocols = {}, {}, {}, {}
    # Gate the entire frozen pair before reading the held-out payloads.
    for role, path in plan['weights'].items():
        run_state = path.parent/'run_state.json'
        states[role] = read_json(run_state)
        digest = file_sha256(path)
        payload = torch.load(path, map_location='cpu', weights_only=False)
        checkpoints[role] = check_selected_checkpoint(payload, states[role], path, plan, role)
        model = payload['ema']
        require(class_names(model.names) == CLASS_NAMES
                and _model_metadata(model) == payload.get('ema_metadata'), 'Student EMA architecture/class metadata differs')
        require(file_sha256(path) == digest, 'Checkpoint changed while loading')
        checkpoints[role].update(path=str(path), sha256=digest, model_source='validation-selected EMA')
        protocols[role] = payload['protocol']
        models[role] = model
        del payload
    if {'baseline','candidate'} <= protocols.keys():
        check_shared_protocol(protocols['baseline'], protocols['candidate'])
    _hash_inventory([Path(name) for name in plan['main']['bindings']],
                    {Path(name): digest for name, digest in plan['main']['bindings'].items()})
    if plan['stress'] is not None:
        from weather_task_stress_assets import load_stress_packet
        fresh = load_stress_packet(plan['stress_root'], plan['test_root'],
                                   expected_sources=SOURCE_COUNT, verify_payloads=True)
        require(fresh['summary'] == plan['stress']['summary'] and fresh['rows'] == plan['stress']['rows'],
                'Stress packet changed after preview')
    output = plan['output']
    output.mkdir(parents=True, exist_ok=False)
    manifest, config = write_evaluation_inputs(output,plan['rows'])
    record = {**preview(plan), 'mode':'evaluate', 'status':'starting', 'checkpoints':checkpoints,
              'precision':'fp32', 'score_floor':.001, 'max_detections':300, 'selection_uses_test':False}
    record_path = output/'evaluation.json'
    atomic_json(record_path, record)
    try:
        record['model_inference'] = True
        record['test_pixels_decoded'] = True
        record['results'] = {}
        for role in tuple(models):
            model = models.pop(role)
            try:
                record['results'][role] = run_validation(
                    model, manifest, config, output/role, plan['rows'], plan['device'], plan['batch'])
            finally:
                model.cpu()
        record['status'] = 'completed'
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        atomic_json(record_path, record)
    return record_path


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
        if not args.evaluate:
            print(json.dumps(preview(plan), ensure_ascii=False, indent=2))
            return 0
        result = evaluate(plan)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
