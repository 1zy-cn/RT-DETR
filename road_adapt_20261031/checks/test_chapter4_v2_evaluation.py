import json
from pathlib import Path

import pytest
import yaml

import evaluate_chapter4_v2 as evaluation
from weather_task_assets import CLASS_NAMES, RENDERER, RENDERER_VERSION, file_sha256


@pytest.fixture
def frozen_main(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, 'SOURCE_COUNT', 2)
    root = tmp_path/'main_packet'
    (root/'configs').mkdir(parents=True)
    rows = []
    for source_id in ('source_1', 'source_2'):
        source_dir = tmp_path/'original'
        (source_dir/'images').mkdir(parents=True, exist_ok=True)
        (source_dir/'labels').mkdir(exist_ok=True)
        src = source_dir/'images'/f'{source_id}.png'
        label = source_dir/'labels'/f'{source_id}.txt'
        src.write_text(source_id)
        label.write_text('0 0.5 0.5 0.2 0.2\n')
        for condition, severity in evaluation.MAIN_VIEWS:
            image, target = src, label
            if severity:
                (root/'images').mkdir(exist_ok=True)
                (root/'labels').mkdir(exist_ok=True)
                stem = f'{source_id}_{condition}_{severity}'
                image = root/'images'/f'{stem}.png'
                target = root/'labels'/f'{stem}.txt'
                image.write_text(stem)
                target.write_bytes(label.read_bytes())
            rows.append(dict(split='test', original_id=source_id, condition=condition, severity=severity,
                             source_image=str(src), source_label=str(label), output_image=str(image),
                             output_label=str(target), source_sha256=file_sha256(src),
                             label_sha256=file_sha256(label), output_sha256=file_sha256(image),
                             width=1024, height=1024))
    manifest = root/'manifest.jsonl'
    listing = root/'all.txt'
    config = root/'configs/test_all.yaml'
    listing.write_text(''.join(r['output_image']+'\n' for r in rows), encoding='utf-8')
    config.write_text(yaml.safe_dump(dict(path=str(root), train=str(listing), val=str(listing),
                                        test=str(listing), nc=7, names=list(CLASS_NAMES))), encoding='utf-8')

    def write_main():
        manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
        summary = dict(status='completed', no_severe=True, manifest_sha256=file_sha256(manifest),
                       renderer_version=RENDERER_VERSION, renderer_sha256=file_sha256(RENDERER),
                       lists={'all':str(listing)}, list_sha256={'all':file_sha256(listing)},
                       config_sha256={'all':file_sha256(config)})
        (root/'preparation_summary.json').write_text(json.dumps(summary),encoding='utf-8')

    write_main()
    return root, rows, write_main


def test_preview_main_is_read_only_and_reports_missing_trained_weights(tmp_path, frozen_main, capsys, monkeypatch):
    root, rows, _write_main = frozen_main
    protected = {Path(r[k]) for r in rows for k in evaluation.PATH_KEYS}
    original_open = Path.open

    def no_payload_open(path, *args, **kwargs):
        assert path not in protected, f'Preview read a frozen image or label payload: {path}'
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', no_payload_open)
    output = tmp_path/'results'
    assert evaluation.main(['--test-root',str(root),'--output',str(output),
        '--baseline',str(tmp_path/'baseline/best.pt'),'--candidate',str(tmp_path/'candidate/best.pt')]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt['images']==dict(main=14, primary=12, stress=0)
    assert receipt['mode']=='preview' and receipt['model_inference'] is False
    assert 'missing' in receipt['checkpoints']['baseline']['status']
    assert not output.exists()


def test_baseline_only_preview_for_no_retained_improvement(tmp_path, frozen_main, capsys):
    root, _rows, _write_main = frozen_main
    assert evaluation.main(['--test-root',str(root),'--output',str(tmp_path/'results'),
                            '--baseline',str(tmp_path/'baseline/best.pt')]) == 0
    assert set(json.loads(capsys.readouterr().out)['checkpoints']) == {'baseline'}


def test_single_ablation_preview_does_not_repeat_baseline(tmp_path, frozen_main, capsys):
    root, _rows, _write_main = frozen_main
    args = ['--test-root',str(root),'--output',str(tmp_path/'results'),
            '--candidate',str(tmp_path/'candidate/best.pt')]
    assert evaluation.main(args) == 0
    assert set(json.loads(capsys.readouterr().out)['checkpoints']) == {'candidate'}
    with pytest.raises(ValueError,match='S3 requires the baseline'):
        evaluation.build_plan(evaluation.make_parser().parse_args(
            args+['--stress-root',str(tmp_path/'stress')]))


def test_main_rejects_changed_severity_or_pair_even_if_manifest_is_rehashed(frozen_main):
    root, rows, write_main = frozen_main
    rows[1]['label_sha256'] = 'a'*64
    write_main()
    with pytest.raises(ValueError, match='Conflicting input digest'):
        evaluation.load_main_packet(root)


def test_preview_protects_frozen_dataset_tree(tmp_path, frozen_main):
    root, _rows, _write_main = frozen_main
    args = evaluation.make_parser().parse_args(['--test-root',str(root),'--output',str(root/'new'),
        '--baseline',str(tmp_path/'baseline/best.pt'),'--candidate',str(tmp_path/'candidate/best.pt')])
    with pytest.raises(ValueError, match='overlaps'):
        evaluation.build_plan(args)


def test_best_gate_refuses_smoke_and_rejects_last_step_as_best(tmp_path):
    train_dir = tmp_path/'train'
    test_root = tmp_path/'test'
    checkpoint = train_dir/'best.pt'
    protocol = dict(execution_profile='weather_task_v2', output=str(train_dir), test_root=str(test_root),
                    configuration='baseline', seed=0, epochs=300, steps_per_epoch=750, total_updates=225000)
    best = dict(step=1500, weather=.2)
    state = dict(status='completed',protocol=protocol,budget_completed=True,completed_epochs=300,
                 counters={'successes':225000}, selection={'best':best}, integrity={'passed':True})
    binding={str(test_root/'manifest.jsonl'):'a'*64}
    payload = dict(version=2, protocol=protocol, selection={'best':best}, counters={'successes':1500},
                   frozen_inputs=binding.copy(), ema=object(), teacher_included=False)
    plan = dict(test_root=test_root, main=dict(bindings=binding))
    assert evaluation.check_selected_checkpoint(payload,state,checkpoint,plan,'baseline')['best_step']==1500
    payload['counters']['successes']=225000
    with pytest.raises(ValueError, match='validation-selected'):
        evaluation.check_selected_checkpoint(payload,state,checkpoint,plan,'baseline')
    payload['protocol'] = dict(protocol, execution_profile='weather_task_smoke_v2')
    with pytest.raises(ValueError, match='formal v2'):
        evaluation.check_selected_checkpoint(payload,state,checkpoint,plan,'baseline')


def test_native_synthetic_pass_keeps_s3_out_of_main_metrics(tmp_path, frozen_main):
    import torch
    from PIL import Image

    root, rows, _write_main = frozen_main
    # Actual native decoder/label pipeline on a synthetic fixture. Bright views
    # contain a detectible fixture marker, S3 mock views are black.
    for row in rows:
        Image.new('RGB', (32,32), (200,200,200)).save(row['output_image'])
    for row in [dict(r) for r in rows if r['severity'] == 2]:
        path = Path(row['output_image'])
        label = Path(row['output_label'])
        stress_file = path.with_stem(path.stem+'_stress')
        stress_label = label.with_stem(label.stem+'_stress')
        Image.new('RGB', (32,32)).save(stress_file)
        stress_label.write_bytes(label.read_bytes())
        row.update(severity=3,output_image=str(stress_file),output_label=str(stress_label))
        rows.append(row)
    output = tmp_path/'native'
    output.mkdir()
    manifest, config = evaluation.write_evaluation_inputs(output, rows)

    class FixedModel(torch.nn.Module):
        names = dict(enumerate(CLASS_NAMES))
        stride = torch.tensor([32])

        def __init__(self):
            super().__init__()
            self.actual_images = 0

        def fuse(self, verbose):
            return self

        def forward(self, image, **_kwargs):
            self.actual_images += len(image)
            result = image.new_zeros((len(image),1,11))
            result[:,0,:4] = image.new_tensor([.5,.5,.2,.2])
            result[:,0,4] = image[:,0,0,0]
            return result, ()

    model = FixedModel()
    result = evaluation.run_validation(model, manifest, config, output/'comparison', rows, 'cpu', 4)
    assert model.actual_images == 20
    assert result['main']['degraded']['images'] == 12 and result['main']['clear']['images'] == 2
    assert result['main']['degraded']['metrics']['metrics/mAP50-95(B)'] > .9
    assert result['s2']['degraded']['images'] == result['s3']['degraded']['images'] == 6
    assert result['s3']['degraded']['metrics']['metrics/mAP50-95(B)'] == 0
    assert result['s3']['fog']['images'] == 2 and 'clear' not in result['s3']
