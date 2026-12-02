"""Preview or measure chapter-four single-image FP32 detection latency on validation views."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import yaml

from evaluate_chapter4_v2 import check_selected_checkpoint, class_names, read_json, read_text, require
from weather_task_assets import CLASS_NAMES, RENDERER, RENDERER_VERSION, file_sha256
from weather_task_launch import load_config


CONDITIONS = ('clear', 'fog', 'rain', 'lowlight')
INPUT_SIZE = 640


def load_validation_slice(config, *, expected_sources=1000, warmup=50, measurements=200):
    manifest, data = (Path(config[key]).resolve(strict=True) for key in ('manifest', 'data'))
    summary_path = manifest.parent/'preparation_summary.json'
    summary = read_json(summary_path)
    manifest_digest = file_sha256(manifest)
    require(summary.get('status')=='completed' and summary.get('manifest_sha256')==manifest_digest
            and summary.get('renderer_version')==RENDERER_VERSION
            and summary.get('renderer_sha256')==file_sha256(RENDERER), 'Development manifest identity changed')
    dataset = yaml.safe_load(read_text(data))
    require('test' not in dataset and dataset['nc']==7 and class_names(dataset['names'])==CLASS_NAMES,
            'Expected a seven-class development-only YAML')
    base = data.parent/dataset['path']
    listing = (base/dataset['val']).resolve(strict=True)
    assets = defaultdict(list)
    identities = defaultdict(set)
    paths = set()
    for line in read_text(manifest).splitlines():
        row = json.loads(line)
        require(row['split'] in ('train','valid'), 'A held-out row entered the development manifest')
        if row['split']!='valid':
            continue
        condition, level = row['condition'], row['severity']
        require(condition in CONDITIONS and level in ((0,) if condition=='clear' else (1,2)),
                'Unexpected validation condition or severity')
        source = row['original_id']
        require(condition not in identities[source], 'Repeated validation condition for source')
        identities[source].add(condition)
        path = (manifest.parent/row['output_image']).resolve(strict=True)
        require(path.is_file() and path not in paths, 'Missing or duplicate validation image')
        paths.add(path)
        digest = row['output_sha256']
        require(isinstance(digest,str) and len(digest)==64, 'Validation asset digest missing')
        assets[condition].append(dict(original_id=source,condition=condition,severity=level,
                                      image=str(path),sha256=digest))
    require(len(identities)==expected_sources and all(group==set(CONDITIONS) for group in identities.values()),
            'Validation coverage differs')
    selected = [(base/line.strip()).resolve() for line in read_text(listing).splitlines() if line.strip()]
    require(len(selected)==len(paths) and set(selected)==paths, 'Validation listing coverage differs')

    used = set()
    def pick(count):
        result = []
        for i, condition in enumerate(CONDITIONS):
            quota = count//len(CONDITIONS)+(i<count%len(CONDITIONS))
            eligible = sorted(assets[condition],key=lambda row:hashlib.sha256(
                f"ch4-latency-v1:{condition}:{row['original_id']}".encode()).digest())
            rows = [row for row in eligible if row['original_id'] not in used][:quota]
            require(len(rows)==quota, 'Not enough distinct validation sources for timing')
            used.update(row['original_id'] for row in rows)
            result.extend(rows)
        return result

    warmup_rows, measured_rows = pick(warmup), pick(measurements)
    bindings = {str(path):file_sha256(path) for path in (data,listing,summary_path)}
    bindings[str(manifest)] = manifest_digest
    bindings.update({row['image']:row['sha256'] for row in warmup_rows+measured_rows})
    return dict(warmup=warmup_rows,measurements=measured_rows,bindings=bindings)


def decode_detections(output):
    import torch
    from ultralytics.utils.ops import xywh2xyxy

    prediction = output[0] if isinstance(output,(list,tuple)) else output
    require(prediction.ndim==3 and prediction.shape[0]==1 and prediction.shape[-1]==11,
            'Expected one image of normalized xywh and seven class scores')
    detection = prediction[0]
    boxes = xywh2xyxy(detection[:,:4]).mul(INPUT_SIZE).clamp(0,INPUT_SIZE)
    scores, classes = detection[:,4:].max(-1)
    indices = scores.argsort(descending=True)
    indices = indices[scores[indices]>=.001][:300]
    return torch.cat((boxes[indices],scores[indices,None],classes[indices,None].to(boxes.dtype)),dim=1)


def measure(config, checkpoint, plan, device_id):
    import cv2
    import numpy as np
    import torch
    from weather_task_training import _model_metadata

    device = torch.device(f'cuda:{device_id}')
    require(torch.cuda.is_available() and torch.cuda.device_count()>int(device_id), 'A visible CUDA device is required')
    file_digest = file_sha256(checkpoint)
    payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
    state = read_json(checkpoint.parent/'run_state.json')
    role = 'baseline' if config['configuration']=='baseline' else 'candidate'
    best = check_selected_checkpoint(payload,state,checkpoint,
        {'test_root':Path(config['test_root']).resolve(),'main':{'bindings':plan['bindings']}},role)
    require(best['configuration']==config['configuration'] and best['seed']==config['seed'],
            'Configuration and checkpoint differ')
    model = payload['ema']
    require(class_names(model.names)==CLASS_NAMES and _model_metadata(model)==payload['ema_metadata']
            and file_sha256(checkpoint)==file_digest,'Invalid or changed checkpoint EMA')
    del payload
    params = sum(parameter.numel() for parameter in model.parameters())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = model.float().to(device).eval().requires_grad_(False).fuse(verbose=False)

    def read_image(row):
        raw = Path(row['image']).read_bytes()
        require(hashlib.sha256(raw).hexdigest()==row['sha256'], 'Validation image changed before timing')
        image = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
        require(image is not None and image.shape==(1024,1024,3), 'Unexpected validation image geometry')
        image = cv2.resize(image,(INPUT_SIZE,INPUT_SIZE),interpolation=cv2.INTER_LINEAR)
        return torch.from_numpy(np.ascontiguousarray(image[:,:,::-1].transpose((2,0,1))))[None].to(
            device=device,dtype=torch.float32).div_(255)

    measured = []
    with torch.inference_mode():
        for row in plan['warmup']:
            decode_detections(model(read_image(row)))
        torch.cuda.synchronize(device)
        for row in plan['measurements']:
            image = read_image(row)
            torch.cuda.synchronize(device)
            start = perf_counter_ns()
            detection = decode_detections(model(image))
            torch.cuda.synchronize(device)
            elapsed = (perf_counter_ns()-start)/1_000_000
            require(torch.isfinite(detection).all().item(), 'Nonfinite detection output during timing')
            measured.append(dict(row,ms=elapsed,detections=int(detection.shape[0])))
    return dict(status='completed',checkpoint=str(checkpoint),checkpoint_sha256=file_digest,
                configuration=best['configuration'],seed=best['seed'],params=params,
                mean_ms=sum(row['ms'] for row in measured)/len(measured),
                gpu=torch.cuda.get_device_name(device),torch=torch.__version__,opencv=cv2.__version__,
                cuda=torch.version.cuda,input_size=INPUT_SIZE,batch=1,precision='fp32',tf32=False,
                input_scope='GPU input tensor through decoded filtered boxes on GPU',
                warmup=plan['warmup'],measurements=measured,test_used=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='0')
    parser.add_argument('--benchmark',action='store_true',help='Explicitly measure a completed-run EMA on CUDA')
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
        require(args.device.isdecimal(), 'Select one CUDA device index')
        require(checkpoint==Path(config['output']).resolve()/'best.pt','Use the configured run best.pt')
        require(not output.exists() and output.suffix=='.json', 'Use a new JSON output path')
        plan = load_validation_slice(config)
        protected = {Path(config[key]).resolve().parent for key in ('manifest','data','common_init')}
        protected.update(Path(row['image']).parent.parent for row in plan['warmup']+plan['measurements'])
        protected.update((Path(config['test_root']).resolve(),checkpoint.parent,Path(__file__).resolve().parent))
        require(not any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected),
                'Benchmark output overlaps a frozen input, code, or run directory')
        if not args.benchmark:
            print(json.dumps(dict(status='preview_only',warmup=len(plan['warmup']),measurements=len(plan['measurements']),
                                  checkpoint_exists=checkpoint.is_file(),test_used=False,pixels_decoded=False)))
            return 0
        value = measure(config,checkpoint,plan,args.device)
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open('x',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        print(output)
    except (KeyError,OSError,TypeError,ValueError,yaml.YAMLError) as error:
        parser.error(str(error))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
