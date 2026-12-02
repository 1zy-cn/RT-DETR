"""Read-only full weather-task asset checks; no tensor or image framework import."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT=Path(__file__).resolve().parent
RENDERER=ROOT/'weather_online_render.py'
RENDERER_VERSION='svrdd-online-rgb-20261126-r1'
SOURCE_COUNTS={'train':6000,'valid':1000,'test':1000}
CLASS_NAMES=('D00-纵向裂缝','D10-横向裂缝','D20-网状裂缝','D40-坑槽','井盖','纵向修补','横向修补')
TEST_GROUPS=('all','primary','clear','fog','rain','lowlight')


def _require(condition,message):
    if not condition:raise ValueError(message)


def file_sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _resolve(value,base):
    path=Path(value)
    return (path if path.is_absolute() else base/path).resolve()


def _read_manifest(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def _inventory(protocol):
    """Return every immutable input and declared digest, without touching pixels."""
    # Paths recur across all weather views and the ordered lists. Resolve and
    # stat each unique input only once here; a new invocation starts fresh.
    canonical={};present=set()
    def resolve(value,base=None):
        path=Path(value)
        if base is not None and not path.is_absolute():path=base/path
        if path not in canonical:
            target=path.resolve()
            canonical[path]=target
            canonical.setdefault(target,target)
        return canonical[path]
    manifest=resolve(protocol['manifest']);data_path=resolve(protocol['data'])
    test=resolve(protocol['test_root']);test_manifest=resolve('manifest.jsonl',test)
    data=yaml.safe_load(data_path.read_text(encoding='utf-8-sig'))
    _require(isinstance(data,dict) and 'test' not in data,'Development YAML must not expose test')
    names=data.get('names')
    names=tuple(names.get(i,names.get(str(i))) for i in range(7)) if isinstance(names,dict) else tuple(names or ())
    _require(data.get('nc')==7 and names==CLASS_NAMES,'Seven-class order differs')
    base=resolve(data.get('path',str(data_path.parent)),data_path.parent)
    train_list=resolve(data['train'],base);val_list=resolve(data['val'],base)
    _require(train_list==resolve(protocol['train_list']),'Actual training list differs from YAML')
    paths={manifest,data_path,test_manifest,train_list,val_list,resolve(protocol['protocol_file'])}
    expected={}
    def add(path,digest=...,base=None):
        path=resolve(path,base)
        if path not in present:
            _require(path.is_file(),'Missing input: '+str(path));present.add(path)
        paths.add(path)
        if digest is not Ellipsis:
            _require(isinstance(digest,str) and len(digest)==64,'Missing SHA256 binding: '+str(path))
            _require(path not in expected or expected[path]==digest,'Conflicting SHA256 bindings: '+str(path))
            expected[path]=digest
        return path
    renderer_digest=file_sha256(RENDERER)
    for folder,mf in ((manifest.parent,manifest),(test,test_manifest)):
        summary_path=add(folder/'preparation_summary.json');summary=_json(summary_path)
        _require(summary.get('status')=='completed' and summary.get('manifest_sha256')==file_sha256(mf),
                 'Incomplete or changed preparation summary: '+str(folder))
        _require(summary.get('renderer_version')==RENDERER_VERSION
                 and summary.get('renderer_sha256')==renderer_digest,'Renderer differs from prepared data')
        _require(not (folder/'failure.json').exists(),'Failed prepared packet')
        expected[mf]=summary['manifest_sha256']
        if folder==test:
            _require(summary.get('no_severe') is True,'Unapproved test severity policy')
            for name,field in (('source_snapshot.json','source_snapshot_sha256'),
                               ('generation_lock.json','generation_lock_sha256')):
                add(folder/name,summary.get(field))
            for field in ('lists','list_sha256','config_sha256'):
                _require(isinstance(summary.get(field),dict) and set(summary[field])==set(TEST_GROUPS),
                         'Incomplete registered test metadata groups: '+field)
            for group in TEST_GROUPS:
                listing=resolve(summary['lists'][group],folder)
                _require(listing.parent==folder,'Test list must stay inside its prepared packet')
                add(listing,summary['list_sha256'][group])
                add(folder/'configs'/f'test_{group}.yaml',summary['config_sha256'][group])
    rows=_read_manifest(manifest);test_rows=_read_manifest(test_manifest)
    _require(all(row.get('split') in ('train','valid') for row in rows),'Development manifest includes test/foreign split')
    _require(all(row.get('split')=='test' for row in test_rows),'Test manifest includes foreign split')
    groups=defaultdict(list);source_paths={};source_hashes={};output_paths=set()
    counts=Counter()
    for row in [*rows,*test_rows]:
        split=row['split'];identity=row['original_id'];condition=row['condition'];severity=row['severity']
        _require(isinstance(identity,str) and identity and condition in ('clear','fog','rain','lowlight'),
                 'Invalid source/condition metadata')
        _require(type(severity) is int and (severity==0 if condition=='clear' else severity in (1,2)),
                 'Unapproved weather strength')
        _require(row.get('width')==1024 and row.get('height')==1024,'Source geometry metadata differs')
        folder=manifest.parent if split!='test' else test
        src=add(row['source_image'],row['source_sha256'],base=folder)
        add(row['source_label'],row['label_sha256'],base=folder)
        image=add(row['output_image'],row['output_sha256'],base=folder)
        add(row['output_label'],row['label_sha256'],base=folder)
        _require(image not in output_paths,'Duplicate output image path');output_paths.add(image)
        key=(split,identity)
        _require(key not in source_paths or source_paths[key]==src,'One source identity maps to multiple images')
        source_paths[key]=src;source_hashes[key]=row['source_sha256']
        groups[key].append((condition,severity));counts[(split,condition,severity)]+=1
    ids={split:{identity for s,identity in groups if s==split} for split in SOURCE_COUNTS}
    for split,n in SOURCE_COUNTS.items():
        _require(len(ids[split])==n,'Source coverage differs: '+split)
    for left,right in (('train','valid'),('train','test'),('valid','test')):
        _require(not ids[left]&ids[right],'Source identity overlap between '+left+' and '+right)
        lhs={v for (s,_),v in source_hashes.items() if s==left}
        rhs={v for (s,_),v in source_hashes.items() if s==right}
        _require(not lhs&rhs,'Original image SHA256 overlap between '+left+' and '+right)
    all_test={('clear',0),*((c,s) for c in ('fog','rain','lowlight') for s in (1,2))}
    for (split,_),views in groups.items():
        _require(len(views)==len(set(views)),'Duplicate source condition combination')
        if split=='train':_require(views==[('clear',0)],'Online train must contain only source references')
        elif split=='test':_require(set(views)==all_test,'Incomplete test source combination coverage')
        else:
            _require(len(views)==4 and ('clear',0) in views
                     and Counter(c for c,_ in views)==Counter(clear=1,fog=1,rain=1,lowlight=1),
                     'Incomplete validation source combination coverage')
    n=SOURCE_COUNTS['valid']
    for c in ('fog','rain','lowlight'):
        _require(counts[('valid',c,1)]==n//2 and counts[('valid',c,2)]==n-n//2,
                 'Validation strength coverage differs')
    for split,lst in (('train',train_list),('valid',val_list)):
        actual=[resolve(line,lst.parent) for line in lst.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        desired=[resolve(row['output_image'],manifest.parent) for row in rows if row['split']==split]
        _require(actual==desired,'Ordered source/view list differs from manifest: '+split)
    init=add(protocol['common_init'],protocol['common_init_sha256']);init_meta=add(init.with_suffix('.json'))
    meta=_json(init_meta)
    _require(meta.get('checkpoint_sha256')==protocol['common_init_sha256'] and meta.get('seed')==protocol['seed']
             and meta.get('profile')=='r18vd-imagenet-v1'
             and meta.get('initialization_scope')=='ImageNet backbone only'
             and meta.get('detector_classes')==7 and meta.get('full_coco_detector') is False
             and meta.get('missing_backbone_keys')==[], 'Common initialization provenance differs')
    if protocol.get('teacher_checkpoint') is not None:
        add(protocol['teacher_checkpoint'],protocol['teacher_sha256'])
    for path in list(paths):add(path)
    return paths,expected,dict(source_counts={s:len(v) for s,v in ids.items()},
        train_source_views=SOURCE_COUNTS['train'],validation_views=4*SOURCE_COUNTS['valid'],
        test_views=7*SOURCE_COUNTS['test'],renderer_version=RENDERER_VERSION,
        pretrained_scope='ImageNet backbone only; shared new seven-class detection parameters',
        test_model_inference=False,test_pixels_decoded=False,selection_uses_test=False)


def _hash_inventory(paths,expected):
    before={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in paths}
    with ThreadPoolExecutor(max_workers=4) as pool:
        actual=dict(zip(paths,pool.map(file_sha256,paths)))
    for path,digest in expected.items():_require(actual[path]==digest,'SHA256 mismatch: '+str(path))
    _require(all(p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==value for p,value in before.items()),
             'Input changed during asset verification')
    return {str(p):digest for p,digest in actual.items()},sum(value[0] for value in before.values())


def check_task_assets(protocol):
    paths,expected,receipt=_inventory(protocol)
    frozen,byte_count=_hash_inventory(paths,expected)
    return dict(receipt,passed=True,files_hashed=len(frozen),bytes_hashed=byte_count,
        common_init_sha256=protocol['common_init_sha256'],teacher_sha256=protocol.get('teacher_sha256'))


def freeze_task_inputs(protocol,config_path):
    paths,expected,_=_inventory(protocol)
    paths.add(Path(config_path).resolve())
    paths.update(ROOT.glob('weather_task_*.py'))
    paths.update((ROOT/'ultralytics').rglob('*.py'))
    paths.update((ROOT/'ultralytics/cfg/models/rt-detr/weather-r18vd').glob('*.yaml'))
    for name in ('weather_online_render.py','weather_online_training.py','weather_hfc_training.py',
                 'formal_validation.py','formal_training_protocol.py','weather_formal_training.py',
                 'weather_validation_groups.py','baseline_launch.py','train_chapter4.py'):
        paths.add(ROOT/name)
    paths.add(ROOT/'ultralytics/cfg/default.yaml')
    _require(all(path.is_file() for path in paths),'Missing frozen source/configuration file')
    return _hash_inventory(paths,expected)[0]


def verify_task_frozen(frozen):
    _require(isinstance(frozen,dict),'Invalid frozen inputs')
    paths=[Path(name) for name in frozen]
    _require(all(p.is_file() for p in paths),'Frozen input is absent')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for path,actual in zip(paths,pool.map(file_sha256,paths)):
            _require(actual==frozen[str(path)],'Frozen input/code changed: '+str(path))
