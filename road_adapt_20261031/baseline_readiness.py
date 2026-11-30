"""Read-only readiness for the approved manual baseline; never starts training/CUDA."""
from collections import Counter, defaultdict
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import yaml
from PIL import Image

APPROVED_B0_SHA256 = "faf76f76820986b8affaa2de9d91c0c7c3a76c105de3814430d87735d1bcd69b"
EXPECTED_SOURCE_COUNTS = {"train": 6000, "valid": 1000, "test": 1000}
CONDITIONS = ("fog", "rain", "lowlight")
NAMES = {0:"D00-纵向裂缝",1:"D10-横向裂缝",2:"D20-网状裂缝",3:"D40-坑槽",
         4:"井盖",5:"纵向修补",6:"横向修补"}
FIXED = dict(version=1,profile="baseline_fixed_v1",configuration="baseline",seed=1,
    schedule_seed=20261126,batch=8,workers=0,device="0",imgsz=640,updates=6000,
    lr=1e-5,lrf=.1,eval_updates=[750,1500,2250,3000,4500,6000],minimum_free_gpu_mb=4600)
PATH_FIELDS = ("python","data","manifest","train_list","weights","clear_reference","test_root",
               "output","log","lock_file","protocol_file")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _path(value, base=None):
    _require(isinstance(value,(str,Path)) and bool(str(value)), "Missing path")
    path = Path(value)
    if not path.is_absolute():
        _require(base is not None, "Path must be absolute: "+str(value))
        path = Path(base)/path
    return path.resolve()


def _key(path):
    return str(_path(path)).casefold()


def _check_write_paths(paths,inputs=(),protected_roots=()):
    # Normalize once: real packets contain tens of thousands of input files.
    writes={name:Path(_key(paths[name])) for name in ("output","log","lock_file")}
    input_keys=[Path(_key(path)) for path in inputs]
    roots=[Path(_key(path)) for path in protected_roots]
    _require(len(set(writes.values()))==3,
             "Unsafe write path: run/log/lock paths must be distinct")
    for name in ("log","lock_file"):
        _require(not writes[name].is_relative_to(writes["output"]),
                 "Unsafe write path: "+name+" must stay outside the run output directory")
    for name,path in writes.items():
        for source in input_keys:
            _require(not source.is_relative_to(path),
                     "Unsafe write path: "+name+" would replace or contain a verified input: "+str(source))
        for protected in roots:
            _require(not path.is_relative_to(protected) and not protected.is_relative_to(path),
                     "Unsafe write path: "+name+" overlaps a frozen dataset directory: "+str(protected))


def _hex(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None


def _image_header(path):
    with Image.open(path) as image:
        return *image.size, image.format


class _Scan:
    def __init__(self,full_hash):
        self.full_hash=bool(full_hash)
        self.hashes={}
        self.stats={}
        self.headers={}
        self.labels={}
        self.bytes_hashed=0
        self.image_hashes_skipped=set()

    def track(self,path):
        path=_path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        self.stats.setdefault(path,(path.stat().st_size,path.stat().st_mtime_ns))
        return path

    def digest(self,path,expected=None,force=False,image=False):
        path=self.track(path)
        if expected is not None:
            _require(_hex(expected),"Invalid SHA256 field for "+str(path))
        if image and not self.full_hash and not force:
            self.image_hashes_skipped.add(path)
            return expected
        if path not in self.hashes:
            h=hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda:source.read(1024*1024),b""):
                    h.update(block);self.bytes_hashed+=len(block)
            self.hashes[path]=h.hexdigest()
            if len(self.hashes)%2000==0:
                print("BASELINE_CHECK_PROGRESS "+json.dumps({"hashed_files":len(self.hashes),
                      "bytes_hashed":self.bytes_hashed}),flush=True)
        actual=self.hashes[path]
        if expected is not None:
            _require(actual==expected,"SHA256 mismatch: "+str(path))
        return actual

    def json(self,path):
        self.digest(path,force=True)
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    def header(self,path):
        path=self.track(path)
        if path not in self.headers:
            self.headers[path]=_image_header(path)
        return self.headers[path]

    def label(self,path):
        path=self.track(path)
        if path not in self.labels:
            payload=path.read_bytes()
            for line in payload.decode("utf-8-sig").splitlines():
                if not line.strip():
                    continue
                fields=line.split()
                _require(len(fields)==5,"Malformed YOLO label: "+str(path))
                try:
                    values=[float(value) for value in fields]
                except ValueError as error:
                    raise ValueError("Non-numeric YOLO label: "+str(path)) from error
                _require(all(math.isfinite(v) for v in values),"Nonfinite YOLO target: "+str(path))
                _require(values[0] in NAMES and int(values[0])==values[0]
                         and all(0<=v<=1 for v in values[1:]) and values[3]>0 and values[4]>0,
                         "Invalid normalized YOLO target: "+str(path))
            self.labels[path]=payload
        return self.labels[path]

    def unchanged(self):
        for path,before in self.stats.items():
            now=path.stat()
            _require(before==(now.st_size,now.st_mtime_ns),"Input changed during check: "+str(path))


def _read_yaml(path,scan):
    scan.digest(path,force=True)
    data=yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    _require(isinstance(data,dict),"Expected YAML mapping: "+str(path))
    _require(data.get("nc")==7,"Dataset must have nc=7")
    names=data.get("names")
    names=dict(enumerate(names)) if isinstance(names,list) else names
    _require(names==NAMES,"Dataset seven-class names/order mismatch")
    return data


def _yaml_list_path(value,data,yaml_path):
    _require(isinstance(value,str),"Dataset entries must be fixed text lists")
    root=_path(data.get("path",str(Path(yaml_path).parent)),Path(yaml_path).parent)
    path=_path(value,root)
    _require(path.suffix.lower()==".txt","Dataset entry must be a fixed .txt list")
    return path


def _list(path,expected,scan):
    scan.digest(path,force=True)
    items=[_key(_path(line.strip(),Path(path).parent)) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    _require(len(items)==len(set(items)),"Duplicate image in fixed list: "+str(path))
    wanted={_key(value) for value in expected}
    _require(len(items)==len(wanted) and set(items)==wanted,"List/manifest view mismatch: "+str(path))
    return items


def _manifest(path,scan):
    scan.digest(path,force=True)
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    _require(all(isinstance(r,dict) for r in rows),"Manifest rows must be objects")
    required={"original_id","split","condition","severity","source_image","source_label","output_image",
              "output_label","source_sha256","output_sha256","label_sha256","width","height"}
    for row in rows:
        _require(not(required-row.keys()),"Missing manifest fields: "+str(required-row.keys()))
        for key in ("source_image","source_label","output_image","output_label"):
            row[key]=str(_path(row[key],Path(path).parent))
        _require(isinstance(row["original_id"],str) and bool(row["original_id"]),"Invalid source identity")
        _require(type(row["severity"]) is int,"Severity must be an integer")
    return rows


def _check_rows(rows,splits,version,scan):
    outputs=set();groups=defaultdict(list)
    for row in rows:
        _require(row["split"] in splits,"Unexpected manifest split")
        output=_key(row["output_image"])
        _require(output not in outputs,"Duplicate output_image")
        outputs.add(output)
        groups[(row["split"],row["original_id"])].append(row)
    by_split=defaultdict(list);identities={};source_hashes={}
    for split in splits:
        identities[split]=set();source_hashes[split]=set()
    for (split,identity),views in groups.items():
        clear=[r for r in views if r["condition"]=="clear" and r["severity"]==0]
        _require(len(clear)==1,"Each source needs exactly one clear reference")
        clear=clear[0]
        identities[split].add(identity);source_hashes[split].add(clear["source_sha256"])
        keys=[(r["condition"],r["severity"]) for r in views]
        _require(len(keys)==len(set(keys)),"Duplicate condition/severity source view")
        if split=="train":
            expected={("clear",0)}
        elif split=="valid":
            expected={("clear",0)}|{(c,next((r["severity"] for r in views if r["condition"]==c),-1)) for c in CONDITIONS}
            _require(all(level in (1,2) for c,level in expected if c!="clear"),"Validation has invalid severity")
        else:
            expected={("clear",0)}|{(c,level) for c in CONDITIONS for level in (1,2)}
        _require(set(keys)==expected and len(views)==len(expected),"Per-source view composition mismatch")
        _require(_key(clear["output_image"])==_key(clear["source_image"])
                 and _key(clear["output_label"])==_key(clear["source_label"]),"Clear reference must use unchanged source paths")
        source_image=Path(clear["source_image"]);source_label=Path(clear["source_label"])
        _require(source_image.stem==identity and source_label.stem==identity,"Source filename/identity mismatch")
        _require(source_image.parent.name=="images" and source_image.parent.parent.name==split
                 and source_label.parent.name=="labels" and source_label.parent.parent.name==split,
                 "Source path is outside its claimed official split")
        for row in views:
            for field in ("source_image","source_label","source_sha256","label_sha256","width","height"):
                _require(row[field]==clear[field],"Weather/clear same-source reference mismatch: "+field)
            _require(row["width"]==1024 and row["height"]==1024,"SVRDD source geometry must be1024x1024")
            weather=row["condition"]!="clear"
            if weather:
                _require(row.get("renderer_version")==version,"Weather renderer version mismatch")
                _require(Path(row["output_image"]).suffix.lower()==".png","Weather output must use lossless PNG")
            elif "renderer_version" in row:
                _require(row["renderer_version"]==version,"Clear renderer metadata mismatch")
            scan.digest(row["source_image"],row["source_sha256"],image=True)
            scan.digest(row["output_image"],row["output_sha256"],image=True)
            scan.digest(row["source_label"],row["label_sha256"],force=True)
            scan.digest(row["output_label"],row["label_sha256"],force=True)
            _require(scan.label(row["source_label"])==scan.label(row["output_label"]),"GT label bytes changed")
            for name in ("source_image","output_image"):
                width,height,fmt=scan.header(row[name])
                _require((width,height)==(1024,1024),"Actual image header geometry mismatch")
                if name=="output_image" and weather:
                    _require(fmt=="PNG","Weather header is not PNG")
            by_split[split].append(row)
    for split in splits:
        _require(len(identities[split])==EXPECTED_SOURCE_COUNTS[split],"Wrong original source count: "+split)
    for i,left in enumerate(splits):
        for right in splits[i+1:]:
            _require(not(identities[left]&identities[right]),"Source IDs cross splits")
            _require(not(source_hashes[left]&source_hashes[right]),"Source SHA256 crosses splits")
    return by_split,identities,source_hashes


def _renderer(code_root,scan):
    path=Path(code_root)/"weather_online_render.py"
    digest=scan.digest(path,force=True)
    tree=ast.parse(path.read_text(encoding="utf-8-sig"))
    values=[node.value.value for node in tree.body if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=="RENDERER_VERSION" for t in node.targets)
            and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str)]
    _require(len(values)==1,"Cannot establish renderer version from source")
    return values[0],digest


def _summary(root,manifest,version,renderer_sha,scan,test=False):
    value=scan.json(Path(root)/"preparation_summary.json")
    _require(value.get("status")=="completed","Dataset preparation is incomplete")
    _require(value.get("manifest_sha256")==scan.digest(manifest,force=True),"Preparation manifest hash mismatch")
    _require(value.get("renderer_version")==version and value.get("renderer_sha256")==renderer_sha,
             "Preparation renderer identity mismatch")
    if test:
        _require(value.get("model_metrics_evaluated") is False,"Test must have no model metric evaluation")
        _require(value.get("source_bytes_unchanged") is True,"Test source byte preservation was not completed")
    else:
        _require(value.get("original_source_bytes_unchanged") is True,"Development source byte audit incomplete")
    return value


def _probe_environment(executable,code_root,weights):
    script = r'''
import importlib.metadata as md,json,sys,torch,torchvision,timm,numpy,cv2
from pathlib import Path
torch.set_num_threads(2)
sys.path.insert(0,sys.argv[1])
from weather_hfc_training import WeatherHFCTrainer,WeatherHFCModel
source=WeatherHFCTrainer._load_local_model(sys.argv[2]).cpu().float().eval()
model=WeatherHFCModel(str(Path(sys.argv[1])/"ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml"),nc=7,verbose=False)
model.load(source,verbose=False)
same=set(source.state_dict())==set(model.state_dict()) and all(torch.equal(v,model.state_dict()[k]) for k,v in source.state_dict().items())
names=source.names
names=dict(enumerate(names)) if isinstance(names,list) else names
finite=all(bool(torch.isfinite(v).all()) for v in source.state_dict().values())
versions={}
for name in ("torch","torchvision","timm","numpy","opencv-python","Pillow","PyYAML"):
    try:versions[name]=md.version(name)
    except md.PackageNotFoundError:versions[name]=None
result={"status":"passed" if same and finite and not torch.cuda.is_initialized() else "failed",
 "python":sys.executable,"python_version":sys.version,"distribution_versions":versions,
 "module_versions":{"torch":torch.__version__,"torchvision":torchvision.__version__,"timm":timm.__version__,"numpy":numpy.__version__,"cv2":cv2.__version__},
 "torch_cuda_build":torch.version.cuda,"cudnn_version":torch.backends.cudnn.version(),"cuda_initialized":torch.cuda.is_initialized(),
 "model":{"nc":source.nc,"names":names,"baseline_load_equal":same,"all_finite":finite,
 "weather_hfc":getattr(source,"yaml",{}).get("weather_hfc",{})},
 "scope":"CPU model load/state comparison only; no forward/inference or CUDA context"}
print("BASELINE_ENV_JSON "+json.dumps(result,ensure_ascii=False))
'''
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",PYTHONIOENCODING="utf-8",PYTHONUTF8="1")
    try:
        result=subprocess.run([str(executable),"-c",script,str(code_root),str(weights)],cwd=str(code_root),
                              env=env,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=180)
    except (subprocess.SubprocessError,OSError) as error:
        raise ValueError("CPU environment/model probe failed: "+str(error)) from error
    lines=[line[len("BASELINE_ENV_JSON "):] for line in result.stdout.splitlines() if line.startswith("BASELINE_ENV_JSON ")]
    _require(result.returncode==0 and len(lines)==1,"CPU environment/model probe failed: "+result.stderr[-2000:])
    value=json.loads(lines[0]);names=value["model"]["names"]
    names={int(k):v for k,v in names.items()}
    _require(value["status"]=="passed" and value["cuda_initialized"] is False
             and value["model"]["nc"]==7 and names==NAMES
             and not any(value["model"].get("weather_hfc",{}).values()),"CPU B0 model contract mismatch")
    return value


def _query_gpu(device):
    executable=shutil.which("nvidia-smi")
    if executable is None:
        candidate=Path("C:/Windows/System32/nvidia-smi.exe")
        executable=str(candidate) if candidate.is_file() else None
    if executable is None:
        return {"available":False,"reason":"nvidia-smi not found","cuda_context_initialized":False}
    try:
        result=subprocess.run([executable,"--query-gpu=index,name,driver_version,memory.total,memory.free",
            "--format=csv,noheader,nounits"],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=20)
        _require(result.returncode==0,"nvidia-smi query failed")
        rows=list(csv.reader(result.stdout.splitlines()))
        matches=[r for r in rows if len(r)==5 and r[0].strip()==str(device)]
        _require(len(matches)==1,"Configured GPU not found in nvidia-smi")
        row=matches[0]
        result=subprocess.run([executable],capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=20)
        match=re.search(r"CUDA Version:\s*([0-9.]+)",result.stdout)
        return {"available":True,"index":int(row[0]),"name":row[1].strip(),"driver_version":row[2].strip(),
            "total_mb":int(row[3].strip()),"free_mb":int(row[4].strip()),
            "cuda_version_reported":match.group(1) if match else None,"cuda_context_initialized":False}
    except (ValueError,OSError,subprocess.SubprocessError) as error:
        return {"available":False,"reason":str(error),"cuda_context_initialized":False}


def _check_baseline_inputs(config:dict,code_root:Path,full_hash=True,check_recipe=True):
    """Read-only strict identity check. Low current GPU memory is NOT a bad config."""
    started=time.monotonic()
    _require(isinstance(config,dict),"Config must be a flat object")
    for key,expected in (FIXED.items() if check_recipe else ()):
        value=config.get(key)
        if isinstance(expected,int):
            valid=type(value) is int and value==expected
        elif isinstance(expected,float):
            valid=type(value) in (int,float) and math.isfinite(value) and abs(value-expected)<=1e-14
        else:
            valid=value==expected
        _require(valid,"Fixed baseline config mismatch: "+key)
    paths={key:_path(config.get(key)) for key in PATH_FIELDS}
    root=_path(code_root);scan=_Scan(full_hash)
    for key in ("python","data","manifest","train_list","weights","clear_reference","protocol_file"):
        scan.track(paths[key])
    _check_write_paths(paths,scan.stats,(paths["manifest"].parent,paths["test_root"]))
    model=root/"ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml"
    scan.digest(model,force=True)
    model_yaml=yaml.safe_load(model.read_text(encoding="utf-8-sig"))
    _require(model_yaml.get("nc")==7 and model_yaml.get("weather_hfc")==dict(haar=False,freq=False,consistency=False),
             "Baseline model must have H/F/C disabled")
    scan.digest(paths["weights"],APPROVED_B0_SHA256,force=True)
    version,renderer_sha=_renderer(root,scan)
    dev_summary=_summary(paths["manifest"].parent,paths["manifest"],version,renderer_sha,scan)
    data=_read_yaml(paths["data"],scan)
    _require("test" not in data,"Development data YAML must have no test entry")
    train_list=_yaml_list_path(data["train"],data,paths["data"])
    val_list=_yaml_list_path(data["val"],data,paths["data"])
    _require(_key(train_list)==_key(paths["train_list"]),"CLI/config train list differs from data YAML")
    dev_rows=_manifest(paths["manifest"],scan)
    dev,dev_ids,dev_hashes=_check_rows(dev_rows,("train","valid"),version,scan)
    ntrain,nvalid,ntest=(EXPECTED_SOURCE_COUNTS[k] for k in ("train","valid","test"))
    expected_counts=dict(train_clear=ntrain,valid_clear=nvalid,valid_weather=3*nvalid,validation_total=4*nvalid)
    _require(all(dev_summary.get("counts",{}).get(k)==v for k,v in expected_counts.items()),"Development summary counts mismatch")
    _require(len(dev_rows)==ntrain+4*nvalid,"Development manifest must contain source train+four-view valid")
    _list(train_list,[r["output_image"] for r in dev["train"]],scan)
    _list(val_list,[r["output_image"] for r in dev["valid"]],scan)
    levels=Counter((r["condition"],r["severity"]) for r in dev["valid"] if r["condition"]!="clear")
    _require(levels==Counter({(c,s):nvalid//2 for c in CONDITIONS for s in (1,2)}),"Validation severity not exact half")
    _require(dev_summary.get("severity_counts")=={f"{c}_s{s}":nvalid//2 for c in CONDITIONS for s in (1,2)},"Development summary severity counts mismatch")
    ref=scan.json(paths["clear_reference"])
    expected_ref={"version":1,"source_weights_sha256":APPROVED_B0_SHA256,"renderer_version":version,
                  "manifest_sha256":scan.digest(paths["manifest"],force=True),"val_list_sha256":scan.digest(val_list,force=True)}
    _require(all(ref.get(k)==v for k,v in expected_ref.items()),"Clear-reference identity mismatch")
    reference=ref.get("reference",{})
    _require(reference.get("images")==4*nvalid,"Clear-reference image count mismatch")
    for name,count in [("clear",nvalid),("fog",nvalid),("rain",nvalid),("lowlight",nvalid),("degraded",3*nvalid)]:
        group=reference.get("groups",{}).get(name,{})
        _require(group.get("images")==count,"Clear-reference group image count mismatch")
        for metric in ("metrics/mAP50(B)","metrics/mAP50-95(B)"):
            score=group.get("metrics",{}).get(metric)
            _require(type(score) in (int,float) and math.isfinite(score) and 0<=score<=1,"Clear-reference has invalid metric structure")
    source_run=ref.get("source_run_state",config.get("source_run_state"))
    _require(source_run is not None,"Clear-reference needs absolute source_run_state provenance path")
    source_run=_path(source_run)
    _require(_hex(ref.get("source_run_state_sha256")),"Missing source-run-state SHA256")
    scan.digest(source_run,ref.get("source_run_state_sha256"),force=True)
    state=scan.json(source_run)
    first=state.get("history",[{}])[0]
    _require(first.get("step")==0 and all(first.get(k)==reference.get(k) for k in ("metrics","groups","images")),
             "Clear reference differs from actual source-run U0 record")
    test_manifest=paths["test_root"]/"manifest.jsonl"
    test_summary=_summary(paths["test_root"],test_manifest,version,renderer_sha,scan,test=True)
    _require(test_summary.get("dev_manifest_sha256")==scan.digest(paths["manifest"],force=True),"Test/dev manifest binding mismatch")
    test_rows=_manifest(test_manifest,scan)
    test,test_ids,test_hashes=_check_rows(test_rows,("test",),version,scan)
    _require(len(test_rows)==7*ntest,"Test manifest must have seven views per source")
    counts=test_summary.get("counts",{})
    expected_counts=dict(test_sources=ntest,test_clear=ntest,test_weather=6*ntest,**{c:2*ntest for c in CONDITIONS})
    _require(all(counts.get(k)==v for k,v in expected_counts.items()),"Test summary counts mismatch")
    _require(any(k in counts for k in ("test_all","test_total")) and all(counts[k]==7*ntest for k in ("test_all","test_total") if k in counts),"Test total alias mismatch")
    _require(not(test_ids["test"] & (dev_ids["train"]|dev_ids["valid"])),"Test source IDs leak into development")
    _require(not(test_hashes["test"] & (dev_hashes["train"]|dev_hashes["valid"])),"Test source SHA leaks into development")
    test_levels=Counter((r["condition"],r["severity"]) for r in test_rows if r["condition"]!="clear")
    _require(test_levels==Counter({(c,s):ntest for c in CONDITIONS for s in (1,2)}),"Test severity count mismatch")
    _require(test_summary.get("severity_counts")=={f"{c}_s{s}":ntest for c in CONDITIONS for s in (1,2)},"Test summary severity counts mismatch")
    test_groups={"primary":[r for r in test_rows if r["condition"]!="clear"],
                 "clear":[r for r in test_rows if r["condition"]=="clear"],"all":test_rows}
    test_groups.update({c:[r for r in test_rows if r["condition"]==c] for c in CONDITIONS})
    filenames={"primary":"test_primary_6000.txt","clear":"test_clear_1000.txt","all":"test_all_7000.txt",
               **{c:f"test_{c}_2000.txt" for c in CONDITIONS}}
    for group,rows in test_groups.items():
        file=paths["test_root"]/"configs"/f"test_{group}.yaml"
        value=_read_yaml(file,scan)
        _require(_key(_yaml_list_path(value["train"],value,file))==_key(train_list)
                 and _key(_yaml_list_path(value["val"],value,file))==_key(val_list),"Test YAML changes frozen development lists")
        listing=_yaml_list_path(value["test"],value,file)
        _require(_key(listing)==_key(paths["test_root"]/filenames[group]),"Wrong explicit test list")
        _list(listing,[r["output_image"] for r in rows],scan)
    original_splits={Path(row[key]).parent.parent for row in dev_rows+test_rows
                     for key in ("source_image","source_label")}
    protected_roots=(paths["manifest"].parent,paths["test_root"],*original_splits)
    _check_write_paths(paths,(*scan.stats,*root.rglob("*.py")),protected_roots)
    environment=_probe_environment(paths["python"],root,paths["weights"])
    gpu=_query_gpu(config["device"])
    launch=bool(gpu.get("available") and gpu.get("free_mb",0)>=config["minimum_free_gpu_mb"])
    scan.unchanged()
    return {"configured_ready":True,"launch_now_ready":launch,
        "launch_blockers":[] if launch else ["GPU unavailable or current free memory below4600MB; recheck at manual start"],
        "profile":config["profile"],"recipe_checked":check_recipe,"full_hash":bool(full_hash),"gpu":gpu,"environment":environment,
        "renderer_version":version,"weights_sha256":APPROVED_B0_SHA256,
        "development":{"train_sources":ntrain,"valid_sources":nvalid,"train_clear":len(dev["train"]),
            "validation_views":len(dev["valid"]),"manifest_sha256":scan.digest(paths["manifest"],force=True),
            "train_list_sha256":scan.digest(train_list,force=True),"val_list_sha256":scan.digest(val_list,force=True)},
        "test":{"sources":ntest,"views":len(test_rows),"model_metrics_evaluated":False,
            "manifest_sha256":scan.digest(test_manifest,force=True),"cross_split_ids":0,"cross_split_source_hashes":0},
        "clear_reference":{"identity_matched":True,"source_run_state":str(source_run),"AP_not_used_to_authenticate_data":True},
        "receipt":{"unique_hashed_files":len(scan.hashes),"unique_tracked_files":len(scan.stats),
            "bytes_hashed":scan.bytes_hashed,"image_hashes_skipped":len(scan.image_hashes_skipped),
            "source_inputs_unchanged":True,"elapsed_seconds":time.monotonic()-started},
        "run_created":False,"training_started":False,"cuda_initialized":False,"write_paths_checked":True,
        "test_model_inputs_constructed":False,"model_predictions_executed":False}


def check_baseline_inputs(config:dict,code_root:Path,full_hash=True):
    """Public API: malformed inputs use ValueError; missing files keep their type."""
    try:
        _require(type(full_hash) is bool,"full_hash must be a boolean")
        return _check_baseline_inputs(config,code_root,full_hash)
    except (FileNotFoundError,ValueError):
        raise
    except (KeyError,TypeError,IndexError,OSError,yaml.YAMLError) as error:
        raise ValueError("Invalid baseline input: "+str(error)) from error


def check_baseline_assets(config:dict,code_root:Path,full_hash=True):
    """Verify frozen B0/data/environment for a separately validated training recipe."""
    try:
        _require(type(full_hash) is bool,"full_hash must be a boolean")
        return _check_baseline_inputs(config,code_root,full_hash,check_recipe=False)
    except (FileNotFoundError,ValueError):
        raise
    except (KeyError,TypeError,IndexError,OSError,yaml.YAMLError) as error:
        raise ValueError("Invalid baseline asset input: "+str(error)) from error

