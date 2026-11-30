"""CPU-only contracts; fixtures are private and never use real test/model pixels."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pytest
import yaml

P=Path(__file__).resolve().parents[1]
def subject():
    f=P/"baseline_readiness.py"
    if not f.exists():pytest.fail("baseline input readiness API is not implemented")
    spec=importlib.util.spec_from_file_location("readiness_under_test",f)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False),encoding="utf-8")

@pytest.fixture
def setup(tmp_path,monkeypatch):
    m=subject()
    monkeypatch.setattr(m,"EXPECTED_SOURCE_COUNTS",{"train":2,"valid":2,"test":2})
    monkeypatch.setattr(m,"_image_header",lambda path:(1024,1024,"PNG"))
    monkeypatch.setattr(m,"_probe_environment",lambda *a,**k:{"status":"passed","cuda_initialized":False,
        "python":sys.executable,"module_versions":{"torch":"fixture"},"model":{"nc":7,"names":m.NAMES,"baseline_load_equal":True}})
    monkeypatch.setattr(m,"_query_gpu",lambda *a,**k:{"available":True,"index":0,"free_mb":1200,
        "total_mb":6144,"name":"fixture GPU","cuda_version_reported":"fixture"})
    code=tmp_path/"code";code.mkdir()
    (code/"weather_online_render.py").write_text("RENDERER_VERSION = 'fixture-r1'\n")
    model=code/"ultralytics/cfg/models/rt-detr/weather-hfc/baseline.yaml"
    model.parent.mkdir(parents=True)
    model.write_text(yaml.safe_dump({"nc":7,"weather_hfc":{"haar":False,"freq":False,"consistency":False}}))
    weights=tmp_path/"b0.pt";weights.write_bytes(b"approved-private-fixture")
    monkeypatch.setattr(m,"APPROVED_B0_SHA256",sha(weights))
    dev=tmp_path/"dev";dev.mkdir()
    test=tmp_path/"test";test.mkdir()
    originals=tmp_path/"original"
    rows=[]
    def clear(split,index):
        identity=f"{split}_{index}"
        image=originals/split/"images"/(identity+".png")
        label=originals/split/"labels"/(identity+".txt")
        image.parent.mkdir(parents=True,exist_ok=True);label.parent.mkdir(parents=True,exist_ok=True)
        image.write_bytes(("private-image-"+identity).encode())
        label.write_bytes(b"0 .5 .5 .2 .2\r\n" if index==0 else b"")
        return dict(original_id=identity,split=split,condition="clear",severity=0,source_image=str(image),
            source_label=str(label),output_image=str(image),output_label=str(label),width=1024,height=1024,
            source_sha256=sha(image),output_sha256=sha(image),label_sha256=sha(label),seed=0,parameters={})
    def weather(row,condition,level,dest):
        image=dest/"images"/f"{row['original_id']}__{condition}_s{level}.png"
        label=dest/"labels"/(image.stem+".txt")
        image.parent.mkdir(exist_ok=True);label.parent.mkdir(exist_ok=True)
        image.write_bytes(image.stem.encode());label.write_bytes(Path(row["source_label"]).read_bytes())
        return {**row,"condition":condition,"severity":level,"output_image":str(image),"output_label":str(label),
            "output_sha256":sha(image),"renderer_version":"fixture-r1"}
    train=[clear("train",i) for i in range(2)]
    valid=[clear("valid",i) for i in range(2)]
    generated=[weather(row,c,1+i,dev) for i,row in enumerate(valid) for c in m.CONDITIONS]
    rows=train+valid+generated
    manifest=dev/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
    train_list=dev/"train_sources.txt";train_list.write_text("".join(r["output_image"]+"\n" for r in train))
    val_list=dev/"val_selection.txt";val_list.write_text("".join(r["output_image"]+"\n" for r in valid+generated))
    data=dev/"dataset.yaml"
    data.write_text(yaml.safe_dump(dict(path=str(dev),train=str(train_list),val=str(val_list),nc=7,names=m.NAMES),allow_unicode=True),encoding="utf-8")
    write_json(dev/"preparation_summary.json",dict(status="completed",renderer_version="fixture-r1",
        renderer_sha256=sha(code/"weather_online_render.py"),manifest_sha256=sha(manifest),
        original_source_bytes_unchanged=True,
        counts=dict(train_clear=2,valid_clear=2,valid_weather=6,validation_total=8),
        severity_counts={f"{c}_s{s}":1 for c in m.CONDITIONS for s in (1,2)}))
    test_clear=[clear("test",i) for i in range(2)]
    test_weather=[weather(row,c,level,test) for row in test_clear for c in m.CONDITIONS for level in (1,2)]
    test_rows=test_clear+test_weather
    test_manifest=test/"manifest.jsonl";test_manifest.write_text("".join(json.dumps(r)+"\n" for r in test_rows))
    test_configs=test/"configs";test_configs.mkdir()
    groups={"primary":("test_primary_6000.txt",test_weather),"clear":("test_clear_1000.txt",test_clear),
        "all":("test_all_7000.txt",test_rows)}
    groups.update({c:(f"test_{c}_2000.txt",[r for r in test_weather if r["condition"]==c]) for c in m.CONDITIONS})
    for group,(filename,selected) in groups.items():
        listing=test/filename;listing.write_text("".join(r["output_image"]+"\n" for r in selected))
        (test_configs/f"test_{group}.yaml").write_text(yaml.safe_dump(dict(path=str(test),train=str(train_list),
            val=str(val_list),test=str(listing),nc=7,names=m.NAMES),allow_unicode=True),encoding="utf-8")
    write_json(test/"preparation_summary.json",dict(status="completed",renderer_version="fixture-r1",
        renderer_sha256=sha(code/"weather_online_render.py"),manifest_sha256=sha(test_manifest),
        dev_manifest_sha256=sha(manifest),source_bytes_unchanged=True,model_metrics_evaluated=False,
        counts=dict(test_sources=2,test_clear=2,test_weather=12,test_all=14,fog=4,rain=4,lowlight=4),
        severity_counts={f"{c}_s{s}":2 for c in m.CONDITIONS for s in (1,2)}))
    metrics={"metrics/mAP50(B)":.7,"metrics/mAP50-95(B)":.5}
    reference=dict(metrics=metrics,images=8,groups={k:{"images":(6 if k=="degraded" else 2),"metrics":metrics}
        for k in ("clear","fog","rain","lowlight","degraded")})
    run_state=tmp_path/"source_run_state.json";write_json(run_state,{"status":"completed","history":[{"step":0,**reference}]})
    clear_reference=tmp_path/"clear_reference.json"
    write_json(clear_reference,dict(version=1,source_weights_sha256=sha(weights),renderer_version="fixture-r1",
        manifest_sha256=sha(manifest),val_list_sha256=sha(val_list),reference=reference,
        source_run_state=str(run_state),source_run_state_sha256=sha(run_state)))
    protocol_file=tmp_path/"protocol.md";protocol_file.write_text("private fixed protocol")
    config=dict(version=1,profile="baseline_fixed_v1",configuration="baseline",python=sys.executable,
        data=str(data),manifest=str(manifest),train_list=str(train_list),weights=str(weights),
        clear_reference=str(clear_reference),test_root=str(test),output=str(tmp_path/"never_create_run"),
        log=str(tmp_path/"never_create_run.log"),lock_file=str(tmp_path/"never_create_run.lock"),
        protocol_file=str(protocol_file),seed=1,schedule_seed=20261126,batch=8,workers=0,device="0",imgsz=640,
        updates=6000,lr=1e-5,lrf=.1,eval_updates=[750,1500,2250,3000,4500,6000],minimum_free_gpu_mb=4600)
    return m,config,code,rows,test_rows

def test_configuration_good_even_if_current_gpu_memory_low(setup):
    m,c,p,rows,_=setup
    result=m.check_baseline_inputs(c,p)
    assert result["configured_ready"] is True and result["launch_now_ready"] is False
    assert result["gpu"]["free_mb"]==1200
    assert not Path(c["output"]).exists() and not Path(c["log"]).exists()
    assert result["full_hash"] is True and result["test"]["model_metrics_evaluated"] is False


def test_asset_check_allows_a_separately_validated_full_epoch_recipe(setup):
    m,c,p,_,_=setup
    c.update(profile='baseline_formal_v1',seed=0,epochs=72,updates=54000)
    result=m.check_baseline_assets(c,p)
    assert result['configured_ready'] is True and result['recipe_checked'] is False
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)


def test_asset_check_still_rejects_corrupted_training_labels(setup):
    m,c,p,rows,_=setup
    c.update(profile='baseline_formal_v1',epochs=72)
    Path(rows[0]['source_label']).write_bytes(b'corrupt label bytes')
    with pytest.raises(ValueError):m.check_baseline_assets(c,p)

@pytest.mark.parametrize("key,value",[("seed",0),("batch",4),("updates",3000),("profile","legacy_hfc"),
    ("configuration","hfc"),("workers",2),("device","cpu"),("eval_updates",[6000])])
def test_fixed_configuration_changes_are_rejected(setup,key,value):
    m,c,p,_,_=setup;c[key]=value
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)

def test_changed_gt_bytes_are_rejected(setup):
    m,c,p,rows,_=setup
    target=Path(next(r["output_label"] for r in rows if r["condition"]=="fog"))
    target.write_bytes(b"0 .5 .5 .1 .1\n")
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)


def test_malformed_yaml_is_reported_as_value_error(setup):
    m,c,p,_,_=setup
    Path(c["data"]).write_text("names: [unterminated\n",encoding="utf-8")
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)


def test_duplicate_validation_source_is_rejected(setup):
    m,c,p,_,_=setup
    listing=Path(c["manifest"]).parent/"val_selection.txt"
    lines=listing.read_text().splitlines();lines[0]=lines[1]
    listing.write_text("\n".join(lines)+"\n")
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)

def test_clear_reference_identity_not_its_ap_controls_readiness(setup):
    m,c,p,_,_=setup
    ref=Path(c["clear_reference"]);value=json.loads(ref.read_text())
    value["renderer_version"]="wrong";write_json(ref,value)
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)

def test_test_source_leakage_is_rejected(setup):
    m,c,p,rows,test_rows=setup
    test_rows[0]["original_id"]=rows[0]["original_id"]
    manifest=Path(c["test_root"])/"manifest.jsonl"
    manifest.write_text("".join(json.dumps(r)+"\n" for r in test_rows))
    summary=manifest.parent/"preparation_summary.json";value=json.loads(summary.read_text())
    value["manifest_sha256"]=sha(manifest);write_json(summary,value)
    with pytest.raises(ValueError):m.check_baseline_inputs(c,p)


@pytest.mark.parametrize("key",["log","lock_file"])
def test_log_and_lock_cannot_create_the_run_directory(setup,key):
    m,c,p,_,_=setup
    c[key]=str(Path(c["output"])/"premature-file.log")
    with pytest.raises(ValueError,match="write path"):
        m.check_baseline_inputs(c,p)


@pytest.mark.parametrize("key",["output","log","lock_file"])
def test_write_paths_cannot_replace_verified_inputs(setup,key):
    m,c,p,_,_=setup
    c[key]=c["weights"]
    before=Path(c["weights"]).read_bytes()
    with pytest.raises(ValueError,match="write path"):
        m.check_baseline_inputs(c,p)
    assert Path(c["weights"]).read_bytes()==before


def test_output_cannot_contain_verified_inputs(setup):
    m,c,p,_,_=setup
    c["output"]=str(Path(c["weights"]).parent)
    with pytest.raises(ValueError,match="write path"):
        m.check_baseline_inputs(c,p)


@pytest.mark.parametrize("root_key",["test_root","manifest"])
@pytest.mark.parametrize("key",["output","log","lock_file"])
def test_write_paths_stay_outside_frozen_dataset_roots(setup,key,root_key):
    m,c,p,_,_=setup
    protected=Path(c[root_key])
    if root_key=="manifest":protected=protected.parent
    c[key]=str(protected/"new-directory"/"new-file")
    with pytest.raises(ValueError,match="write path"):
        m.check_baseline_inputs(c,p)


@pytest.mark.parametrize("key",["output","log","lock_file"])
def test_write_paths_stay_outside_official_source_splits(setup,key):
    m,c,p,rows,_=setup
    split=Path(rows[0]["source_image"]).parent.parent
    c[key]=str(split/"new-output")
    with pytest.raises(ValueError,match="write path"):
        m.check_baseline_inputs(c,p)

