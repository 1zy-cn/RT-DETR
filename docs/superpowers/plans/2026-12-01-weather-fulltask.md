# Chapter Four Weather Target Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Prepare and verify one reproducible 300-source-epoch weather-target protocol for baseline/H/F/C/HF/HC/FC/HFC, without starting formal training.

**Architecture:** Add a separate `weather_task_v2` profile. Use the author's ImageNet-pretrained R18vd backbone with explicitly shared seven-class initialization, deterministic online weather and paired geometry, a frozen optional original-image teacher, weather-only validation selection and complete recoverable training state. Preserve legacy experiment semantics and saved runs.

**Tech Stack:** Existing Python3.10, PyTorch2.0.1+cu118, native Ultralytics RT-DETR loss/validator, NumPy/OpenCV, YAML, pytest. No upgrades.

**Spec:** User-confirmed route B and `outputs/立意确认后_复杂天气数据与HFC三改进完整审查_2026-12-01.md` in the thesis workspace.

## Global Constraints

- Formal target epochs=300; sources=6000/1000/1000; training50% original, each weather1/6, S1/S2 balanced. Freeze renderer r1 and test assets.
- Local batch8,640 input,workers0; validation4000 fixed views each epoch; test not used for development.
- Student common initialization is author ImageNet R18vd BACKBONE, not COCO detector or SVRDD B0. Shared new seven-class heads per seed; H projections separately deterministic; F identity at initialization.
- Head LR1e-4,backbone scale.1,AdamWwd1e-4,clip.1,AMPscale64,5-source-epoch warmup,cosineend.1,EMA.9999/tau2000. These are declared initial full-task settings, not proven optimal.
- Common geometry fliplr.5,translate.05,scale.2; zero rotation/shear/perspective/HSV/Mosaic/MixUp. Teacher/student/GT receive identical geometry.
- C remains direct GT-region cosine candidate with frozen original B0 teacher; targetweight.1, starts after10sourceepochs,ramp10. No unannounced trainable adapter. Teacher cost separately disclosed; cross-initialization risk retained.
- Production runs require an explicit launch action. Preparation/check-only cannot start training. Functional smoke uses a separate temporary output and cannot create formal epoch results.
- Keep prior run/checkpoints unchanged; watchdog/automatic restart remain disabled. No formal long training in this preparation task.

## Review Focus

1. Author-backbone parity requires operator and BN metadata equality, not just intersecting shapes.
2. C-on/off must yield identical student image/GT for the same source/epoch/seed.
3. Resume must retain optimizer/EMA/scaler/RNG/data cursor/partial loss and reject changing init,geometry,teacher,LR horizon or batch.
4. Small positive GT must not be silently dropped; affine clipping must keep reference/student coordinates aligned.
5. Saved inference student must not include teacher; validation probes must not mutate live model or consume test data.

## Task 1: Verified R18vd initialization and eight model configurations

Owner: r18vd_init_implementation. Files: `road_adapt_20261031/ultralytics/nn/Addmodules/Chapter4R18VD.py`, parser/export, new `weather-r18vd/*.yaml`, `weather_task_initialization.py`, focused tests.

Interfaces: `create_common_initialization(weights_path,output_path,seed,manifest_path=None)->manifest`; `initialize_student(configuration,common_initialization,audit_path=None,teacher=None)->WeatherHFCModel`.

- [x] Add failing tests for vd operators, shared heads, F identity and author-weight backbone parity.
- [x] Implement isolated vd classes, pinned trusted source/weight provenance and shared P7 artifacts.
- [x] Verify 224/640-compatible backbone paths, eight configs and new-layer inventory; retain legacy defaults.

## Task 2: Deterministic paired weather geometry

Owner: paired_weather_data_implementation. Files: new `weather_task_data.py` and focused tests.

Interface: `WeatherTaskDataset(manifest,train_list,imgsz=640,schedule_seed,augment_seed,geometry,load_reference,epoch)`; `set_epoch`, `collate_fn`; optional `img_ref`.

- [x] Add failing tests for source cycles, epoch changes, deterministic C-off/on equality and coordinate markers.
- [x] Implement original-resolution rendering followed by common640resize and shared affine/flip.
- [x] Verify no global RNG pollution, no stale weather cache and nonpositive-only GT filtering.

## Task 3: Strict configuration and opt-in launcher

Owner: weather_task_protocol_implementation. Files: new `weather_task_protocol.py`, `weather_task_launch.py`, eight example YAMLs and pure tests.

Interfaces: `validate_task_config`, `build_task_protocol`; launcher calls `run_weather_task(protocol,config_path,resume=None,smoke_updates=None)` and `check_task_assets(protocol)`.

- [x] Add failing schema/route/seed/teacher/geometry/LR tests and check-only no-training tests.
- [x] Implement v2 protocol, eight templates, explicit `--train`, `--check-only`, bounded isolated `--smoke-updates`, resume and relocatable paths.
- [x] Verify legacy initialization/resume cannot enter the new profile.

## Task 4: Runtime, selection, checkpoint safety and functional acceptance

Owner: root. Files: new `weather_task_training.py`; minimal backward-compatible controller hooks if needed; route dispatcher; focused runtime tests and preparation tools.

- [x] Write failing tests for weather-only best selection, controller/resume state and C schedule/teacher freeze.
- [x] Connect native detection loss, per-group LR, optional teacher and common data to recoverable full-epoch controller.
- [x] Verify all assets without tensor/GPU side effects; freeze configuration,source,init,teacher,renderer and data digests.
- [x] Run full CPU regression and actual positive-C GPU update/full4000-view FP32 validation; never run formal300.
- [ ] Complete public baseline/HFC two-update GPU smoke with actual runtime reconstruction (waiting for user GPU availability).
- [x] Generate seed0/1/2 P7 and24local configs,8aliases, launch commands and method/parameter changes.
- [x] Finalize readiness report with the pending GPU acceptance item and retain verified Git commit/push.
- [x] Independently review, correct findings, verify stopped tasks/processes.

## Rulings

- Use author ImageNet backbone initialization because it can be independently verified without pretending the legacy b model is a full COCO R18vd checkpoint. Detection neck/head remain shared new task parameters. This choice must be explicit in thesis and comparative initialization reporting.
- Conservative shared geometry is .05translation/.2scale rather than legacy .1/.5, to retain small road targets while avoiding the old no-geometry recipe. It is a fixed candidate policy, not an optimized result.
- Keep C's direct feature target and predeclare warmup/ramp rather than silently adding a fourth architectural contribution; C's value still needs matched ablation.
- Generated local configurations keep full periodic snapshots every25epochs; safe last every250updates/everyepoch and selected best remain unchanged.
- Preflight path/existence caching is scoped to one inventory invocation; all34024actual asset SHA reads, bound digests, before/afterstat and fresh alias revalidation remain required. No cross-run cache bypass.
- As of2026-12-02, complete CPU suite612passed/7CUDA-skips; post-performance focused tests35passed and protocol55passed/1file-symlink privilege skip (directory junction protection passed). Public read-only readiness passed all34024hashes. Positive-C GPU update/full4000FP32 validation passed. Public GPU baseline/HFC smoke awaits available GPU memory; do not report it as completed or start formal300 in this task.
