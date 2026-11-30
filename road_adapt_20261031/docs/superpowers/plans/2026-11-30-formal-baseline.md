# Formal Baseline Implementation Plan

> Implementation and CPU review completed. Native acceptance evidence is recorded separately.

**Goal:** Prepare an executable, reviewed full-epoch baseline configuration and complete logs without starting long training.
**Architecture:** Separate formal runner and validation reuse the verified numerical/data primitives; pure protocol state owns epoch accounting and output schemas. Preserve old runner behavior.
**Tech Stack:** Existing rtdetr Python3.10/PyTorch2.0.1+cu118 environment, pytest, YAML/JSON/CSV, native Ultralytics fork.
**Spec:** docs/experiments/formal_baseline_v1_design_20261130.md

## Global Constraints

- Preserve old frozen worktrees/data/checkpoints and user's original dirty files; do not upgrade dependencies.
- Only baseline B is accepted; model factors H/F/C false, classes7, sourceB0 identity fixed.
- User-fixed300 full epochs with fixed budget; with batch8/accumulation1 this is225000 updates. No silent6000-step or3-hour stop, no automatic test evaluation.
- Shared B0 and the documented numerical settings are implemented; local acceptance must precede a formal run.
- --check is read-only/CPU; no long training or publishing this turn.
- Real complete epoch and val loss means; never substitute sampled single-batch loss.

## Interfaces

Config flat fields: version/profile/configuration/initialization/epochs/batch/workers/device/imgsz/seed/
schedule_seed/lr/lrf/warmup_updates/weight_decay/gradient_clip/amp/initial_amp_scale/val_batch/
eval_every_epochs/stop_policy/patience/min_epochs/min_delta/clear_delta/min_weather_gain/
max_weather_drawdown/max_batch_attempts/max_skip_ratio/checkpoint_interval_updates/save_period_epochs/
session_wall_hours/minimum_free_gpu_mb/minimum_free_disk_gb, plus the11 legacy PATH_FIELDS.
Profile baseline_formal_v1, initialization b0, configuration baseline. Positive epochs configurable.

Pure module formal_training_protocol.py:
- validate_formal_config(config:dict)->dict (strict types/units/unknown fields; no filesystem mutation).
- build_formal_protocol(config:dict,renderer_version:str)->dict (steps_per_epoch,total_updates,derivedattempt/skips).
- EpochAccumulator.add(update:dict,batch_images:int), .state_dict(), .from_state_dict(state), .means(), .reset().
  Attributes batches/images; update keys loss/main_losses(4). Means keys total/giou/cls/l1/region.
- FormalStopper.observe(epoch:int,weather:float,eligible:bool)->dict and state_dict/from_state_dict;
  formal300 profile uses fixed_epochs with diagnostic plateau only; early_stopping is not used for that profile.
- write_epoch_results(output:Path,epoch_history:list[dict])->Path: atomic CSV; rows contain epoch,
  step,train(dict five means),train_batches,train_images,validation(full evaluator result),
  counters(dict),lr,elapsed_seconds,selection(dict),stopper(dict). No fabricated U0 train loss.

Validation module formal_validation.py:
- FormalOnlineValidation(data,manifest,device,batch=4).evaluate(model)->dict preserving metrics/groups/images,
  plus validation_losses(five means),validation_batches,validation_loss_images,validation_loss_scope.

Runner weather_formal_training.py:
- run_formal(config:dict,config_path:Path,resume:Path|None=None)->dict; session limits belong to the config;
  no CUDA/model imports before validated config/inputs; controls only formal recipe.
- Expose no-start protocol preview via pure module, not a fake training mode.

The public CLI is train_chapter4.py / formal_baseline_launch.py (--config/--check/--resume),
with shared baseline_readiness.py assets, configs/chapter4/baseline_formal*.yaml,
Start-Baseline.ps1, local path generation and delivery docs.

## Tasks

1. [x] Pure protocol/epoch/stop/CSV tests RED, implement, GREEN; guard dynamic horizons and weighted partial resume.
2. [x] Native validation facade tests RED, implement, GREEN; true loss/AP same forward, no EMA/RNG/BN mutation.
3. [x] Runner controller tests RED, implement, GREEN; safe pauses/resume/best publication and terminal distinctions.
4. [x] Root launcher/readiness tests RED, implement config templates and actual local configuration, GREEN.
5. [x] Integrated compatibility tests; CPU actual model validation mechanics on private or train/valid samples only,
   full actual read-only readiness, independent review, native GPU pause/resume, preserved frozen identities and actual scope.

## Review Focus

- A failure after optimizer but before meter/cursor commit cannot overwrite a safe checkpoint.
- Ctrl+C during final validation/best publication can finalize without additional model updates.
- Resume retains incomplete epoch means and removes/archives uncommitted duplicate JSONL rows.
- Optional wall pause and optional early stop never become budget-completed.
- GPU native output decoding, wrong interpreter, log/lock overlap, missing resources and insufficient disk fail before GPU training.
