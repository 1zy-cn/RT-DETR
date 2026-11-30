# Formal weather baseline design, 2026-11-30

Status: formal weather-task budget is user-fixed at 300 full epochs. The implementation
uses the numerical/data settings below; CPU and native GPU acceptance are recorded separately.

Prepare and verify only. Do not launch a long experiment. Preserve the frozen seed0/seed1
worktrees, raw data, weather renderer/dev/test data and all previous checkpoints.

The route uses the existing original-image B0 as a fixed pretrained
initialization for full-parameter weather-task training. This does not assert that its
original169-of300 run converged. Its SHA and measured original-image reference are verified.
Random initialization is outside this profile and is not silently substituted.

## Budget and numerical policy

Formal epochs300, local batch8, 6000 distinct source visits/epoch, hence750 updates/epoch
and225000 successful updates when accumulation1. There is no6000/6600/3-hour hidden ceiling.
The old72-epoch proposal is superseded by the user's300-epoch requirement. This is a declared
common training budget, not evidence of convergence. Preserve the qualified renderer/schedule.
AdamW lr1e-5/lrf0.1/warmup64/weight_decay1e-4/clip0.1/AMP scale64 preserve prior locally tested
numerical ingredients. Their300-epoch behavior is an experimental question; these values are
not asserted to be a paper's exact full-model recipe or an optimum.
Learning-rate cosine horizon uses the declared total epochs from the first update.

Default stop_policy=fixed_epochs. Patience20 is a plateau diagnostic, not an early exit.
The formal300-epoch profile does not use early_stopping. An early_stopping implementation, if
retained for separate development studies, must be explicitly labeled and never reported as
completion of this fixed budget. All formal comparison groups use the same declared policy.
Optional session_wall_hours pauses the execution for safe resume, never declares completion;
experiment elapsed time and optimizer/scheduler/RNG/cursor are retained. Default no wall cutoff.

Select pooled-weather AP under the common B0 clear-AP retention constraint. Retain best and last
separately; effects/plateau diagnostics do not establish convergence. No formal test evaluation.
U0 is reference-only. Among eligible trained checkpoints select the highest weather AP even
when below U0, so negative results can still have an auditable trained best. Budget completion
is distinct from the engineering effect assessment.

## Data, validation and complete logs

Use the unchanged6000-source online half-clear/half-weather mild/medium schedule, original
resolution render then640 resize, seed and weather schedule recorded separately. Fixed valid4000.
Every successful committed update contributes to an image-weighted full epoch accumulator;
record total/GIoU/cls/L1/region losses, number of batches/images, LR and attempt/AMP counters.
Write batch JSONL for every update and authoritative results.csv for each completed epoch.

FormalOnlineValidation uses a deepcopy EMA probe, FP32 eval and matching fused inference,
the native ConditionWeatherValidator trainer path, one forward per batch for actual val loss
and AP. Capture unrounded AP, 4000 image coverage and image-weighted loss means. Never mutate
the training model/EMA, BN, gradients or RNG. Eval total (encoder+selected decoder, DN off) and
training total (aux/DN included) differ in definition and must be documented.

## Checkpoint and publication transactions

Use the existing update/AMP/RNG/stream primitives; a separate formal runner controls epochs.
Full last checkpoint every250 successful updates and at validation; partial epoch accumulators
are checkpointed, validated against cursor, and restored. Epoch-complete/pending-validation is
an explicit phase. Unsafe optimizer/cursor/meter partial commits preserve the last safe checkpoint.

Keep best.pt plus selected_checkpoint.pt as identical bytes, full last.pt, periodic snapshots
every6 epochs and final epoch. Replay interrupted best publication from a matching selected/current
safe checkpoint before resuming updates. Reject completed/failed/old-profile checkpoints.
Regenerate epoch CSV from committed history and repair/retain abandoned batch-log tails on resume;
never silently duplicate resumed rows or combine incompatible LR horizons.

Freeze exact input/code/config/reference identities. Fresh-start output/log/lock paths are checked
before any write. Launcher holds an OS lock in the training process, checks free GPU/disk space,
and writes UTF-8 logs. --check is CPU/read-only and creates no training run or CUDA context.

## Sources and scope

- Official RT-DETR v1 optimizer config: https://raw.githubusercontent.com/lyuwenyu/RT-DETR/main/rtdetr_pytorch/configs/rtdetr/include/optimizer.yml
- Official R18 config: https://raw.githubusercontent.com/lyuwenyu/RT-DETR/main/rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_6x_coco.yml
- Native training/resume/results semantics: https://docs.ultralytics.com/modes/train/

Our model is a local Ultralytics fork and the proposed initialization is an in-domain B0, not
the exact official COCO recipe. The300-epoch budget comes from the user; proposed learning
rate settings are not quoted empirical findings. Planning uses the local experimental-design skill for controls,
blocking/source-level replication; it is not an experimental result or a thesis citation.
