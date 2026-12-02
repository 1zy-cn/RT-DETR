# Chapter four: full weather-target training, route B

Confirmed by the user on 2026-12-01; implementation preparation completed on 2026-12-02. This version replaces the B0-initialized adaptation recipe as the chapter's main experiment. Preparation and functional smoke do not establish accuracy or convergence.

## Frozen research policy

- Baseline/H/F/C/HF/HC/FC/HFC use the same seven-class RT-DETR-R18vd student initialization policy: the author's ImageNet backbone plus a seed-specific common newly initialized neck/head. This is not full COCO detector pretraining. Seeds0,1,2 are prepared; public source, original SHA and parameter inventories are retained in the initialization manifests.
- SVRDD6000/1000/1000 source split; training each source once per epoch, half original, fog/rain/lowlight each1/6, S1/S2 balanced. Renderer `svrdd-online-rgb-20261126-r1` stays frozen. Validation4000 fixed views; test7000 views (6000 weather) does not select hyperparameters or final factors.
- Shared geometry for all treatments: horizontal flip.5, translation.05, scale.2; no rotation/shear/perspective/vertical flip/HSV/Mosaic/MixUp. The weather is rendered at original resolution before640resize; student/reference/GT share the same geometry. Positive clipped GT is retained.
- Full target budget300epochs=225000 successful optimizer updates at batch8; workers0,640input. AdamW headLR1e-4, backboneLR1e-5; bias/norm no decay, otherweightdecay1e-4. Warmup3750updates(5epochs), cosine to.1 of each group's baseLR, gradientclip.1, AMPscale64, EMA.9999/tau2000. This is the declared full-task starting recipe, not a proven optimum.
- C uses the fixed original-image B0 only as a frozen/eval teacher, with its source training history and extra computation disclosed separately. Direct3x3 GT-region cosine is a candidate distillation objective; its weight is0 for the first10epochs and ramps linearly to.1 during the next10. It adds no inference teacher or GT dependency. Cross-initialization feature semantics and final gain must be tested by C-on/off comparisons.
- Select the trained checkpoint with highest pooled-weather validation mAP50:95, without the old B0-.005 retention gate. Report original-image precision alongside weather results. No epoch0 metric is fabricated, no U0 checkpoint competes with trained candidates. The20epoch plateau is diagnostic; the declared formal budget stays300 unless the user stops or a numerical/runtime failure is detected.
- Save exact safe last every250 successfulupdates and everyepoch; local generatedconfigs retain periodic full snapshots every25epochs to avoid unnecessary disk cost. Best/last/optimizer/scaler/EMA/RNG/sourcecursor/partialloss/frozeninputs survive eligible resume. Changedrecipe or legacy checkpoint is refused. Uncommitted crash-log tails are archived, not counted as saved training.

## Entry points

`prepare_weather_task.py` creates immutable relocated metadata, common initializations and24 local configs. It never trains. `train_chapter4.py` defaults to checks; `--train` explicitly starts one configuration. `--smoke-updates 2` runs an isolated temporary functional test with a real save/reload, zero complete epochs and no formal accuracy results. It cannot be confused with the300epoch run.

Baseline/final methods use matched seeds0/1/2 for repeatability. All8 treatments share data, student update budget, augmentation and selection. Teacher preparation and extra forward cost are not hidden inside student inference parameters. Different detector families disclose their own pretraining and optimization; equal epochs do not make cross-dataset paper AP directly comparable.

## Evidence boundaries

The current controlled fog/rain/lowlight mechanism is not calibrated real weather, nor a guarantee of independent roads. Exact source identity/hash separation does not establish geographic independence. No short functional smoke, finite forward or successful resume proves300epoch accuracy or that HFC must win. Final factor choices use validation and repeat evidence before frozen test evaluation.
