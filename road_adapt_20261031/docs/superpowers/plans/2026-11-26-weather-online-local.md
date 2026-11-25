# Online Weather Local Validation Implementation Plan

> **For agentic workers:** Execute the authorized local validation using test-first implementation, independent protocol review and a whole-change review. User has explicitly authorized implementation and local training after checks; do not pause for a second plan approval.

**Goal:** Build and locally evaluate the proposed controlled-weather baseline without repeating the old unbounded post-peak training.

**Architecture:** Keep original datasets and the old run immutable. Introduce an opt-in deterministic RGB renderer, a source-level rotating online dataset, a fixed validation manifest and a bounded resumable baseline runner. The new bundled protocol is an engineering validation, not a single-factor causal attribution of the old regression.

**Tech Stack:** Existing rtdetr Python environment, NumPy, OpenCV, PyTorch, local Ultralytics RT-DETR.

**Spec:** C:/Users/86186/Documents/Codex/2026-11-17/2026-10-24-ni-sh-outputs/outputs/同方向论文调研与新版天气数据集建议_2026-11-24.md

## Global Constraints

- Work only in this managed worktree and new experiment/data directories. Preserve old source files, weights, manifests and user modifications.
- Original source split is 6000 train, 1000 validation, 1000 test. Do not inspect or tune using test pixels or metrics in this development task.
- One local GPU job at a time; batch starts at 8, AMP with initial scale64; lower batch only on a measured memory failure, with schedule/budget recorded.
- Renderer takes RGB uint8 and returns a new same-shape RGB uint8 image and JSON parameters. Seed is independent of global RNG/worker scheduling.
- Every training epoch has 6000 source presentations: clear3000, fog/rain/lowlight1000 each, mild/medium500 each. Conditions rotate over sources.
- Validation contains 4000 fixed views (clear1000, weather3000). Select by pooled weather mAP50:95 subject to clear AP no more than .005 below re-evaluated original B0.
- Original B0 SHA256=faf76f76820986b8affaa2de9d91c0c7c3a76c105de3814430d87735d1bcd69b. Do not initialize from weather-best.
- No production training until CPU tests, pilot ROI inspection, manifest checks, model-load invariance and a small GPU mechanism smoke pass.
- Maximum main-run successful updates6000. Fixed checks at0/750/1500/2250/3000/4500/6000; finite wall-clock safety cap and nonfinite/skip protection. Save real outcomes including bad checkpoints.
- Default candidate AdamW lr1e-5, cosine decay to1e-6, warmup64 updates, decay1e-4, gradclip.1; freeze all constants before GPU outcomes. New renderer/sampling/LR policy is a bundle; no unique causal cure claim.
- Experimental success and trend thresholds must be recorded in W/EXPERIMENT_PROTOCOL.md before first parameter update. No threshold changes after seeing outcomes.

## Review Focus

1. RGB/BGR swap, in-place image mutation and transformed student metadata inconsistent with actual input.
2. Per-worker schedule divergence, partial-epoch resume replay/skip and validation advancing training RNG.
3. Native detector metric state reused across epochs, pooled AP confused with averaged AP, clear safeguard bypassed.
4. AMP skips counted as updates, warmup horizon changing after resume, inference-only checkpoints called resumable.
5. Original dataset repaired/cached in place, old weights overwritten, source or test leakage into training/selection.

## Task 1: Renderer and pilot (render agent)

Files: weather_online_render.py; checks/test_weather_online_render.py; scripts/prepare_weather_online_pilot.py.

- [ ] Write and run failing tests for RGB contract, deterministic local seeds, shape/dtype, image-copy semantics, invalid settings and conservative exposure behavior.
- [ ] Implement render_weather(image, condition, severity, seed) -> (image, params), RENDERER_VERSION and immutable parameter snapshot.
- [ ] Pass CPU tests and generate 60 train-source originals +540 weather previews with source hashes, labels, full-frame and ROI sheets in W/pilot.
- [ ] Root inspects mild/medium examples and fine cracks before locking parameters. Strong preview is not automatically approved as valid test data.

## Task 2: Online dataset and bounded runner (training agent)

Files: weather_online_training.py; checks/test_weather_online_training.py; scripts/run_weather_online_local.py.

- [ ] Write and run failing tests for exact condition/severity counts, source rotation, RNG/worker independence, resume stream position and checkpoint eligibility.
- [ ] Implement OnlineWeatherDataset on PairedWeatherDataset with set_epoch, BGR/RGB conversion before Format and condition metadata override.
- [ ] Implement runner with actual update accounting, source/code/input freezing, checkpoint and optimizer/EMA/scaler/RNG resume state, validation RNG preservation and finite resource limits.
- [ ] Run CPU tests, report failure/green logs and actual interfaces. Do not launch GPU.

## Task 3: Fixed development data and acceptance protocol (root + independent reviewer)

Files: scripts/prepare_weather_online_validation.py; checks/test_weather_online_validation.py; W/EXPERIMENT_PROTOCOL.md.

- [ ] Test source-first disjoint mapping, 4000 view counts, exact mild/medium500 per weather and copied GT equality.
- [ ] Generate only validation weather views in a new directory, retaining original clear references; write manifest/source/parameter SHA and data.yaml without a test entry.
- [ ] Freeze clear margin .005 and concrete weather/last-versus-best criteria before training; clarify single-seed engineering status and limits.
- [ ] Independent review the combined data/runner/metrics; fix meaningful findings before GPU.

## Task 4: Local empirical validation (root only)

- [ ] Run small GPU smoke with actual B0/data, check batch memory/finite gradients/model and teacher-free baseline topology.
- [ ] Start the bounded6000-update run in a unique directory, preserve starting4k validation and checkpoint trajectory, monitor until complete or a declared safety stop.
- [ ] Interpret actual weather gain, clean preservation and post-peak drift. A saved best/early stop alone does not establish a stabilized training process.
- [ ] If the new recipe fails, stop the run at its cap, inspect evidence and design only one discriminating next test; do not keep appending hyperparameter sweeps.
- [ ] Recheck old artifacts; write Chinese result report with commands, logs, completed budgets and unresolved limitations. Do not claim long-term cure from one short run.
