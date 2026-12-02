# 第四章复杂天气实验：当前入口

当前主线为`weather_task_v2`：统一R18vd ImageNet骨干预训练与七类共同初始化，在混合天气数据上训练300轮。旧`train.py`及`train_formal.py`保留历史实验功能，不用于本轮主消融。新入口是`train_chapter4.py`，默认只检查，不启动训练。

## 本地开始前

在本文件所在目录，用`rtdetr`环境Python执行：

```powershell
python train_chapter4.py --check-only
```

只有需要正式训练时执行：

```powershell
python train_chapter4.py --train
```

默认配置为`configs/chapter4/weather_task_baseline.local.yaml`，即seed0基础模型。训练日志路径由配置的`log`字段给出。本地配置与真实权重不进入Git；生成命令见下文。

异常退出后，用原配置恢复同一目录的安全检查点：

```powershell
python train_chapter4.py --config configs/chapter4/weather_task_baseline.local.yaml --train --resume D:/Users/86186/ResearchData/SVRDD-weather-task-runs/weather-task-v2-baseline-s0/last.pt
```

不能恢复旧B0适配权重，不能在恢复时更改初始化、数据、batch、学习率日程或教师。中断时的最新内存计数可能高于已保存的安全点，以last内计数为准。

## 消融配置

准备程序生成B/H/F/C/HF/HC/FC/HFC各seed0/1/2，共24份明确配置；seed0另有8份简短别名。一次只运行一组，例如：

```powershell
python train_chapter4.py --config configs/chapter4/weather_task_hfc.s0.local.yaml --train
```

初始阶段先运行基线。C为训练期GT区域蒸馏候选，教师额外成本另报；其热身/ramp和学生增强与其他组的公共政策见[固定实验设计](docs/experiments/weather_task_v2_design_20261201.md)。方法有效性仍由真实消融决定。

## 新机器或服务器准备

将原图与现有天气资产复制到研究数据根目录，保持以下同级目录：

```text
ResearchData/
  SVRDD-official-split/
  SVRDD-weather-online-v2-dev-20261126/
  SVRDD-weather-online-v2-test-r1/
  SVRDD-local-runs/.../weights/best.pt   # 或用--teacher指定原图教师
```

准备命令只写新的初始化/本机配置/派生路径元数据，不修改原图、原标注或旧清单，不训练：

```bash
python prepare_weather_task.py --research-data-root /path/to/ResearchData --output-root /path/to/weather-runs --teacher /path/to/original-B0/best.pt --download-backbone
python train_chapter4.py --check-only
```

已有作者ImageNet文件时，用`--author-weights /path/to/ResNet18_vd_pretrained_from_paddle.pth`代替下载选项。权重SHA会校验。程序生成当前机器路径，不能直接复制Windows绝对路径配置到Linux。

本轮采用ImageNet骨干预训练，不是完整COCO检测器初始化；其他检测器对比须公开各自预训练范围。真实数据、权重和本机配置不通过Git传输。

## 验收与日志的含义

`--smoke-updates 2`只在独立`_smoke`目录执行短步更新与保存/重载，0完整轮次，不产生正式epoch结果，不能写为论文精度。正式训练每轮6000来源、750次成功更新，并对固定4000验证视图评价；300轮总计225000次成功更新。20轮无提升只提示，正式预算不会因此早停；若出现数值错误会安全退出，不自动更改配方继续跑。

最佳权重按合并天气验证mAP50:95选择，原图指标并列报告。测试集不参与选模。完整GT、数据来源、合成机制与道路独立性限制仍需在论文中说明。

## 固定主测试、S3压力测试与计时

S3为独立压力测试。它使用主测试的同1000个来源，每种退化1000个视图，采用已记录的r1强档。[校准记录](docs/experiments/weather_stress_r1_calibration.json)来自训练来源的640尺度定性复核。强低照有个别难辨目标，结果按固定继承标注解释。训练、选模和6000个轻中度视图的主AP沿用原协议。

将`MAIN_TEST_ROOT`和`DEV_MANIFEST`设为当前机器生成的本机配置中`test_root`和`manifest`。`STRESS_ROOT`选择一个与训练数据、主测试无重叠的新目录。在新机器生成时记录NumPy和OpenCV版本。裸命令是只读预览，`--generate`才生成数据。

```bash
python weather_task_stress_assets.py --main-test-root "$MAIN_TEST_ROOT" --dev-manifest "$DEV_MANIFEST" --output "$STRESS_ROOT" --calibration-receipt docs/experiments/weather_stress_r1_calibration.json --generate
```

完成训练并锁定验证选定的配置以后，分别评价主测试各组。单个内部消融可仅传`--candidate`，基线单组仅传`--baseline`。S3仅为基线与最终配置启用。在正式运行前可省略`--evaluate`，预览只核对清单及权重路径。

```bash
python evaluate_chapter4_v2.py --test-root "$MAIN_TEST_ROOT" --stress-root "$STRESS_ROOT" --baseline "$BASELINE_BEST" --candidate "$FINAL_BEST" --output "$EVAL_OUT" --evaluate
```

`evaluation.json`的`results.*.main.degraded`为6000视图主结果，`main.clear/fog/rain/lowlight`为分条件结果，`s1/s2/s3`各自统计对应强度。评价过程中，每组模型每个视图只推理一次。

RT-DETR v2计时加载验证选定的`best.pt` EMA，在验证视图上用640、单图、FP32预热50次、计时200次。计时从GPU已就绪的输入张量到处理后的检测框。省略`--benchmark`只查看固定计时样本数。参数量统计取融合前的七类学生网络。

```bash
python benchmark_chapter4_v2.py --config "$RUN_CONFIG" --checkpoint "$FORMAL_BEST" --output "$LATENCY_JSON" --benchmark
```

这些入口覆盖同章内部八组RT-DETR。外部代表模型仍需按各自框架完成数据与评价适配，并登记具体版本与初始化范围。
