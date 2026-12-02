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
