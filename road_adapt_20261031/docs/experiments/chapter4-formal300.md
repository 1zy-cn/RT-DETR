# 第四章300轮正式基线

此入口训练基础RT-DETR-R18天气基线B，七类道路目标，H/F/C关闭。
从固定SVRDD原图B0加载全部兼容参数后进行完整300轮天气训练；原图预训练和此前8轮开发试跑单独记载。

## 配置

使用`configs/chapter4/baseline_formal.example.yaml`复制得到`baseline_formal.local.yaml`，填写目标机器路径。
本地配置、数据集、源图坐标清单与模型权重不上传Git。模板中的数值方案为：

- 每轮6000来源访问，原图3000，雾/雨/低照各1000，每类天气轻中度各半。
- 300轮、batch8、梯度累积1，对应225000次成功更新；学习率日程从第一次更新覆盖全部预算。
- AdamW，LR1e-5，wd1e-4；bias和norm不衰减；64次成功更新线性预热；余弦末端LR1e-6；clip .1。
- AMP训练，EMA .9999/2000次更新；固定4000验证视图，每轮FP32验证，真实记录loss和AP。
- 固定轮数；20轮不改善只记平台提示；没有6000步或3小时的隐式成功退出条件。
- 在原图AP95不低于共同B0参照减.005的训练后检查点中，选退化AP95最高者；U0仅作参照，负结果也能保存best。
- 每250成功步及每轮保存last；每6轮另存快照。初始建议空闲显存4600MB、磁盘40GB。

物理batch改变时，每轮更新数随之改变；需要重新核对学习率日程并记录，不能中途修改配置后接旧checkpoint。
当前入口仅验收B；后续H/F/C正式适配需要同一在线数据及控制器协议的独立验收，不能把旧静态v1成绩混入此表。

## 本地启动

在`road_adapt_20261031`目录：

```powershell
.\Start-Baseline.ps1 -Check
.\Start-Baseline.ps1
```

`Start-Baseline.ps1`现转向`train_chapter4.py`的正式300轮入口。
旧的`baseline_launch.py`和`baseline_local.example.yaml`保留其6000步开发用途，不作为正式训练命令。

中断后使用同一配置与输出目录：

```powershell
.\Start-Baseline.ps1 -Resume 'D:\Users\86186\ResearchData\SVRDD-local-runs\chapter4-baseline-formal300-s0-20261130\last.pt'
```

本机日志：

```powershell
Get-Content 'D:\Users\86186\ResearchData\SVRDD-local-runs\formal_logs\baseline_formal300_s0_20261130.log' -Tail 30 -Wait
```

## 服务器启动

先将模板复制为本机配置，填写Linux绝对路径与实际Python解释器，再执行：

```bash
python train_chapter4.py --config configs/chapter4/baseline_formal.local.yaml --check
python -u train_chapter4.py --config configs/chapter4/baseline_formal.local.yaml
# 中断恢复
python -u train_chapter4.py --config configs/chapter4/baseline_formal.local.yaml --resume /absolute/path/to/the-same-run/last.pt
```

数据不在Git中，Windows清单中的绝对路径也不会因git pull自动变成Linux路径。
服务器须有与渲染版本绑定的dev/test数据和清单、固定B0，以及指向实际B0验证记录的`clear_reference`。
目标机器迁移后应核对manifest与验证清单身份；不能只改YAML外层路径而沿用失配的内部清单或参照摘要。
已有准备工具见`scripts/prepare_weather_online_validation.py`、`prepare_weather_online_test.py`。
`--check`验证完整资产身份、七类顺序、模型加载、来源隔离和写入路径；不训练或评价正式测试集。

## 日志与恢复

输出中`batches.jsonl`记录每次成功更新，`results.csv`记录每个完整epoch的全批次加权训练loss、真实验证loss/AP、LR及计数。
验证总loss采用eval编码器与所选解码层，不含训练时的辅助/去噪监督，不能把两条总loss当作同一定义比较。
`best.pt`为选定EMA候选所在完整检查点，`last.pt`保存优化器、AMP、EMA、RNG、采样游标和部分epoch累计量。
完成仅在全部300轮及最终验证提交后成立；开发暂停、用户中断、数值异常和磁盘错误各有状态，不冒充完成。
恢复要求输入数据、代码、配置与LR总日程相同；旧6000步或不兼容检查点会被拒绝。

## 验证命令

项目的旧`pyproject.toml`面向较早pytest语法，现有环境使用独立检查配置：

```bash
python -m pytest -c checks/pytest.ini checks/test_formal_training_protocol.py checks/test_weather_formal_training.py checks/test_formal_validation.py checks/test_formal_baseline_launch.py
```

运行测试可设置`CUDA_VISIBLE_DEVICES=-1`；Windows如全局pytest临时目录权限异常，使用新的私有`--basetemp`目录。
私有开发暂停只用于工程验收，与论文的正式训练结果分开保管；不会把两步检查写成完整epoch或收敛结论。
