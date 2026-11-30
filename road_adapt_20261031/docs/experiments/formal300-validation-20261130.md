# 正式300轮基线工程验收记录

2026-11-30。验收对象为`baseline_formal_v1`，基础RT-DETR-R18、B0初始化、在线v2数据、batch8。
本记录区分工程验收与论文正式结果；未启动完整300轮实验，未对正式测试集执行模型推理。

## 本地资产与环境

`train_chapter4.py --check`完成34024个文件的完整摘要检查，约16.16GB，无图像摘要跳过，来源输入未改变。
train/valid/test为6000/1000/1000来源，验证4000视图，测试7000视图；七类顺序、B0摘要及逐参数加载一致。
来源ID及源文件SHA跨split重复为0；这不证明相邻道路场景完全独立。

环境为Windows11、Ryzen7 5800H、16GB、RTX3060 Laptop 6GB，Python3.10.22、
PyTorch2.0.1+cu118、torchvision0.15.2+cu118、timm0.9.12、NumPy1.26.4、OpenCV4.10.0、cuDNN8700。
只读检查阶段没有初始化CUDA或创建训练输出目录。

## 原生GPU及恢复

使用与正式配置相同的300轮/225000成功更新日程，在独立开发输出目录执行私有暂停验收：

1. 用真实EMA模型完整评价4000个验证视图，同时获得FP32损失与AP；原图和合并天气AP与既有B0参照一致。
2. 原生AMP训练成功2步，保存完整last，状态为`paused_development`。
3. 从相同last和冻结配置恢复至成功4步；计数为attempts4/successes4/skips0/errors0。
4. 部分epoch累计量为32个图像呈现；仍为0个完整epoch，CSV不制造完整epoch结果。
5. 两阶段模型参数均有限；20249项冻结输入/源码完整性复核通过。峰值分配显存约3352MiB。

这是短程数值与恢复验收，不能证明300轮收敛、方法增益或H/F/C已经完成正式验收。
正式配置的独立输出目录保持未创建状态，启动后从共同B0重新开始。

## CPU行为与回归

集成回归185项通过；最终新增和修改的launcher/runner检查34项通过（两组存在重叠，不相加）。
覆盖300轮预算、第21轮和后续平台不提前结束、完整epoch损失计量、部分epoch与pending-validation恢复、
最终验证中断、best发布重放、负结果也保存trained best，以及损坏stopper/selection策略的恢复拒绝。

修复并验证了CPU计时误触CUDA、验证副本引用环延迟释放、Windows检查点瞬时替换失败、
log覆盖启动配置以及不可达磁盘根路径循环等问题。PowerShell入口语法检查通过。
Git差异检查允许Windows CRLF（`core.whitespace=cr-at-eol`）。

入口及机器路径说明见[运行说明](chapter4-formal300.md)，数值与数据协议见[正式方案](formal_baseline_v1_design_20261130.md)。
数据、B0、机器路径和开发检查点保留本地，不属于本次Git提交。
