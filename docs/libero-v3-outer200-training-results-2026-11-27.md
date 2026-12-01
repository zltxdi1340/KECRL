# v3 outer_200：授权重跑训练与独立审计结果（2026-11-27）

**完整重跑与独立CPU审计通过：12个source last200、18个target last500全部生成，216,451项核对通过。** 本轮只完成训练，没有运行闭环评估或判定继续门。尚不能判断outer200是否改善成功率、减少跨seed方差或优于source50。

用户明确授权“重跑”后，按[恢复契约](libero-v3-outer200-recovery-contract-2026-11-27.md)另建[训练绑定v3](../configs/libero-v3-outer200-train-binding_v3.json)，包含1,155项依赖，完整继承原1,143项执行依赖与1,128项科学闭包。绑定SHA：`c96248b1f9a186d7a7295a5b0e593330fad6e663f0d61654203a3943d8ace76a`。新输出为`results/libero-v3-outer200-20261127-v2/`，模型为同名`checkpoints/`目录；原中止现场、2份旧source模型及所有历史代码/配置/绑定保持，不读取或复用旧检查点。

## 固定配置与执行验证

seed2026112701/02/03；task0/task1双折留一，各折其余4个source任务；三臂A/B′/C′均保持固定v3共享3A/1408宽、1,499,144可训练参数、零XYZ268、冻结公共ResNet18与BN。B′/C′每源模型200次外循环，A无source更新；每个目标500次Adam，原7维masked MSE、采样、学习率、裁剪及继续门全部不变。GPU0 `cuda:0`、FP32、禁TF32/AMP、确定性与Torch/interop/BLAS/OMP单线程，原UUID/空闲门、时间与内存上限不变。

本次只更换监督器和输出路径；新训练器/独立审计器除版本化导入外整模块AST相同。监督器修复/proc枚举竞态，权限/I/O/格式错误、RSS/超时与子进程失败仍停止，不自动重试。156项定向及相关回归、编译、环境和差异检查通过；未跑全量pytest。新的CPU进程用当前审计器重新核对原完整人造2400+9000流程，208,321项通过，明确沿用原人造主流程PID7288，不称作重跑了11,400次合成训练。

初次新增测试有13条把既有PermissionError/RuntimeError误写成ValueError；只修正测试预期，未改准入/预算逻辑。初始失败日志保留，最终156项通过；这些是工程验证，不是LIBERO成绩。

## 实际计数与资源

| 本次完整重跑的已审计工作 | 完成数 |
|---|---:|
| source Adam / B′ / C′ | 2,400 / 1,200 / 1,200 |
| source数据梯度 / 临时SGD / 恒等拉回 | 19,200 / 4,800 / 9,600 |
| target Adam / backward | 各9,000 |
| 训练策略前向 / 空间读出 | 28,200 / 56,400 |
| source last200 / target last500 | 12 / 18 |
| 目标初始化对齐 / 同seed三臂初始组 | 18 / 6 |
| 冻结签名检查 | 24,052 |
| source任务遥测 / 更新遥测 / 额外梯度元组范数 | 9,600 / 2,400 / 19,200 |
| 实际调用追踪 | 40,200条 |
| 特征编码调用 / 图像行 / 窗口 | 1,504 / 119,280 / 5,964 |
| HDF5打开 / 合法切片 | 36 / 29,820 |
| 初态读取 / 物理步 / 封存角色读取 | 全部0 |

监督器记录训练进程1740.137秒，训练内部账本1737.584秒；独立CPU审计9.418秒，两个进程退出码均0。训练进程树RSS峰值4,181,291,008字节（约3.89GiB），审计1,230,057,472字节（约1.15GiB），均低于8GiB。两折缓存峰值分别1,971,966,060和1,940,477,580字节，低于7GiB。没有静默扩时、扩内存、增加更新或改设备。

第一折与第二折均在全部六个source200完成后才开放各自probe support；各折probe query始终拒止，另一折合法source query仅作source训练反馈。每个目标模型只保存last500，不按loss挑选端点；同seed的三臂source起点相同，目标适应批次相同。B′/C′的目标初始化来自各自source last200，A来自固定模板，目标适应起点因source学习而不同。实际访问拒止记录为空，没有触碰初态、环境、私有物体真值或后续分区。

## 独立审计与结论边界

主训练PID66561；新CPU审计PID73154，CUDA隐藏，216,451项核对通过。审计检查30份新模型的SHA、Adam步数、冻结骨干和zeroXYZ状态，逐字节验证18份目标初始化来源；独立生成source200/target500批次计划，并复核完整梯度/恒等拉回/Adam追踪、任务遥测与裁剪标量。审计读取HDF5/初态、策略前向、梯度查询、优化器更新和物理步均0，不声称数值重演了整段训练梯度。

原中止运行最后持久化source528次、目标0次，保持单独记录；不抹去旧开销，不并入本次2,400次已审计source更新或作为可用研究模型。旧记录不完整，不能据此声称两次运行的全部最终资源开销已精确核算。

真实训练完成只说明本轮候选初始化与目标Policy材料齐备。尚无360条完整闭环结果，不判继续门、不与历史seed拼成绩；validation task2/6、held-out task5/8/9、qualification/reserved/final继续封存。无SPT接受、Knowledge更新或Module注册。

下一步是为这18个已审计last500建立版本化评估入口与绑定，再执行task0/task1 × 3seed × 3臂 × 20初态的360条完整闭环。稳定化5、策略动作≤300、总物理步≤109,800及原继续门保持；本次没有建立评估绑定或启动评估。

证据：[监督流水线](../logs/libero-v3-outer200-training-20261127-v2/pipeline.json)、[独立审计](../results/libero-v3-outer200-20261127-v2/train/independent-audit.json)、[完成凭证](../results/libero-v3-outer200-20261127-v2/train/completion.json)、[完整训练元数据与遥测](../results/libero-v3-outer200-20261127-v2/train/training.json)、[156项测试](../logs/libero-v3-outer200-recovery-preparation-20261127-v1/tests.log)、[人造新CPU审计](../logs/libero-v3-outer200-recovery-preparation-20261127-v1/fresh-human-audit.json)、[机器证据索引](evidence/libero-v3-outer200-training-results-2026-11-27.json)、[最后文件完整性](../logs/libero-v3-outer200-recovery-preparation-20261127-v1/final-integrity.json)。
