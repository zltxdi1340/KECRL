# LIBERO K1/K5 四臂真实训练与独立CPU审计结果

**真实训练和独立CPU审计完成；尚无闭环成功率或K5收益结论。** 本轮按[训练绑定](../configs/libero-v3-inner-horizon-train-binding_v1.json)执行，未修改[科学与执行契约](libero-v3-inner-horizon-execution-contract-2026-12-02.md)。三颗种子2026120101/02/03，两折probe=task0/task1，四臂A、B1、Ours/B5、C′；固定v3、目标500、稳定化5及原七维MSE。

## 实际完成与复核

| 项目 | 实际数量 |
|---|---:|
| source Adam | 3,600，各学习臂1,200 |
| source数据梯度 | 48,000，B1/B5/C′分别9,600/28,800/9,600 |
| 临时SGD | 28,800，B1/B5分别4,800/24,000 |
| 恒等拉回 | 14,400，生成器VJP为0 |
| target Adam | 12,000，24个Policy各500 |
| source last200 / target last500 | 18 / 24份 |
| 完整检查点独立读取 | 42份 |
| 目标初始化字节对齐 | 24份：6份固定A、18份对应source last200 |
| 更新准入/完成事件 / source遥测 | 31,200 / 3,600条 |
| 独立CPU核对 | 776,212项 |

每个Policy有1,499,144个可训练参数、零上下文生成器参数；同seed四臂初始张量一致且底层存储独立。公共ResNet18参数、BN和静态缓冲通过冻结哈希核对；零XYZ列参数/Adam动量保持不变。source与target批次计划按独立CPU RNG重算。

每折9份source端点完成后才开放该折probe support。probe query的零读取按折内角色定义：任务0/1仅在另一折作为source任务时允许其meta_query反馈；无跨折模型/缓存传递，不把source反馈宣称独立目标评测。训练没有probe query评分或初态访问。

## 运行与成本

GPU0 UUID为`GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`。启动前1MiB显存、0%利用率、无活跃计算进程；实际训练使用cuda:0、FP32、确定性算法、单线程，TF32/AMP关闭。监督器记录训练进程墙钟 **3409.295秒**，独立CPU审计 **13.050秒**；训练与缓存未超过9,000秒上限。

训练仅使用本折其余四source任务的support/query和屏障后probe support，以及冻结公共ResNet18。独立审计不读原HDF5/初态、不执行Policy前向、梯度或优化器更新；它复核检查点、Adam状态、来源、批次、遥测算术和实际账本，不是独立重训。所有产物按新目录持久化，无自动重试。

初态银行读取、物理步、validation(task2/6)、held-out(task5/8/9)、qualification/reserved/final访问均0。没有更新活动SPT/Knowledge、没有注册Module。

## 证据与下一阶段

权重位于`checkpoints/libero-v3-inner-horizon-20261201-v1/`；训练、过程、独立审计和完成凭证位于`results/libero-v3-inner-horizon-20261201-v1/train/`；监督日志位于`logs/libero-v3-inner-horizon-training-20261202-v1/`，启动准入位于同级`libero-v3-inner-horizon-training-preflight-20261202-v1/`。

机器摘要见[训练证据](evidence/libero-v3-inner-horizon-training-results-2026-12-02.json)。本轮未运行闭环；训练loss不能证明K5优于K1或C′。下一阶段另建四臂480条source闭环的评估入口与绑定，引用本轮24份已审计last500，原继续门和全部后续数据封存保持。
