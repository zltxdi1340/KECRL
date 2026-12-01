# v3 A/B′/C′ 去上下文同构消融：真实训练与独立CPU审计（2026-11-24）

**两折真实source训练、18个目标Policy的500步适应及独立CPU训练审计全部完成。** 12份source last50、18份target last500均保存，16,015项独立核对通过。本阶段没有闭环成功率或继续门结论，未运行360条环境评估。

依据[科学方案](libero-v3-context-free-abc-plan-2026-11-23.md)、[执行契约](libero-v3-context-free-abc-execution-contract-2026-11-23.md)与本轮明确启动指令，使用原[训练绑定](../configs/libero-v3-context-free-abc-train-binding_v1.json)，1,059项执行依赖及原1,050项科学依赖保持。没有修改代码、协议、超参数或历史绑定。

## 准入、配置与实耗

前次GPU0占用时仅拒绝准入，未创建研究输出。本次[启动前检查](../logs/libero-v3-context-free-abc-launch-20261124-v1/preflight.json)记录GPU0为1 MiB、利用率0%、无活动计算进程；UUID与绑定一致。本次是该研究输出命名空间中的唯一训练执行，没有自动重试。

GPU0 / `cuda:0`、FP32、TF32两项均禁用、确定性算法开启，Torch/interop及OMP/MKL/OpenBLAS线程均为1，`CUBLAS_WORKSPACE_CONFIG=:4096:8`。3个seed为2026112301/02/03；A、B′、C′均为固定v3共享3A读出、1,499,144个可训练参数、268维内部零XYZ接口，现七维masked MSE不变。source B′/C′各50步/seed/fold，target各500步；Adam及B′临时SGD沿原配置。

| 实际训练操作 | 完成数 |
|---|---:|
| source Adam：B′ / C′ | 300 / 300 |
| source数据梯度 | 4,800 |
| 临时Policy SGD / 恒等拉回向量 | 1,200 / 2,400 |
| 生成器VJP / 可训练context参数 | 0 / 0 |
| target Adam / backward | 9,000 / 9,000 |
| source / target Policy前向 | 4,800 / 9,000 |
| 双视角空间读出 | 27,600 |
| 冻结编码调用 / 图像行 | 1,504 / 119,280 |
| 角色缓存 / 窗口项 / HDF5切片 | 18 / 5,964 / 29,820 |
| source last50 / target last500 | 12 / 18 |
| 冻结状态签名检查 | 6,052 |
| probe query前向 / 初态读取 / 物理步 | 0 / 0 / 0 |

主训练进程PID为290029，监督进程计时**1,124.235秒**；核心账本计时1,122.276秒。新CPU审计PID为297345，监督计时**9.141秒**。对应进程树峰值RSS分别为4,045,078,528与1,172,000,768字节，均在冻结预算内。9600次Adam更新完成回执已落盘，未完成预留为0；额外的1200次临时SGD单独计账。

## 独立核对与访问边界

独立CPU进程对全部30份新检查点重新核验SHA、身份、张量schema、Adam步数及动量、零XYZ列与冻结权重。六组三臂source初始完整张量哈希一致，18份target初值均与对应source last50模板完全一致；A对应固定原始初值。全部source/target记录中的冻结状态签名一致，未更新骨干或BN buffer。

每折均先完成其余四个source任务的六份last50，再开放本折probe support；审计独立重建了采样计划及分折顺序。**probe query的数值读取/前向在各自留一折内为0**；该任务在另一折作为source时，其meta_query按协议用于训练反馈，不能混称为独立probe评估。HDF5仅准入五个既定公开字段和`t≥1`因果切片，未读取私有物体真值或初态银行。

CPU审计没有HDF5读取、Policy前向、梯度查询、优化器更新或环境物理步；本次16,015项是产物、初始化与调用谱系核对，并非研究梯度的数值重执行。数学一阶梯度正确性仍由冻结合成测试覆盖。

## 证据与当前结论

- [完整训练元数据](../results/libero-v3-context-free-abc-20261123-v1/train/training.json)、[实际运行配置](../results/libero-v3-context-free-abc-20261123-v1/train/process.json)、[独立审计](../results/libero-v3-context-free-abc-20261123-v1/train/independent-audit.json)、[完成凭证](../results/libero-v3-context-free-abc-20261123-v1/train/completion.json)。
- [监督执行记录](../logs/libero-v3-context-free-abc-training-20261124-v1/pipeline.json)及[证据索引和全部30份检查点引用](evidence/libero-v3-context-free-abc-training-results-2026-11-24.json)。真实检查点存于`checkpoints/libero-v3-context-free-abc-20261123-v1/`，不进入Git。

本阶段证明训练执行和产物满足契约，不能据此判断B′是否改善迁移或消除task1负迁移。没有选择checkpoint，没有生成评估绑定、读取初态或解锁validation task2/6、held-out task5/8/9及资格分区。下一步仍须另行适配/绑定360条完整闭环评估，再按原继续门判定。

v3静态模板、500更新、稳定化5和现MSE保持；不更新活动SPT/Knowledge，不注册Module。代码未改，本轮不重复运行pytest；准备阶段181项测试记录保持，当前新增验证为真实GPU训练、独立CPU审计与最终完整性核对。
