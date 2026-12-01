# v3新seed source复核：真实训练与独立审计结果（2026-11-26）

**本次已实际完成新seed训练：12个source last50与18个target last500全部生成，16,015项新CPU独立核对通过。** 这不是重查旧训练结果。尚未运行360条闭环，没有新成功率或继续门结论；本阶段初态银行读取与物理步均0。

## 配置、准入与真实执行

按[科学冻结](libero-v3-context-free-replication-scientific-freeze-2026-11-26.md)、[执行准备](libero-v3-context-free-replication-execution-preparation-2026-11-26.md)和[执行契约](libero-v3-context-free-replication-execution-contract-2026-11-26.md)，通过[既有训练绑定](../configs/libero-v3-context-free-replication-train-binding_v1.json)单次启动。绑定SHA`456d72f8eee0a0a76bafcbd3809c6059e37a7824e1e814628fe705ca593ded35`、1,086项执行依赖及1,077项科学闭包保持；没有修改代码、科学配置或旧绑定。

启动前GPU0为1 MiB、利用率0%、无活跃计算进程，UUID与冻结值一致；运行入口再次验证准入。实际使用cuda:0、FP32、禁matmul/cudnn TF32、确定性算法、Torch/interop/BLAS/OMP各1线程，CUBLAS工作区`:4096:8`，运行版本按绑定核验。

两折probe仍为task0/1，新seed2026112601/02/03，A/B′/C′严格同构且每个Policy及源生成器均1,499,144可训练参数。固定v3共享3A/1408宽、内部零XYZ、500次目标Adam和现七维masked MSE保持。B′纯共享FOMAML、C′纯共享pooled BC，无context参数或生成器VJP；A没有source元更新。

每折先完成其余四任务的六个B′/C′source last50，再开放该折probe support，随后完成九个target last500；没有提前读取probe support。不同折重新实例化，B′/C′source批次及三臂target批次按新seed配对。两学习臂各6个source模型、每臂各6个目标模型；A另有6个新目标模型，没有用旧A/C′结果代替对照。

## 实际工作与零访问边界

| 主训练实际计数 | 完成值 |
|---|---:|
| source Adam合计（B′ / C′） | 600（300 / 300） |
| source数据梯度 / 临时SGD / 恒等拉回 | 4,800 / 1,200 / 2,400 |
| 生成器VJP / context参数 | 0 / 0 |
| target Policy / 每个适应更新 / 合计 | 18 / 500 / 9,000 |
| source last50 / target last500 | 12 / 18 |
| 持久完成更新记录 / 剩余预留 | 9,600 / 0 |
| source角色缓存 / 因果窗口 | 18 / 5,964 |
| HDF5 open / 五字段切片 | 36 / 29,820 |
| source容器SHA / 公共权重SHA及load | 10 / 各1 |
| 冻结编码器调用 / 图像行 | 1,504 / 119,280 |
| 训练Policy前向 / 空间读出调用 | 13,800 / 27,600 |
| 冻结状态检查 | 6,052 |
| probe query前向 / 初态银行读取 / 物理步 / 封存角色读取 | **0 / 0 / 0 / 0** |

非probe四个source任务的meta_query只作既定训练反馈；各自留一折内probe query没有切片或前向，不将另一折合法使用该任务query混称为本折probe评价。原HDF5容器SHA按绑定核验全文件，不能把分区切片拒止声称为未读取其容器字节。训练不输入私有物体坐标，validation task2/6、held-out task5/8/9与资格分区继续封存。

两折缓存载荷分别1,971,966,060和1,940,477,580字节，低于冻结上限。源输入SHA和角色/索引、计算、时间、内存、梯度路由、冻结和持久化门均通过；没有中止、自动重试、加seed、改超参或挑检查点。

主训练PID545949，监督计时**1,111.861秒**（约18分32秒），账本计时1,110.025秒，监督峰值进程树RSS **4,144,840,704字节**。新CPU审计PID553234，计时**9.137秒**，峰值RSS **1,248,067,584字节**。运行记录见[监督流水线](../logs/libero-v3-context-free-replication-training-20261126-v1/pipeline.json)与[启动准入记录](../logs/libero-v3-context-free-replication-training-20261126-v1-preflight/preflight.json)。

## 独立审计与检查点谱系

独立CPU进程核对全部12个源和18个目标检查点的SHA、完整权重/冻结签名、参数路由、Adam状态、更新次数、新seed采样序列、缓存索引及分折事件顺序，共**16,015项通过**。三臂source前初始schema/完整权重同seed一致，存储隔离；冻结ResNet18与公共权重及初始化签名一致。

18份目标初始化逐字节对齐具体分为：**12份B′/C′对齐各自source last50，6份A对齐对应新seed的固定初值**。A没有source last50。所有目标均从CPU恒等生成的状态开始适应，未反向污染源状态。实际梯度/Adam账本、VJP0、probe query0与9600次完成/无预留均通过。

审计读取30个新检查点及公共权重，不读取HDF5或初态，不运行Policy前向、梯度、优化器或环境步；没有重跑数值元梯度或重新训练。原始凭证：[主训练](../results/libero-v3-context-free-replication-20261126-v1/train/training.json)、[运行参数](../results/libero-v3-context-free-replication-20261126-v1/train/process.json)、[独立审计](../results/libero-v3-context-free-replication-20261126-v1/train/independent-audit.json)、[训练完成凭证](../results/libero-v3-context-free-replication-20261126-v1/train/completion.json)。[机器证据索引](evidence/libero-v3-context-free-replication-training-results-2026-11-26.json)列出30个模型的身份、路径、已审计SHA和目标初始化谱系，未为写报告额外打开或重哈希模型二进制。

## 结论与下一步

本次真实训练阶段完整结束，具备后续360条完整闭环的已审计模型和训练凭证；**训练及审计通过不能回答B′收益是否稳定**，还没有新的闭环成功率或继续门判定。旧37/69/55、旧seed02退化和原继续门失败均保留，不用训练loss替代闭环结论。

下一阶段需适配并验证新seed评估入口，另绑这18个新last500与source初态0..19，再运行360条从策略时间0开始、稳定化5步、动作≤300的完整闭环并独立审计。本轮没有建立评估绑定、读取初态或启动评估；原继续门、v3/500/5/现MSE保持，无活动SPT接受、Knowledge更新或Module注册。

执行准备的228项测试记录与代码哈希仍有效，本阶段未改代码或重复跑pytest，也未跑全量pytest；通过本次实际训练、独立审计、运行准入和[最终完整性核对](../logs/libero-v3-context-free-replication-training-20261126-v1-preflight/final-integrity.json)验证本次产物与保留情况。
