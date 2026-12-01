# v3固定配置新seed source复核：360条闭环结果（2026-11-26）

**360/360条真实闭环及独立CPU审计完成；工程审计通过，预注册继续门未通过。** 新seed的A/B′/C′分别为**38/120、31/120、35/120**，B′对A净−7、对C′净−4。上一队列的B′总体收益未在这次新seed复核中复现；按事前规则停止本次固定候选复核，不追加seed或自动解封后续分区。

## 配置、执行绑定与准备验证

执行[科学冻结](libero-v3-context-free-replication-plan-2026-11-26.md)、[已审计真实训练](libero-v3-context-free-replication-training-results-2026-11-26.md)和[新评估契约](libero-v3-context-free-replication-evaluation-contract-2026-11-26.md)。使用本次18个last500：task0/1、seed2026112601/02/03、A_original/B_fomaml_context_free/C_pooled_bc_context_free，每模型source初态0..19共20条，从策略时间0开始、稳定化5步、最多300次动作。固定v3共享3A/1408宽、1,499,144参数、内部零XYZ；无训练、调参或检查点选择。

新增四个版本化入口，复用原逐条落盘及审计计算核心，旧文件与全局SEEDS未改。[eval-binding_v1](../configs/libero-v3-context-free-replication-eval-binding_v1.json)锁定**1,097项执行依赖**，完整包含训练1,086项闭包；绑定SHA为`a8851409486663b46c942e341dec8a10ee4b9740ac855959037cce4de3b6ad0a`。准备时只从已审计训练JSON引用18份模型身份、路径和SHA，绑定前未打开或哈希研究模型/初态/RGB。

**62项定向/相关回归通过**（新评估46、初态读取器16），编译及环境检查通过，未跑全量pytest。人造360条跑满109,800个模拟原生调用，逐条落盘与新CPU审计8,481项通过；覆盖reset像素差即停、旧seed/非法身份拒止、预算、无覆盖及原门边界。这些合成调用不计研究物理步。[准备证据](evidence/libero-v3-context-free-replication-evaluation-preparation-2026-11-26.json)记录该阶段范围。

GPU0启动前1 MiB、利用率0%、无活跃计算进程，UUID与绑定一致。真实入口再次执行准入，使用cuda:0/EGL0、FP32、禁TF32、确定性算法、Torch/interop/BLAS/OMP各1线程，环境seed20261022不变。

## 完整新队列结果与原继续门

| 探针，每臂60条 | A | B′ | C′ | B′−A | B′−C′ |
|---|---:|---:|---:|---:|---:|
| task0 | 38 | 19 | 23 | −19 | −4 |
| task1 | 0 | 12 | 12 | +12 | 0 |
| **合计，每臂120条** | **38** | **31** | **35** | **−7** | **−4** |

三臂总成功率为31.67%、25.83%、29.17%。逐seed汇总每臂40条：

| seed | A | B′ | C′ | B′−A | B′−C′ |
|---|---:|---:|---:|---:|---:|
| 2026112601 | 15 | 7 | 4 | −8 | +3 |
| 2026112602 | 15 | 8 | 12 | −7 | −4 |
| 2026112603 | 8 | 16 | 19 | +8 | −3 |

| 原预注册条件 | B′对A | B′对C′ |
|---|---|---|
| 总体净增≥6/120 | 未通过，−7 | 未通过，−4 |
| 每seed净增≥0 | 未通过，seed01/02退化 | 未通过，seed02/03退化 |
| 至少2/3 seed严格胜出 | 未通过，1/3 | 未通过，1/3 |
| 每probe净增≥−3/60 | 未通过，task0为−19 | 未通过，task0为−4 |
| 比较门 / 整体门 | 未通过 | 未通过 |

六格明细每格每臂20条：task0三个seed的A/B′/C′为15/7/4、15/5/10、8/7/9；task1为0/0/0、0/3/2、0/9/10。没有新设六格门槛，也没有因task1相对A的+12放宽task0或总体护栏。task1的B′与C′同为12/60，本轮没有B′在该探针上超越pooled BC的计数优势。

逐状态配对中，B′对A新增17、丢失24、共同成功14、共同失败65；对C′新增14、丢失18、共同成功17、共同失败71。完整120组三臂成败和终止步见[配对CSV](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/paired-results.csv)，[汇总JSON](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/derived-summary.json)从已审计新结果派生，没有额外读取NPZ或模型二进制。

## 与旧队列并排呈现的边界

[上一组seed2026112301/02/03](libero-v3-context-free-abc-evaluation-results-2026-11-24.md)为37/69/55，B′对A+32、对C′+14，但逐seed护栏失败。新组为38/31/35，B′对两臂均为负，原门再次失败。两组**不合并判门、不挑seed、不覆盖旧成绩**。

仅看A合计37→38会掩盖探针分布改变：旧A的task0/task1为14/23，新A为38/0。新组训练随机性同时涉及初始化和批次序列，当前结果不能把变动归因于某一层、某个学习率、损失项或物理失败机制。实测不支持这套固定去上下文FOMAML设置的稳定source收益；不能据此否定所有FOMAML、Skill Evolution、LIBERO或固定v3模板。

任务与初态均是已用source开发队列，新seed不等于新任务确认集。去上下文仍是版本化消融，不更改PROJECT_BIBLE第9.2节的上下文FOMAML主方法。

## 实际支出、持久化与独立审计

- 实际原生环境步**91,473**，其中策略动作**89,673**、稳定化**1,800**，低于109,800上限；18个模型/适配器、360次reset和360份新NPZ，公开观察帧**90,033**。
- 冻结编码及空间读出各179,346次；仅读取两个source初态银行，数值解码0..19各20行共40行。容器完整字节核验不声称只读取授权行对应的磁盘字节；没有反序列化执行pickle或torch整库初态。
- 参数更新、backward、HDF5读取、额外render及封存角色读取均0。Policy只用四项公开观察，XYZ内部为零，不额外查询或输入私有物体位置/接触真值；环境原生成功判据照常返回布尔值。
- 每条305步预留、NPZ/目录fsync、逐条索引fsync及完成账本均核对通过；最后360条完成、pending为空、预留为0。三臂reset双RGB/公开状态严格一致，模型前后完整权重及冻结签名不变，无技术中止、自动重试或旧归档复用。
- 主进程PID560512，监督计时**1,957.518秒**（约32分38秒），账本1,955.682秒，峰值进程树RSS **3,161,645,056字节**。
- 独立CPU审计PID579704，**38.089秒**、峰值RSS **558,325,760字节**，**11,041项核对通过**。重算全部360归档SHA/schema/逐帧摘要/reset配对/终止/实耗/门控与18份target模型SHA/张量/冻结签名。审计不读取HDF5或初态，不运行Policy前向、梯度、优化器或环境步，不将归档核对声称为物理重放。

证据：[主结果](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/evaluation.json)、[运行参数](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/process.json)、[独立审计](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/independent-audit.json)、[完成凭证](../results/libero-v3-context-free-replication-eval-20261126-v1/eval/completion.json)、[监督流水线](../logs/libero-v3-context-free-replication-evaluation-20261126-v1/pipeline.json)、[机器索引](evidence/libero-v3-context-free-replication-evaluation-results-2026-11-26.json)。

## 决策与停止

本次固定候选复核到此停止。保留全部模型、360条轨迹、两组相反方向的结果及原门，不追加第三批seed、不按失败条目调参、不解封validation task2/6、held-out task5/8/9或资格分区；没有活动SPT接受、Knowledge更新或Module注册。

若继续研究，须另立明确的新方法问题与协议，不能把再次抽seed当作本复核的延续。v3静态模板、500更新、稳定化5、现MSE及LIBERO主环境保持。[最终依赖与工作区完整性](../logs/libero-v3-context-free-replication-evaluation-preparation-20261126-v1/final-integrity.json)另存，历史文件与旧SHA保留；未跑全量pytest。
