# v3 A/B′/C′最后追加seed组：探索性复核结果（2026-11-26）

**真实训练、360/360条闭环和独立CPU审计完成，工程审计通过；原继续门仍未通过。** A/B′/C′为**20/120、33/120、30/120**。B′对A净+13且三个seed均胜出；对C′仅净+3，低于+6门，并在seed2026112605退化1。两个比较必须同时通过，不能用对A的收益替代对C′的要求。

用户在已知前两组未过门后要求“再补最后一组种子，新seed”，本组按[独立v2方案](libero-v3-context-free-final-seed-plan-2026-11-26.md)事前固定2026112604/05/06，未筛种子、选模型或事后改门。**这是已知结果后追加的探索性实验，不是独立确认。** 旧协议、两组结果和停止决定保留；最新用户指令只授权这一追加组。

固定v3共享3A/1408宽、1,499,144可训练参数、268维内部零XYZ、冻结同一公共ResNet18、500次目标Adam更新、稳定化5步和原uniform masked七维MSE。A固定初值，B′纯共享FOMAML，C′纯共享pooled BC；两折task0/task1、各3seed×3臂×20个source初态0..19，从策略第0步开始、每条最多300个动作。没有更换模板、超参、损失或初态队列。

| 探针，每臂60条 | A | B′ | C′ | B′−A | B′−C′ |
|---|---:|---:|---:|---:|---:|
| task0 | 16 | 27 | 29 | +11 | -2 |
| task1 | 4 | 6 | 1 | +2 | +5 |
| **总计，每臂120条** | **20** | **33** | **30** | **+13** | **+3** |

| seed，每臂40条 | A | B′ | C′ | B′−A | B′−C′ |
|---|---:|---:|---:|---:|---:|
| 2026112604 | 14 | 21 | 18 | +7 | +3 |
| 2026112605 | 2 | 5 | 6 | +3 | -1 |
| 2026112606 | 4 | 7 | 6 | +3 | +1 |

| 原继续门 | B′对A | B′对C′ |
|---|---|---|
| 总体净增≥6/120 | 通过，+13 | **未通过，+3** |
| 三seed均不退化 | 通过，+7/+3/+3 | **未通过，+3/−1/+1** |
| 至少2/3 seed严格胜出 | 通过，3/3 | 通过，2/3 |
| 每probe净增≥−3/60 | 通过，+11/+2 | 通过，−2/+5 |
| 比较门 | 通过 | **未通过** |

六格明细每格每臂20条：task0的三个seed依次12/15/18、0/5/6、4/7/5；task1依次2/6/0、2/0/0、0/0/1。未为某个单元另设或修改门。

逐状态B′对A新增19、丢失6、共同成功14、共同失败81；对C′新增14、丢失11、共同成功19、共同失败76。完整120组三臂成败/终止步见[配对CSV](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/paired-results.csv)和[派生JSON](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/derived-summary.json)。派生仅读取已审计新JSON，未额外打开模型、NPZ、RGB或HDF5，0前向/更新/物理步。

| 三组并排，均每臂120条 | A | B′ | C′ | B′−A | B′−C′ | 原完整门 |
|---|---:|---:|---:|---:|---:|---|
| [2026112301/02/03](libero-v3-context-free-abc-evaluation-results-2026-11-24.md) | 37 | 69 | 55 | +32 | +14 | 未通过，逐seed护栏失败 |
| [2026112601/02/03](libero-v3-context-free-replication-evaluation-results-2026-11-26.md) | 38 | 31 | 35 | −7 | −4 | 未通过 |
| **本次2026112604/05/06，追加探索组** | **20** | **33** | **30** | **+13** | **+3** | **未通过** |

三组均未通过完整门，当前固定配置没有获得稳定优于固定初始化及联合预训练两者的source证据。本组对A的改善成立于本组计数；对C′的净增与护栏不足，不能称为相对pooled BC的稳定优势。结果不合并判门，不删除退化seed或用历史A/C′替代本轮对照。训练随机性同时包含初始化和采样变化，端点计数不能单独归因于某一层、损失项或物理失败机制，也不否定所有FOMAML或Skill Evolution。

这些任务、示教与初态均是已使用source开发数据，新seed不等于新任务确认集。去上下文是版本化消融，不改写PROJECT_BIBLE第9.2节主方法；固定v3模板保持。

科学冻结锁定1,103项依赖；[训练绑定v2](../configs/libero-v3-context-free-replication-train-binding_v2.json)锁定1,111项；[评估绑定v2](../configs/libero-v3-context-free-replication-eval-binding_v2.json)锁定1,121项，完整继承父闭包。新建版本化入口，训练/初始化/审计及闭环计算核心AST与v1相同；实际模型和采样使用本组新seed，兼容槽位仅用于元数据门规则，旧全局SEEDS未改。绑定前只核对定义和允许的训练JSON元数据，不读取研究模型/数据载荷或其SHA。

**290项定向与相关回归测试通过**：科学86、执行70、原算法回归72、评估46、初态读取器16；编译、环境检查通过，未跑全量pytest。完整人造600+9,000次更新及新CPU审计7,885项通过；人造360条最大包络109,800个模拟原生调用及新CPU审计8,481项通过。合成初轮有一条复制自v1的队列标签断言仍期待new360_only，修正为final_new360_only及探索性标记后，重新运行全部70项并重新核对同一组新造检查点；初始失败日志保留。该修正没有改变计算核心或使用研究载荷。

真实训练完成600次source Adam（B′/C′各300）、4,800次数据梯度、1,200次临时SGD、2,400次恒等拉回、0生成器VJP，以及18×500=9,000次目标Adam；保存12个source last50、18个target last500。新CPU审计**16,015项**通过，核对初始化、Adam状态、冻结签名、批次与实耗账本；不声称重新训练或逐数值重放元梯度。每折probe support均在本折六个source模型完成后才开放，本折probe query全程0切片/前向；另一折合法source query仍只作训练反馈。初态与物理步在训练阶段为0。

真实评估完成18模型、360次reset、360份新NPZ，实际**92,664原生步**=90,864策略动作+1,800稳定化步；公开观察91,224帧，冻结编码/空间读出各181,728次。仅数值解码task0/1 source初态0..19共40行；容器字节SHA核对不等于数值解码其他行。评估的更新、backward、HDF5、额外render和封存分区读取均0；不额外查询或输入私有物体坐标/接触真值，原生成功布尔照常使用。

GPU0/cuda:0、EGL0、FP32、禁TF32、确定性算法及Torch/interop/BLAS/OMP各1线程均经运行时审计；训练、评估启动时分别通过空闲/UUID门。每条305步预留、NPZ/目录fsync、逐条索引与完成账本核对通过；最终pending为空、在途预留0。三臂reset双RGB和关节/夹爪摘要严格一致，模型前后完整权重/冻结签名不变，无真实技术中止、自动重试或历史轨迹复用。

| 监督计时与峰值进程树RSS | PID | 秒 | 字节 |
|---|---:|---:|---:|
| 真实训练 | 601800 | 1093.497 | 4,173,393,920 |
| 独立训练审计 | 612473 | 9.395 | 1,229,549,568 |
| 真实360闭环 | 613245 | 2031.172 | 3,185,537,024 |
| 独立闭环审计 | 642501 | 37.862 | 572,817,408 |

独立闭环CPU审计**11,062项通过**，重算360份NPZ的SHA/schema/逐帧摘要/终止/reset配对/实际计数与18模型SHA/张量/冻结签名，并独立计算本组新seed门。审计本身不读初态/HDF5，不做Policy前向、梯度、更新或物理重放。

证据：[训练审计](../results/libero-v3-context-free-replication-20261126-v2/train/independent-audit.json)、[评估主结果](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/evaluation.json)、[运行配置](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/process.json)、[独立闭环审计](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/independent-audit.json)、[完成凭证](../results/libero-v3-context-free-replication-eval-20261126-v2/eval/completion.json)、[监督流水线](../logs/libero-v3-context-free-final-seed-20261126-v2/pipeline-complete.json)、[机器证据索引](evidence/libero-v3-context-free-final-seed-results-2026-11-26.json)。

本次最后追加组到此停止，不再自动加seed、调参或补跑有利条目。validation task2/6、held-out task5/8/9、资格/保留/最终分区继续封存；未接受活动SPT、更新Knowledge或注册Module。下一项研究须另立方法问题和事前协议，不能把此次结果写成稳定跨SPI收益或完整KECRL验证。

[最终依赖与工作区完整性](../logs/libero-v3-context-free-final-seed-20261126-v2/final-integrity.json)另存；历史文件、SHA及未提交工作保留。
