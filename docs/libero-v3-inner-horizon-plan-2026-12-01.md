# v3 K1 K5 多步适应视界协议

日期：2026-12-01。状态：协议定义、版本化计算内核与零研究载荷合成验证完成；尚未建立科学依赖冻结或研究执行绑定。

本协议落实[三环境计划](kecrl-three-environment-icml-plan-2026-12-01.md)中的 LIBERO 技能演化验证。检验固定 source 外循环200更新、固定目标适应500更新时，增加临时内循环深度是否改善新 SPI 的适应效果。K5 使用更多 source 计算；不能将其收益解释为等 source 算力优势或已消除 SGD/Adam 视界差异。

## 四臂与固定条件

| 臂 | source 目标 | source 临时 SGD | 端点 |
|---|---|---:|---|
| A_original | 不更新共享初始化 | 0 | 固定初始化后 target last500 |
| B1_fomaml_context_free | 终端 query 一阶梯度 | 1 | source last200、target last500 |
| B5_fomaml_context_free | 终端 query 一阶梯度 | 5 | source last200、target last500 |
| C_pooled_bc_context_free | 未适应 support/query 梯度等权均值 | 0 | source last200、target last500 |

四臂均采用既有共享3A v3，1,499,144个可训练参数、冻结公共 ResNet18、268维零XYZ接口、零上下文生成器参数；同 seed 的初始张量相同且存储独立。B1/B5 使用既有恒等生成器，K由本协议选择，不更改静态Policy结构。

新 seed 事前定为2026120101、2026120102、2026120103，不从历史表现挑选或自动追加。source任务为0/1/3/4/7，probe为0/1；每折其余四任务参与source更新。

## 抽样与梯度

每次source更新按任务ID递增使用四个任务。每任务抽取一个support minibatch和一个query minibatch，三种source学习臂共享这两组索引。K5的五步重复使用同一support张量，每步在当前临时参数处重新前向、求梯度并裁剪；不新增独立窗口，不复用旧梯度。

source minibatch为8窗口，因果对齐obs[t−1]→action[t]、t≥1，seq10/stride10，原uniform masked七维MSE保持。query仅在最后一次SGD后前向一次；C的两个前向都在未适应参数处。日志的最后一个support loss位于第五次更新前，不额外求更新后support loss。

每次临时SGD学习率0.001，梯度范数上限1，裁剪沿用历史norm＋1e−6实现。终端query梯度create_graph=False、allow_unused=False，detach后恒等拉回；不穿过临时SGD反传，不引入Reptile、二阶项或生成器VJP。四任务梯度等权平均后裁剪，再以Adam 3e−4、betas=(0.9,0.999)、eps=1e−8、weight_decay=0更新共享初始化。

目标适应复用既有adapt500：Adam 3e−4、相同betas/eps、梯度裁剪1、500更新、last500。四臂目标minibatch序列完全相同。source和target使用独立CPU随机数生成器，不改全局抽样状态。

## 数据门与预算

每折完成三seed×三source学习臂的全部9份source last200后，才开放该折probe support；该折probe query始终封存。task0/1仅可在另一折作为source任务时使用其query反馈，不将其混作独立probe测试。24个目标Policy分别从对应初始化实例化，适应不污染source或其他臂。

协议层仅做规划准入；即使规划通过，其read入口仍拒绝调用研究loader。没有本轮科学/执行绑定，不读取或哈希模型、HDF5、真实特征、初态及研究结果。validation、held-out、qualification、reserved和final保持既有访问门。

| 计划项 | 数量或上限 |
|---|---:|
| source Adam更新 | 3,600 |
| source数据梯度调用 | 48,000：B1 9,600／B5 28,800／C 9,600 |
| 临时SGD | 28,800：B1 4,800／B5 24,000 |
| 恒等拉回向量 | 14,400 |
| source last200／target last500 | 18／24份 |
| 目标Adam更新 | 12,000 |
| 训练Policy前向／双视角读出调用 | 60,000／120,000 |
| 任务／更新／support测量记录 | 14,400／3,600／33,600 |
| 额外梯度范数归约 | 24,000 |
| source闭环 | 480条，每条稳定化5＋策略最多300步 |
| 物理步上限 | 146,400 |

参数坐标级预算按1,499,144坐标计算；小型人造网络只执行其实际坐标数，不冒充完整网络的坐标访问量。真实缓存构建、字段/成员访问、检查点和逐条落盘账本还需在研究执行层中绑定与审计。

## 继续门与结论

B5同时相对本轮A、C满足：总体净增≥6/120，三seed均不退化且至少2/3严格胜出，每probe净差≥−3/60。B5−B1完整报告总体、逐seed、逐probe及配对翻转，作为固定outer更新下的机制比较，不用于选择或更改继续门。

历史C′86/120不是新实验的固定及格线。不同seed的历史outer_50/outer_200只作描述性对照。原[outer_200未过门结论](libero-v3-outer200-evaluation-results-2026-11-28.md)保留。

继续门通过仍不自动解封后续分区或切换活动SPT。task2/6是历史使用过的开发验证任务；其新协议达标后，才准备独立held-out协议。此阶段不更新Knowledge或注册Module。

## 实现与合成证据

- [协议与规划门](../experiments/libero_v3_inner_horizon_protocol.py)、[配置定义](../configs/libero-v3-inner-horizon-science_v1.json)。
- [四臂工厂和K1/K5计算内核](../src/algorithms/libero_bc_fomaml_inner_horizon_v1.py)。
- [完整人造流程与新进程解析审计](../experiments/libero_v3_inner_horizon_synthetic.py)。
- [空白v3人造特征计时](../experiments/benchmark_libero_v3_inner_horizon_synthetic.py)。
- [核心测试](../tests/test_libero_v3_inner_horizon.py)、[设备准入测试](../tests/test_libero_v3_inner_horizon_benchmark.py)。
- [验证结果与限定](libero-v3-inner-horizon-synthetic-results-2026-12-01.md)。

小型人造流程实际运行完整source与target调用数量，480项成败由人造布尔结果给定，物理步为0。CPU独立审计使用标量MSE、裁剪SGD和Adam解析式，无模型前向、autograd或optimizer.step。真实空白v3测试另外验证三seed四臂容量、初始字节一致、存储独立、K5梯度和冻结状态；200步参数/Adam字节对照在人造标量网络上完成。

CPU/GPU计时均使用空白公共骨干、随机缓存形状特征、FP32、batch8/seq10、单线程、TF32关闭；没有加载公共权重或真实缓存。每设备9次source外更新、3次目标更新，均为人造数据计算。纯策略头耗时外推不含缓存重建、IO、归档、环境或独立审计，不据此锁定整轮墙钟上限。

## 下一阶段

在三条线的代码稳定窗口中建立科学依赖冻结，再适配研究访问/预算Guard、主训练与独立训练审计、逐条持久化评估及恢复流程。执行层完整合成验证通过后建立新的训练绑定，再按阶段进行source训练与480条闭环。旧执行入口与绑定不用于本协议。
