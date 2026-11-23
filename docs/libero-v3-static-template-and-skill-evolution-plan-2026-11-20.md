# LIBERO v3静态模板定型与Skill Evolution后续路线（2026-11-20）

**按用户决定，结束单task7的架构/超参搜索，将共享3A v3指定为当前PickPlace技能族的固定Policy生成后端。下一主任务转为：在同一v3后端、每个Policy500更新下，跨SPI反馈能否改善其他SPI从初态开始的完整控制。** LIBERO保持主环境，不开展Continual World。

机器定义：[固定静态后端v3](../configs/libero-pickplace-static-template_v3.json)。这是工程参考版本定型，不改写原v3或v7继续门失败，不宣布已证明跨任务收益、接受活动SPT或形成Module。旧配置、训练、绑定与结果保持；本文不授予新的训练、仿真或数据解封权限。

1. 固定什么，允许演化什么

适用范围是既有`libero_pick_place_bowl_to_plate`族：同一黑碗放到同一盘子，变化来自公开的起始关系/几何绑定；不直接推广为所有机器人操作任务的通用模板。沿用原族语义、SPI绑定及原生目标。

固定后端为冻结ResNet18/BN、128×128双RGB及`[512,4,4]`特征、共享Conv1×1(512→256)→SpatialSoftmax(τ=1)→Linear(512→1408)→ReLU→Linear(1408→128)、268维零XYZ融合、单帧MLP、七维动作。Policy可训练参数1499144、总参数12675656。保留原Adam3e-4、batch8/seq10/stride10、均匀因果窗口、原七维masked MSE、每实例500次适应、last500与稳定化5，不新增增强/历史/分块/坐标输入。

依[项目规范4.3与9节](../PROJECT_BIBLE.md)，固定的是族语义、程序接口、Policy类和学习规则；Skill Evolution仍可更新跨SPI共享的初始化状态ω。A保持原始初始化规则，B/C在隔离候选中学习共享初始化与既有上下文动作头生成参数；卷积/BN及网格/温度不演化。各SPI独立适应，已有task7专用last500留作历史产物，不把某个成功seed的已训练权重冒充未训练通用模板。

当前程序中的approach/grasp/transport/release是族规格的语义结构，单帧MLP并未因此自动具备显式阶段切换器；原生On也不增加独立开爪要求。

2. 最近的一项工程任务：接入v3的SPT/SPI工厂与合成验证

复用现有PickPlace的公开结构化上下文（source_predicate、source_geometry、source_relation），不用task-id one-hot或私有坐标替代上下文。现有生成器是共享Policy模板加上下文动作头初始化残差；首版保持该生成机制，单独计算生成器参数预算，不把1499144误写为包括生成器的全部训练参数。

旧`LiberoBCFirstOrderLearner`对`policy.parameters()`全部求梯度，v3包含requires_grad=False的冻结卷积，因此需要显式可训练参数集合、稳定名称/顺序及生成器pullback路由适配，不能直接换类名运行。先用空白网络与发明窗口验证：

- Instantiate产生互相隔离的Policy；同seed的A/B/C从相同生成器状态开始，共享规则和数据子流；适应后的Policy不写回静态参考。
- 冻结ResNet18/BN/网格/温度不参与support/query梯度与优化器；3A读出、融合和控制头获得正确梯度，零XYZ列及其优化器矩不被污染。
- FOMAML执行support临时适应后query的一阶反馈及原生成器Jacobian pullback，不反传内循环Hessian；C使用相同数据与容量的未适应普通BC目标。不能为适配冻结参数而悄悄丢弃有效梯度或全局allow_unused掩盖错误。
- 保持原loss、t≥1因果规则和可选择的冻结特征路径一致，记录缓存/前向/梯度/VJP/参数写入/临时SGD/最终500更新的独立预算。离线测试不打开研究HDF5、checkpoint或环境。

本阶段不修改旧FOMAML或冻结v3文件，采用显式新后端/入口版本；实现及测试完成后再科学冻结与执行绑定。

3. 第一轮研究候选：source内部跨SPI A/B/C，小规模完整闭环

主问题：同样500次目标适应，B能否同时优于固定A及同数据普通预训练C？

| 臂 | source阶段 | 目标SPI适应 |
|---|---|---|
| A：固定v3模板 | 不用跨SPI反馈更新ω | 自身support上500次 |
| B：Skill Evolution候选 | 上下文条件化FOMAML，support内适应、source query外反馈 | 同样500次 |
| C：普通预训练 | 相同source数据、上下文生成结构和容量，普通pooled BC | 同样500次 |

C用于区分“跨实例元学习”与“多看了训练数据”。B/C数据梯度、生成器更新、批次匹配；B的临时内循环SGD及额外计算单列，不冒称FLOP相同。

建议沿用原结构覆盖规则的两个source内部留一探针，保持四类source几何都有训练覆盖，不按效果挑选容易任务：

| 留作探针的SPI | source更新SPI |
|---|---|
| task0 | task1/3/4/7 |
| task1 | task0/3/4/7 |

所有task本来都属于已暴露source，结果只能称source内部迁移可行性，不能称未见任务泛化。两个fold独立参数，不交叉挑设置。task7仍是其中一个固定source实例，不再围绕它扫描超参。

预算建议为新3seed×2fold×3臂=18个适应Policy/9000更新；每Policy在预先声明的source开发初态0..19做20条完整episode，共360条，上限109800物理步（300动作+5稳定化）。B/C各50次source生成器更新可作为沿用旧预算的候选；合计600次生成器Adam、B另1200次临时SGD，以及数据梯度/缓存成本必须另计。上述数字仅是待冻结预算建议，不是已授权实验。

主指标为从初态开始的原生完整任务成功率及逐任务/逐seed配对B−A、B−C；不以task7交接22状态或离线MSE代替。固定500端点的成功率支持有限预算表现，不自动证明达到同等表现需要更少更新。可预定义离线学习曲线作次指标，不能据其选checkpoint。

先冻结最小实际收益、逐任务/seed退化容忍与停止规则，再读研究数据；不把旧4/22交接门搬到360条跨SPI实验，更不看新结果后设门。A基准包含在本次三臂中，避免另跑一轮A再反复换结构。源任务query只给B/C作训练反馈，探针query保持独立评价、在该fold适应完成后才读取。新的source meta_query权限仍须在新执行范围中明确，本文未开放。

4. 通过开发门后，才进入新的G/H流程

保留既有任务角色：source0/1/3/4/7，validation2/6，held-out5/8/9。先按新v3后端重新版本化方法、预算、种子群、统计与执行访问，不复用旧CNN-only配置的失败G当成新版本结果；也不因架构定型直接绕过G。

validation2/6在历史G已使用，是开发选择数据，不能重新宣称从未见过。held-out5/8/9、qualification/reserved/final继续封存。若进入确认阶段，独立G/H训练重复与生成器、B同时对A/C的比较及source退化护栏必须预注册；少量pilot seed仅供开发判断，不能替代正式统计。旧G负结果、H未开展和所有暴露史保持。

未来H只有在新G通过、完整绑定后才开展；不据H结果调模板或选checkpoint。仅在独立qualification协议满足启动/保持条件、目标、契约、资源及成功率要求后，才能形成Module；本计划qualification预算0、无注册。Knowledge机制仍需独立环境证据，不由Policy性能推断。

5. 当前已完成和下一交付

本次只完成静态后端定型文件、术语/代码与历史报告核对、后续路线；新增研究载荷值读取/SHA、真实模型前向、梯度、训练、初态与物理步均0。定型依据中的11/22仍只是历史task7交接开发结果，v3原继续门失败、v7净+1且seed07退化均不改写；选择参考后端不声称所有其他结构已被证伪。

下一交付是**v3静态模板的SPT/SPI实例化与FOMAML/pooled-BC可训练参数路由适配、合成验证，以及上述A/B/C的科学协议草案**。通过代码/预算/角色核对后再冻结科学与执行绑定。停止单task7继续加宽度、温度、XYZ、历史、动作头或采样系数试探，回到多实例反馈能否改进未来实例这一主问题。
