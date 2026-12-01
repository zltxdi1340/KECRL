# v3 A/B′/C′固定配置新seed source复核：科学冻结（2026-11-26）

**事前科学冻结完成，尚未执行新训练或闭环，没有新成功率结果。** 三个训练seed锁定为2026112601、2026112602、2026112603；158项定向及相关回归测试通过，1,077项科学依赖完整性通过。研究HDF5、权重、轨迹、初态及其SHA读取均0，真实更新和物理步均0。研究输出目录尚未创建。

## 固定配置与判据

完整[复核方案](libero-v3-context-free-replication-plan-2026-11-26.md)和[科学配置](../configs/libero-v3-context-free-replication-science_v1.json)保留原A/B′/C′算法、结构、数据分区、采样公式、优化器、预算、设备和继续门。唯一实验变量是训练seed；种子按本轮日期加序号事前决定，未筛选模型或候选seed。元数据及产物路径另建版本，不修改旧配置。

- 固定共享3A/1408宽v3，1,499,144可训练参数、268维内部零XYZ；context参数/生成器VJP为0。500次目标Adam、稳定化5步、原uniform masked七维MSE保持。
- source仍为task0/1/3/4/7，task0/1两折留一；probe query整折拒止，其余四任务query仅作source训练反馈。validation task2/6、held-out task5/8/9与资格分区封存。
- 每折先完成六个B′/C′source last50，再开放probe support进行九个target last500适应。新A/B′/C′同seed完整初值及目标批次配对，B′/C′source批次配对；旧模型或旧A/C′成绩不代替新对照。
- 未来一次计划仍为600次source Adam（B′/C′各300）、4,800数据梯度、1,200临时SGD、2,400身份拉回，18个目标策略共9,000适应更新；360条完整闭环、最多109,800物理步。GPU0/FP32/单线程及原空闲门、时间和内存上限保持。
- 仅用完整新360条判原门：B′对新A及新C′分别净增≥6/120，三个新seed均不退化且至少2/3严格胜出，各probe净增≥−3/60。只做这一组三seed，不按中间结果追加seed或改参数；不合并旧成绩判门。

[旧结果](libero-v3-context-free-abc-evaluation-results-2026-11-24.md)37/69/55与seed02退化导致原门失败保持；[28组只读分析](libero-v3-context-free-failure-review-results-2026-11-26.md)未确认统一的失败根因。即使新复核过门，也只说明新source队列复现收益，不能宣称历史六seed全部稳定或自动解封后续分区。队列仍是已使用的source开发任务/初态，不是未见任务确认；去上下文仍是版本化消融，不改变理论主方法，不接受活动SPT、更新Knowledge或注册Module。

## 本轮验证的实际范围

新增86项测试验证：三个新seed的真实空白v3三臂参数schema/初始权重逐字节一致、参数存储独立、冻结骨干排除；既有采样器确实使用新seed而非旧seed槽位；600/9,000个更新计划槽位与360个人造布尔身份完整覆盖；probe query和封存分区拒止；缺失、重复、旧seed/旧成绩混入与错误类型拒止；原净增、逐seed、严格胜出seed数和单probe边界保持。

新增测试中的600/9,000是**人造计划槽位，不是执行训练次数**。另有72项未修改父协议回归测试通过，包含既有解析一阶梯度、冻结隔离及人造标量600次source/9,000次target学习流程。人造学习不记作LIBERO研究训练。两组分别耗时1.89和6.05秒；未跑全量pytest。

编译与环境检查通过，CPU验证进程显式隐藏CUDA，未检查或占用GPU0。首次编译发现新协议一处多余括号，已在测试和冻结前修正，记录在[开发修正说明](../logs/libero-v3-context-free-replication-freeze-20261126-v1/implementation-notes.json)；没有真实研究执行失败或重试。

新协议复用旧分折与继续门规则时，仅对身份/已记录布尔结果使用兼容槽位，并将输出还原为实际新seed；训练初始化/采样不得使用旧seed。旧模块全局变量未修改。科学读取函数始终拒止研究执行，不能拿科学冻结或旧执行绑定直接训练。

## 冻结证据与下一步

[科学冻结绑定](../configs/libero-v3-context-free-replication-scientific-freeze_v1.json)为`scientific_frozen_execution_not_bound`，包含1,077项依赖，完整保留父评估1,070项代码/定义闭包。父绑定仅作谱系声明，不调用历史研究载荷preflight。

- science SHA：`8534b4bb9ac9206943851d4e9aee2c4b4c2cc0c689a8366ea4f8ed0fe5694714`。
- freeze SHA：`922cfdcef0cd88e8b0c04192b50a1914a6d48d2135c5f1a88edef5a40c213824`。
- [机器验证摘要](../logs/libero-v3-context-free-replication-freeze-20261126-v1/verification.json)、[完整验证清单](../logs/libero-v3-context-free-replication-freeze-20261126-v1/validation-files.json)、[人造新seed计划](../logs/libero-v3-context-free-replication-freeze-20261126-v1/synthetic-plan.json)、[证据索引](evidence/libero-v3-context-free-replication-scientific-freeze-2026-11-26.json)。
- [协议代码](../experiments/libero_v3_context_free_replication_protocol.py)、[合成测试](../tests/test_libero_v3_context_free_replication_protocol.py)、[最终完整性核对](../logs/libero-v3-context-free-replication-freeze-20261126-v1/final-integrity.json)。

下一阶段复用已验证计算核心，版本化适配新seed执行层、访问/预算Guard、独立CPU审计和持久化全链人造流程，再建立训练绑定；GPU0空闲且准入通过后才能真实训练。训练审计通过后另绑18个新last500进行360条评估，最终独立审计后判门并停止。新执行层与训练/评估绑定本轮尚未建立，原历史文件与原SHA保留。
