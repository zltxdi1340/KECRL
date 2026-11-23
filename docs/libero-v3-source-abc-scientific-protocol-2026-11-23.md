# LIBERO v3 跨 SPI A B C 科学协议

2026年11月23日。固定[PickPlace静态后端v3](../configs/libero-pickplace-static-template_v3.json)，检验四个source SPI的反馈能否改善另一个source SPI在500次适应后的完整闭环。此次交付限于适配实现、合成验证及科学冻结；真实载荷、训练、仿真和后续分区须由新的阶段执行绑定准入。

依据[PROJECT_BIBLE第9节](../PROJECT_BIBLE.md)和[已确定路线](libero-v3-static-template-and-skill-evolution-plan-2026-11-20.md)。本研究属于已暴露source内部的迁移可行性对照，三个seed只用于开发继续门，不能据此宣称确认性泛化或Module资格。

## 固定后端与可训练参数

两路128×128 RGB共享冻结ResNet18/BN及3A读出：Conv1×1(512→256,bias=False)、4×4 SpatialSoftmax(τ=1)、512→1408→128坐标MLP。融合输入268维，含7维关节、2维夹爪和内部生成的3维零XYZ；保持原单帧控制MLP、七维tanh动作，不增加传感器、历史、动作块、增强、损失权重或采样倾斜。

| 参数集合 | 坐标数 | 用途 |
|---|---:|---|
| Policy可训练θ | 1499144 | 3A读出、融合、单帧控制MLP与动作头；source临时适应、query数据梯度、目标适应 |
| 上下文动作头残差生成器 | 19789 | 1799个动作头权重/偏置坐标×11维结构化上下文 |
| 可训练生成状态ω | 1518933 | 共享θ初始化加上下文生成器，source外循环优化 |
| 冻结卷积骨干 | 11176512 | 不进入上述求导集合或优化器；BN和其他非训练buffer不变 |

Policy总参数12675656；三臂的生成器结构、容量和初始state_dict一致。1499144不包含额外的上下文生成器，不能将ω误报为同样的参数数目。冻结温度、网格、图像归一化与BN缓冲区不参与优化。

上下文沿用source_predicate、source_geometry、source_relation的11维结构化编码，无task-id或精确锚点one-hot。族语义仍为同一黑碗到同一盘子，具体SPI保留其绑定和契约，不构造新的技能族。

## 显式版本适配

旧[SPT实现](../src/skills/libero_pick_place_spt.py)和[FOMAML实现](../src/algorithms/libero_bc_fomaml.py)已进入历史哈希闭包，保持原字节。新入口显式选择[SPT v3适配](../src/skills/libero_pick_place_spt_v3.py)和[FOMAML v3适配](../src/algorithms/libero_bc_fomaml_v3.py)，不更改旧默认值或旧SHA。

本次科学闭包从旧执行绑定中提取代码、配置和规范定义，加上本次新增文件；不调用会重读旧数值产物的历史执行preflight。历史结果、日志与证据数据的原始pin仍按原值列入谱系声明，但不重新打开，旧绑定整体不改。本轮只验证新科学依赖，不宣称旧研究数值链重新审计通过。

SPT实例化仍使用已有上下文动作头残差与隔离Policy副本。数据梯度只对requires_grad=True的θ求导，pullback只对可训练ω求导；名称、顺序及优化器持有的参数身份必须稳定，不使用allow_unused=True或将遗漏梯度补零。若骨干被意外解冻，直接拒止。

B先在support上对临时Policy做一步SGD，再取适应后query梯度，执行原始生成器Jacobian乘以detach后的query梯度；内循环Hessian不反传。C平均未适应Policy的support/query梯度，使用同一生成器pullback做普通pooled BC。A禁止source更新。候选和各SPI副本独立，target适应不写回生成器；任何合成或研究更新都不接受活动SPT或注册Module。

## 两个 source 留一探针

| probe | source更新task | 独立目标适应 |
|---:|---|---|
| 0 | 1、3、4、7 | probe0自身meta_support |
| 1 | 0、3、4、7 | probe1自身meta_support |

两个fold独立生成器和优化器，source侧保持四类几何覆盖，全部fold报告。task0/1原本均属已暴露source，不能把一个fold的未参与更新表述为全项目未见任务。task7继续作为固定source实例，不围绕其结果扫描设置。

三个新seed固定为2026112301、2026112302、2026112303。A/B/C同seed从相同完整生成器状态开始；B/C共享source窗口批次，目标三臂共享probe适应批次。source数据流为seed+probe×100000+1000003，目标为seed+probe×10000+777，均为独立CPU Torch Generator、有放回均匀窗口抽样、num_workers=0；source顺序按task ID升序，每task先support后query。上下文残差初始为零，3A读出初始化保持既定seed+9200001规则。

## 数据角色和读取门

未来仅使用source task0/1/3/4/7的meta_support demos0..29与meta_query demos30..49。只允许双RGB、joint、gripper和actions五字段，沿用t≥1、obs[t−1]→action[t]、窗口10/stride10与尾部valid_mask。EEF、对象真值、示教初态及属性不进入学习。

某fold的四个source task的query是B/C训练反馈，不再作为该fold独立评价；probe仅support参与500次适应。该fold全部3seed×3臂的9个500适应完成后，才能对probe query做一次last500描述性读出；query不更新参数、不选checkpoint、不改变停止规则。不得提前缓存probe query来绕过此门。各fold独立缓存，不跨fold选择设置。

[协议层](../experiments/libero_v3_source_abc_protocol.py)的SourcePartitionGate检查task、角色、示教/初态索引以及9份适应完成状态。它的读取方法仍无条件要求新的执行绑定，因此科学冻结本身连source载荷也不能打开。将来执行器必须用已审计的实际更新/角色回执建立该状态，不能把合成的mark_completed或单个布尔值当作研究许可。

本配置对task2/6、task5/8/9及qualification/reserved/final无条件拒止。source继续门通过只允许准备新的validation科学与执行协议；validation通过后再另绑held-out。历史validation2/6已使用，保持开发数据身份；后续H需独立训练重复与完整预注册。本阶段不实现或授予G/H访问。

## 更新和计算预算

| 工作 | 固定数量或上限 |
|---|---:|
| source生成器实例 | 2fold×3seed×3臂=18 |
| B/C各生成器外循环 | 50次Adam、lr3e−4，合计600次 |
| B临时Policy support适应 | 每task一步SGD、lr1e−3，合计1200次 |
| source数据梯度 / 生成器VJP | 4800 / 2400 |
| 最终probe Policy / Adam适应 | 18 / 9000，每个严格500次 |
| last500目标 / last50源候选存档 | 18 / 12 |
| 从初态开始的闭环 | 360条，task0/1各180条 |
| reset / 稳定化 / 最大物理步 | 360 / 1800 / 109800 |

内外循环梯度均clip1；Adam betas(.9,.999)、eps1e−8、weight_decay0，目标lr3e−4。保持原七维uniform valid-step MSE、batch8/seq10，不加正则或辅助loss。source每次对4个SPI梯度等权平均再clip/更新。B额外的1200次临时SGD单列，不声称B/C耗时、FLOP或总参数写入完全相同。可训练坐标累计量由科学配置精确列账，不代表新增数据量。

卷积在冻结状态下流式编码，原图仅保留当前批；不缓存全部原始RGB。每fold按角色最多10个卷积特征缓存（probe query最后开放），每角色最多1024个窗口、每窗口最多10行；单fold特征payload上限6710886400字节（6.25GiB），缓存总限7GiB、RSS限8GiB。超过窗口/内存/时间上限立即停止，不临时扩限。

累计最多20次角色缓存构造、20480个dataset item、102400次五字段切片、5120次冻结编码器调用/409600图像行；source容器SHA最多10次、公共权重SHA/加载各1次，均在未来执行绑定后。probe query最多2304次前向；source+adaptation训练前向13800次，两类加总最多16104次，每次两路3A读出。缓存/梯度/VJP/写入/存档与后续独立审计读取分别计账，不能用缓存命中隐去新增调用。

未来设备固定GPU0、FP32、禁AMP/TF32、确定性算法、Torch和interop线程各1；GPU须无其他计算进程且显存≤512MiB、利用率≤5%。数据和编码/训练合计墙钟≤3600秒，闭环≤7200秒，CUDA allocated≤8GiB。本文不进行硬件实测或承诺实际耗时；执行前需合成运行时验证及新哈希绑定。

## 完整闭环与继续门

每个probe×seed×arm从同一source开发初态0..19各运行一条，无旧动作前缀或交接捷径。仅解码两个probe的各20行，共40行；每个Policy独立adapter，按0..19顺序reset，稳定化5步，之后最多300个Policy动作。三臂同probe/seed/初态的reset公开状态和RGB零容差；HDF5 demo索引与官方初态索引不作对应。

主指标为last500原生完整任务成功率，不是示教MSE或task7的22状态交接率。离线query仅作描述；固定预算表现改善不自动证明达到同等性能需要更少更新。

每臂120条，对B−A和B−C同时要求：

- 总净增至少6/120，即5个百分点，使用整数原始计数，无舍入容差；
- 每个seed合计两probe的净增≥0，至少2/3 seed严格净增；
- 每个probe合计三seed的净增≥−3/60，即退化不超过5个百分点。

任一门失败，停止本配置，validation/held-out不开放；不改变seed、source集合、outer50、500端点或读取更多初态。source0/1探针护栏不替代全source task3/4/7的保留性检查，后续G仍需单独冻结完整source护栏。即使开发门通过，也不接受活动SPT、不注册Module、不推断Knowledge机制。

## 技术中止和当前交付

实际协议、哈希、字段、dtype、预算、冻结状态、配对reset或数值非有限任一违反时保存partial/尝试与完成计数并停止；不把无效episode当普通失败或剔除分母，不自动重试。真实执行入口、数据/调用guard、选择性初态读取及独立训练/闭环审计应在Step2先落地，再新绑source载荷，最后才进入研究运行。

本阶段测试仅用空白完整v3网络、发明图像/特征和布尔端点：验证Policy/生成器容量、三臂500实际人造适应、内外循环完整冻结状态、两任务解析一阶梯度与Jacobian方向有限差分、C直接可微目标、实例隔离、原七维mask以及source/封存角色拒止。原旧实现回归保持，本次未更改旧文件、默认配置或历史结果。
