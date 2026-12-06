# LIBERO K1/K5 科学冻结与四臂训练执行契约

本阶段仅建立科学冻结、执行代码和训练绑定；不读取或哈希研究数据、公共模型权重、初态、历史检查点或轨迹，不启动真实训练。依据[既定科学方案](libero-v3-inner-horizon-plan-2026-12-01.md)，保持 v3、目标500更新、稳定化5、uniform masked七维MSE与原继续门。

## 方法与计数

三颗事前种子为2026120101/02/03。两折probe=task0/1，各用其余四个source任务0/1/3/4/7；四臂A固定初始化、B1的K=1、Ours/B5的K=5、C′联合BC，均为1,499,144可训练参数，268维零XYZ接口、零上下文生成器。

K5每次任务更新的五步使用同一support minibatch对象，每步重新求梯度并裁剪，最后只计算一次query梯度，detach后恒等拉回。C′在未适应参数处对support/query等权。三种学习臂共享source索引，四臂共享目标索引与初始张量，参数存储相互独立。K5源计算更多，不声称等计算量比较或已对齐500步Adam视界。

| 训练操作 | 全轮预算 |
|---|---:|
| source Adam | 3,600，B1/B5/C′各1,200 |
| source数据梯度 | 48,000，分别9,600/28,800/9,600 |
| 临时SGD | 28,800，B1/B5分别4,800/24,000 |
| 恒等拉回 | 14,400 |
| 目标Adam/反向 | 各12,000，24个策略各500 |
| source last200 / target last500 | 18 / 24份 |
| Policy前向 / 双相机读出 | 60,000 / 120,000 |
| 任务/更新/内部support遥测 | 14,400 / 3,600 / 33,600 |
| 额外梯度范数归约 | 24,000，不新增前向或梯度 |
| 训练期query评分、初态、物理步 | 均0 |

每折先完成全部9个source端点，才开放该折probe support的SHA与成员读取；该折probe query始终封存。目标适应不改source，A不参与source更新。禁止validation、held-out、qualification、reserved、final。公共ResNet18参数与BN缓冲在内外循环前后保持字节一致，冻结参数不进入梯度或优化器。

缓存每折9个角色、全轮18个，每角色至多1,024窗口，seq10/stride10，t≥1。全轮至多18,432个dataset item、92,160次五字段切片、4,608次冻结编码器调用、368,640图像行；实际值由因果窗口逐项核算。只允许四个公开观测字段和actions。缓存单折上限7GiB、RSS/CUDA分配各8GiB，原生HDF成员读取单独受门控。这些是保守上限，不是新增数据授权。

## 文件白名单与冻结

[冻结实现](../experiments/libero_v3_inner_horizon_freeze.py)仅读取显式相对文件白名单，验证已列Python文件的本地静态import闭包；没有仓库文件枚举、glob或全仓Git清单。新增未列文件不影响本轮，已列代码/定义改变则拒止。源码的动态运行依赖仍由固定入口及运行时版本约束，白名单不是操作系统沙箱。

- 科学清单：`configs/libero-v3-inner-horizon-file-whitelist_v1.json`。
- 科学封存：`configs/libero-v3-inner-horizon-scientific-freeze_v1.json`。
- 训练清单：`configs/libero-v3-inner-horizon-train-file-whitelist_v1.json`。
- 训练绑定：`configs/libero-v3-inner-horizon-train-binding_v1.json`。

既有`science_v1.json`此前明确未冻结；本次事前定稿只补科学状态、墙钟和缓存/依赖元数据。旧准备证据保留原定义SHA，不回填。冻结后不自动更新任何已绑定SHA。旧outer_200协议、代码、绑定及结果不修改；不调用其历史全仓依赖验证路径。

## 运行、持久化与停止

真实训练绑定为GPU0固定UUID、FP32、单线程、确定性算法、TF32/AMP关闭。启动前校验空闲、UUID及逻辑CUDA0映射；不自动换卡。训练与缓存墙钟上限事前设为9,000秒，独立CPU审计另计最多1,800秒。依据历史outer_200墙钟与本轮空白计时留余量；空白GPU纯头外推不当作整轮耗时。

监督器复用[libero_process_watchdog_v2.py](../experiments/libero_process_watchdog_v2.py)。每次Adam前后fsync写入`updates.jsonl`与`progress.json`，共31,200个准入/完成事件；另逐source更新fsync写入3,600条完整遥测。只保存末端42份检查点，写入文件及目录均fsync。异常、超额、线程/权限/来源或数据门不符立即停止，不重试、不覆盖；中断恢复须另建版本化绑定，不能拿临时进度冒充完成。

## 独立审计与准入

[独立CPU入口](../experiments/audit_libero_v3_inner_horizon.py)不读HDF5/初态、不运行模型前向或梯度，不建优化器；只读公共权重与本轮42个检查点，复核参数/Adam状态、完整初始路由、冻结哈希、批次序列、因果切片、K步遥测算术、逐更新账本与操作计数。它不重新执行真实梯度；计算公式的数值正确性由此前解析合成审计及本轮人造全链验证共同支撑，不能将计数核对称为独立重训。

本阶段仅准备训练绑定，不建立评估绑定。后续评估计划为四臂480条完整闭环、最多146,400物理步，仍须训练审计完成后另建阶段绑定。B5同时相对本轮A和C′净增≥6/120，三个seed均不退化且至少2个严格胜出，每probe净差≥−3/60；B5−B1只作预注册描述性比较，不改门、不挑检查点。无论是否过门均不自动解封validation/held-out或切换活动SPT。

执行文件：[预算与访问门](../experiments/libero_v3_inner_horizon_execution.py)、[训练](../experiments/run_libero_v3_inner_horizon.py)、[监督与绑定](../experiments/execute_libero_v3_inner_horizon.py)、[合成测试](../tests/test_libero_v3_inner_horizon_execution.py)。本轮验证结果另记2026-12-02报告，不改写12月1日准备记录。
