# v3 A/B′/C′：360条source完整闭环执行契约（2026-11-24）

沿用[科学冻结](libero-v3-context-free-abc-plan-2026-11-23.md)的评估与继续门，使用[已独立审计的真实训练产物](libero-v3-context-free-abc-training-results-2026-11-24.md)。本契约版本化新增去上下文评估入口，不修改历史v1/v2、恢复版本或原训练绑定。

## 范围、绑定与访问

2探针task0/1 × 3seed（2026112301/02/03）× A_original/B_fomaml_context_free/C_pooled_bc_context_free × source初态0..19，共360条，从策略第0步开始，每条稳定化5步、策略动作最多300步，总物理步最多109,800。GPU0 / cuda:0 / EGL0、FP32、禁TF32、确定性/单线程、原空闲门和7200秒评估墙钟上限保持。

准备阶段只读定义与已审计训练JSON，从中提取18份last500的路径、原SHA、身份、初值与冻结签名；检查点、RGB、初态容器及其SHA均不打开。通过完整人造流程后，写入独立evaluation配置、lineage、执行契约/授权及eval绑定。训练原1,059项闭包保留；训练完成JSON作为独立元数据谱系核对，不混入代码依赖。

真实评估只允许18份目标检查点、task0/1两个原初态银行及本轮360份新NPZ。初态使用现有无pickle执行的选择性读取器，仅数值解码0..19共40行；容器整体字节校验不等于解码其他行。禁止原始示教HDF5、公共骨干权重重读、旧source/target检查点、旧评估归档和validation/held-out/资格数据。Policy只输入双RGB、关节与夹爪状态，末端XYZ内部置零；不查询或输入私有物体坐标。初态状态向量仅用于授权reset。

## 每条提交与拒止

每条reset前先确认还能容纳305步并持久化预留；原生step拦截器只允许五次零动作和已准入的Policy动作。未使用预留不能冒充实耗。三臂同probe/seed/initial的reset双RGB与公开状态摘要必须严格相等；任何差异立即停止，不放宽RGB门、不混入近似样本。

每条结束后按顺序：排他创建NPZ并fsync文件/父目录 → 归档SHA → append并fsync逐条索引 → 增加完成数并原子持久化progress。归档包含每帧四项公开观察、动作、奖励、terminated和truncated。全部模型前后核对完整参数/冻结签名；无梯度、优化器或额外render，异常保留现场，不覆盖、不自动重试。若重启，另立恢复协议及绑定，不能直接重用此次claim。

## 独立CPU审计与继续门

新CPU进程复算360份NPZ的SHA、严格schema、每帧公开摘要、终止步数、三臂reset配对、日志/完成账本，以及18份last500的SHA、张量/冻结签名和训练谱系。审计不读初态或HDF5，不做Policy前向、梯度、优化器更新或环境交互。

独立重算B′相对本轮A及C′的两个比较：各至少净增6/120、三个seed均不退化且至少2/3严格胜出、单probe汇总净增至少−3/60。缺失、重复、重排、非法身份或非布尔成败均拒止，不以部分结果判门。无论过门与否，审计和报告后停止，不自动解锁validation task2/6、held-out task5/8/9或资格分区，不接受活动SPT/Knowledge，不注册Module。

## 验证与实现

四个新入口为`libero_v3_context_free_abc_evaluation`、`run_libero_v3_context_free_abc_eval`、`audit_libero_v3_context_free_abc_eval`和`execute_libero_v3_context_free_abc_eval`。生产CLI固定真实v3，不提供小模型、改臂、改初态或改预算开关。

合成测试在持久`logs/libero-v3-context-free-abc-evaluation-preparation-20261124-v1/human/`中用空白小网络、人造检查点与模拟环境，保留360条/109,800步完整包络，并在新CPU进程重审。小图像仅为测试进程注入，研究入口始终128×128。测试覆盖reset像素差即停、原生动作准入、预留/归档/索引落盘、禁止覆盖、分区拒止与继续门边界。合成原生调用不是研究物理步，不提供迁移效果。
