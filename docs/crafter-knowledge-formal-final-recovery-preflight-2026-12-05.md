# Crafter 终局恢复前置核对

2026-12-05。原终局注册册及四份 8/8/7/7 permit 已通过只读核对。注册册 SHA256 为 `5d342aae0816915f04c9f54fed09b7ff5d30d32114c943055859736e115a7168`。原预算为全局 23,400 step、每根 780 step、每根两阶段合计 1,200 秒。解释器、CPU 单线程设置、119 项冻结依赖、3 项中央补充及 30 根知识快照匹配。 [中央终局许可](crafter-knowledge-formal-final-permits-2026-12-04.md)

原启动预检执行到输出路径检查，返回 `AssertionError: final`。注册册输出路径中仍有 2026120301–2026120304 的部分归档。冻结 runner 的根流目录以 `exist_ok=False` 创建，四路各自的首根均会触发冲突。已保全原路径的 240 个文件。终局回执 0/30，终局 seal 尚缺，新增原生构造、step 和评分调用均为 0。 [中断报告](crafter-knowledge-formal-final-interruption-2026-12-04.md)

独立只读账本读取版按事件类型区分物理操作与公开观测记录。6 项合成回归通过，覆盖无 `role` 字段的公开观测行、末行截断、无预约完成、重复预约、重复完成和角色越界。该入口逐文件匹配中断清单的 240 项 SHA，并复算 227 次 step 尝试、225 次确认完成、28 次显式 reset。全局 23,400 step 包络若保留全部旧尝试费用，最多余 23,173 step。四个首根分别已预约 57、57、57、56 step，每根另有 7 次已完成的显式 reset。 [只读账本验证](../logs/crafter-knowledge-formal-final-recovery-preflight-20261205-v2/ledger-regression.json)

恢复前需按冻结规约明确原 30 根标识、此前物理成本与活动壁钟如何进入同一预算，以及保存中断现场后使用的恢复入口与输出绑定。原许可规定了首次启动的读取范围和预算，冻结入口每根从全新目录起算。在中央裁决文件落盘前，当前状态为硬中断待处理。 [中央交接单](crafter-knowledge-formal-central-handoff-2026-12-05.md) [冻结硬中断条款](crafter-knowledge-formal-execution-freeze-request-v2-2026-12-03.md)
