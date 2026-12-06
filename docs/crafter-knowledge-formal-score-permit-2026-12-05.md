# Crafter 恢复终局独立评分许可

中央复核通过，已签发独立评分许可。该许可绑定恢复终局 seal `ad45ab0f5f0339d7642138ddbf0ecf164808b070bd82000bb5542eeacf19141a`。评分注册册同时固定原知识 seal、恢复绑定、恢复完成回执、原分析配置和独立评分器的 SHA。注册册中的 `argv` 和 `worker_environment` 给出 Crafter 专线启动新 CPU 进程所需的完整参数，评分壁钟上限为 1,800 秒。 [评分许可](../configs/crafter_knowledge_formal_score_permit_v3.json) [评分注册册](../configs/crafter_knowledge_formal_score_stage_registry_v3.json)

签发复核重算了 30 份终局回执、20,996 个索引文件的 SHA 及 20,696 条公开观测的账本对应关系。四路按 8/8/7/7 完成，退出码均为 0。原中断现场 240 个文件的 SHA 匹配。签发复核未启动评分器、未计算内容效应，也未生成新环境步。 [恢复执行交接](crafter-knowledge-formal-final-recovery-completion-2026-12-05.md)

预注册推断使用完整恢复轮次的原 30 个根流。含中断的终局实际成本为 20,923 次环境步尝试，全项目为 114,523 次，其中原中断的 227 次尝试单列。按两个阶段与中断记录合计，构造、显式 reset 和受控重建分别确认 10,798 次内部 World.reset。这三项合计单列在新注册册，恢复协调器原完成回执的内部 World.reset 字段保留为知识阶段计数。 [原预注册分析配置](../configs/crafter_knowledge_formal_analysis_v2.json)
