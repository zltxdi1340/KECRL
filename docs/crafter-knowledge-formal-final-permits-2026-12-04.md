# Crafter 正式 v2 终局执行许可

中央复核通过，已签发四份 final_downstream 执行许可，覆盖原 30 根流，按 8/8/7/7 分片。签发过程中终局载荷读取、原生环境构造和环境步均为零。运行状态与许可 SHA 见[终局阶段注册册](../configs/crafter_knowledge_formal_final_stage_registry_v2.json)。

| 分片 | 根流数 | 许可文件 |
| --- | ---: | --- |
| 0 | 8 | [shard0](../configs/crafter_knowledge_formal_final_permit_shard0_v2.json) |
| 1 | 8 | [shard1](../configs/crafter_knowledge_formal_final_permit_shard1_v2.json) |
| 2 | 7 | [shard2](../configs/crafter_knowledge_formal_final_permit_shard2_v2.json) |
| 3 | 7 | [shard3](../configs/crafter_knowledge_formal_final_permit_shard3_v2.json) |

中央重算了 knowledge seal、独立审计回执和阶段一产物清单的 SHA，并复核 30 份根流回执、索引及冻结主终点输入。索引共列出 108,750 个条目，与原独立审计覆盖数一致。119 项依赖闭包和三项中央补充文件均匹配。知识阶段四路退出码均为 0，实际账本为 93,600 个环境步、8,970 次显式 reset 和 4,290 对探针。单根已耗用活动壁钟的最大值为 1,027.14 秒。复核仅使用完整性与成本证据。 [知识阶段报告](crafter-knowledge-formal-knowledge-stage-results-2026-12-03.md)

终局 worker 沿用冻结的 Crafter Python 运行时、CPU 单线程和 GPU 隐藏设置。每个 worker 只读自有分片的 final_downstream，使用原封存知识快照。终局最多 23,400 个环境步，每根活动壁钟与知识阶段合计最多 1,200 秒。现有 runner 通过 final 阶段入口检查许可及 knowledge seal SHA。 [正式运行入口](../experiments/run_crafter_knowledge_formal_v2.py)

独立评分许可待四路终局回执汇总并生成真实 final-seal.json 后单独签发。评分器必须同时核对两个阶段的 seal，以及绑定终局 seal 的 score permit。预注册样本量、主终点、缺失处理与推断方法继续由原冻结配置控制。 [独立评分入口](../experiments/audit_and_score_crafter_formal_v2.py) [预注册分析配置](../configs/crafter_knowledge_formal_analysis_v2.json)
