# Crafter 正式终局恢复封存与评分许可交接

2026-12-05。**同一批 30/30 根终局已封存**。四路 CPU 单线程分片按 8/8/7/7 完成，退出码均为 0，技术故障和缺失根流均为 0。恢复按中央给出的命令启动一次，沿用冻结场景、知识快照和执行器，写入 `run-recovery-v3/`。原 `run/final/` 的 240 个文件与中断清单 SHA 匹配。知识写回、参数更新和独立评分调用均为 0。 [恢复裁决](crafter-knowledge-formal-final-recovery-decision-2026-12-05.md) [恢复完成回执](../results/crafter-knowledge-formal-v2-native-20261203/run-recovery-v3/recovery-completion.json)

## 物理成本

| 分片 | 已封存根流 | 恢复 env.step | 显式 reset | 原生构造 | 受控重建 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 8 | 5,552 | 480 | 480 | 480 |
| 1 | 8 | 5,480 | 480 | 480 | 480 |
| 2 | 7 | 4,836 | 420 | 420 | 420 |
| 3 | 7 | 4,828 | 420 | 420 | 420 |
| 合计 | 30 | 20,696 | 1,800 | 1,800 | 1,800 |

| 账目 | env.step 尝试 | 显式 reset | 原生构造 | 受控重建 |
| --- | ---: | ---: | ---: | ---: |
| 知识阶段 | 93,600 | 8,970 | 8,970 | 8,970 |
| 原终局硬中断 | 227 | 28 | 28 | 28 |
| 恢复终局 | 20,696 | 1,800 | 1,800 | 1,800 |
| 终局两个尝试合计 | 20,923 | 1,828 | 1,828 | 1,828 |
| 全项目实际计费 | 114,523 | 10,798 | 10,798 | 10,798 |

全部 20,696 次恢复 step 均有完成记录，原生 step 和 World tick 各为 20,696。恢复的构造、显式 reset 和受控重建各含 1,800 次内部 World.reset，单列计账。原中断的 227 次 step 尝试中有 225 次确认完成，全部 227 次均进入运行成本。中断部分观测保存在原现场，恢复 seal 只包含本次 30 根的终止回执。 [原中断清单](../results/crafter-knowledge-formal-v2-native-20261203/final-stage-interruption-v2.json)

恢复科学步数低于 23,400 上限，逐根复核均低于 780 或等于上限。终局含中断的计费低于 23,627 上限，全项目 114,523 step 低于恢复裁决包络 117,227 及总上限 137,280。四路执行协调壁钟 1160.37 秒。逐根恢复活动壁钟 121.45–158.45 秒，知识加恢复终局的最大活动壁钟 1168.78 秒，低于单根 1,200 秒上限。四个原中断首根仍各保留 130 秒中断壁钟计账预留。

## 封存复核

逐根核对 30 份回执、全部 20,996 个索引文件、20,696 条公开观测记录及物理账本。恢复报告、文件索引和终局 seal 的引用一致，终局成本与追加日志逐根匹配。已复核恢复执行绑定、四份许可、119 项冻结依赖与三项中央补充 SHA。当前阶段状态为 `recovered_final_sealed_pending_central_score_permit`。

| 许可复核输入 | SHA256 |
| --- | --- |
| [恢复执行绑定](../configs/crafter_knowledge_formal_final_recovery_binding_v3.json) | `1bbc1efc524f8000e744c886661a37a1725bdc14508f2c6551cfccc19dae541b` |
| [同一知识封存](../results/crafter-knowledge-formal-v2-native-20261203/run-recovery-v3/knowledge-seal.json) | `c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003` |
| [恢复终局封存](../results/crafter-knowledge-formal-v2-native-20261203/run-recovery-v3/final-seal.json) | `ad45ab0f5f0339d7642138ddbf0ecf164808b070bd82000bb5542eeacf19141a` |
| [恢复完成回执](../results/crafter-knowledge-formal-v2-native-20261203/run-recovery-v3/recovery-completion.json) | `a692aef59b0af90ada6b255685ac139695ac2eaaf969575f3f8b47dd3993b199` |
| [原中断计费证据](../results/crafter-knowledge-formal-v2-native-20261203/final-stage-interruption-v2.json) | `99eaeb40c7e6d108c3b233e527d0b30d737a388cd13525659422b542c0ffa607` |

请主对话依据上表恢复终局 seal 和完成回执复核，并签发独立 score permit。本次核对限于完整性与物理成本。 [预注册分析配置](../configs/crafter_knowledge_formal_analysis_v2.json)
