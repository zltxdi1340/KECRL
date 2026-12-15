# 项目实验归档索引

## 正式实验结果

**ALFWorld v4（2026-12-15 收口）。** 正式 115 格、13,800 局通过独立终审。默认条件下 Full、K-only、Causal HRL 均为 300/300。五种子 S1 独立开发补充实验中，去除显式请求与动作动词匹配特征后，零目标更新资格与未见 query 接地分别提高 33.33 和 30.83 个百分点，首次合格为 0.92 → 0.60 轮。有可用先验的子集，词元资格为 3.33% → 70.00%，Round 2 为 16.67% → 100.00%。总计算和总环境步节省尚未验证，S2 放弃扩展。 [主矩阵](../alfworld-v4-formal-final-results-2026-12-14.md) · [S1 报告](../alfworld-v4-skill-s1-5seed-2026-12-14.md) · [S1 摘要](../evidence/alfworld-v4-skill-s1-5seed/summary.json)

**Crafter 知识演化 v2（中央归档于 2026-12-06）**。四臂固定执行器对照，30 个配对根流全部通过独立只读审计。正确知识槽 90/90 对 60/90，主对比采用预注册零方差规则。终局成功 450/450 对 130/450，作为观察性结果。评分纳入 114,296 个环境步，含中断尝试的全项目计费为 114,523/137,280 步。 [正式结果报告](../crafter-knowledge-formal-final-results-2026-12-05.md) [全链归档索引](../evidence/crafter-knowledge-formal-archive-index-2026-12-05.json) [独立评分报告](../../results/crafter-knowledge-formal-v2-native-20261203/independent-score-recovery-v3.json)

中央复核匹配归档索引及评分报告的 SHA，另核对 19 项凭证、两阶段共 60 组根流回执与索引及 240 份中断文件。配对统计单位是根流，结论范围为冻结的 Crafter 受控场景。

**Crafter 知识—技能桥接 v1（中央归档于 2026-12-08）**。12 个配对根流、48 个根臂单元通过独立审计。中央复核全链索引的 2,691 条引用，共 2,474 个文件，SHA256 全部匹配。 [正式结果](../crafter-knowledge-skill-bridge-v1-formal-results-2026-12-08.md) · [全链索引](../evidence/crafter-knowledge-skill-bridge-v1-formal-archive-index-2026-12-08.json) · [中央验签回执](../evidence/crafter-knowledge-skill-bridge-v1-central-archive-verification-2026-12-08.json)

| 臂 | 独立资格通过（候选） | 旧技能前 → 后 | 终局成功 | 终局已执行跨 SPI 调用 | 全阶段环境步 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0/12 | 96/96 → 0/96 | 0/288 | 0 | 5,447 |
| B | 72/72 | 96/96 → 96/96 | 0/288 | 0 | 15,561 |
| C | 72/72 | 96/96 → 96/96 | 0/288 | 0 | 14,397 |
| D | 60/60 | 96/96 → 96/96 | 0/288 | 141 | 11,877 |

B/C/D 的固定旧 Module 在本次复测中保持全部成功。A 的最终控制器均未获资格，后测按冻结规则计入分母。D 比 C 少 2,520 步（17.5%），其中开发少 504 步、资格少 2,016 步，终局均为 2,109 实耗步。D 比 B 少 3,684 步（23.7%）。两项降幅按描述性全阶段成本报告。预注册终局成功率 C−B 与 D−C 均为 0.00 个百分点，95% 根级 bootstrap 区间均为 [0.00, 0.00]，源于全部 12 根的观测差为零。C/D 各有 213 条 `craft_start_contract` 和 75 条 `module_deadline` 失败。 [正式结果与逐臂账本](../crafter-knowledge-skill-bridge-v1-formal-results-2026-12-08.md)

48 个完结单元计入 47,282 环境步、14,016 次更新。两次主机重启的已证成本分别为至少 896 步、240 次更新和至少 463 步、144 次更新。含中断的全项目可证下界为 48,641 步、14,400 次更新，保守上界为 57,458 步、14,784 次更新。第一次的 `wood_refill` 第 48 次资格试验与第二次的 reset 454 完成状态均记为未知。已批准在原归档上做零环境步、零更新的独立 CPU 失败归因。 [中断与成本](../crafter-knowledge-skill-bridge-v1-formal-results-2026-12-08.md#三来源物理成本与中断账本) · [只读诊断许可](../crafter-knowledge-skill-bridge-v1-readonly-failure-audit-permit-2026-12-08.md)

**v1 事后失败归因已归档（2026-12-08）。** B/C/D 的 864 条失败中，543 条在已满足材料条件时因工作台相距 2–3 格，于合成首动作前被邻接守卫拒止；321 条在采集子请求内用满 12 步且目标库存无增长。原开发组合 8 对成功来自公开 RGB 参考控制器，单技能复用的 8/8 另计。现有记录同时改变了组合控制器与交接域，采集超时的各因素独立贡献未确定。此次诊断为纯 CPU、零新环境步、零更新。 [只读失败归因报告](../crafter-knowledge-skill-bridge-v1-failure-autopsy-2026-12-08.md)

**Crafter 桥接 v2 已立项（2026-12-08）。** 锁定神经工作台交接、全朝向及真实接手状态资格、四臂真实神经链开发门和共享 GPU0 的显存门。正式执行需在开发和独立审计过门后另行绑定。 [科学协议框架](../crafter-knowledge-skill-bridge-v2-science-framework-2026-12-08.md) · [机器框架](../../configs/crafter_knowledge_skill_bridge_v2_science_framework_v1.json)

**Crafter 桥接 v2 按 12/13 门控关单（2026-12-15 登记）。** 原生开发 A/B/C/D 为 0/52/91/69（各 96），C−B 净增 39 局，D−C 减少 22 局，B/C/D 合计 71/72 个根臂技能槽过资格门。四轮纯 CPU 合成校准均为 0/52/91/91，D−C 持平。整体开发门未过，正式 12 根入口关闭，知识重建关单。Crafter 论文证据由知识演化 v2、桥接 v1 和这组桥接 v2 开发结果组成。 [原生开发报告](../crafter-knowledge-skill-bridge-v2-dev3-native-witness-v2-results-2026-12-11.md) · [SSD 校准与收口](../crafter-knowledge-skill-bridge-v2-dev3-ssd-refill-and-closeout-2026-12-11.md)

**LIBERO v3 固定预算适应（2026-12-07）**。Source、validation、held-out 与事后等源数据梯度对照均已归档。原 validation 继续门未通过。 [统计总表](../libero-v3-final-statistical-summary-2026-12-06.md) · [正式索引](../evidence/libero-v3-formal-archive-index-2026-12-06.json) · [等梯度补充索引](../evidence/libero-v3-formal-archive-supplement-2026-12-07.json)

## 开发边界证据

**Crafter 桥接 v2 development-v1（历史开发记录）。** 16 个单元及 384 局完成封存，独立 CPU 审计通过，四臂各 0/96，开发门未通过。实际计费 19,648 环境步、2,752 次更新。后续修订及原生验证均属于开发阶段，正式 12 根按上述 12/13 门控关单。 [只读诊断](../crafter-knowledge-skill-bridge-v2-dev1-failure-diagnosis-2026-12-08.md) · [最终开发收口](../crafter-knowledge-skill-bridge-v2-dev3-ssd-refill-and-closeout-2026-12-11.md)

**RoboCasa365 CloseDrawer（2026-12-08）**。既定开发关卡触发 No-Go，当前资格入口关闭。门内首次关合、公开自主停机、闭态验证和布局资产边界均纳入论文的 3D 部署边界分析。 [部署与可观测性边界](../../paper/discussion.md#deployment--observability-boundaries)

**ALFWorld v4 单种子技能效率探针（历史开发记录）。** S1/S2 单种子试跑用于开发校准。五种子 S1 补充结果已封箱，S2 正式扩展已放弃。 [单种子探针](../alfworld-v4-skill-efficiency-probe-2026-12-14.md) · [五种子 S1](../alfworld-v4-skill-s1-5seed-2026-12-14.md)

## 历史实验材料

本目录保存 2026-10-20 之前完成的受控环境和 Crafter 诊断文档。它们是研究审计与负结果证据，不再作为当前主线的实验协议。

### 目录

- `crafter/`：Crafter RGB、PPO、生存、空间读出、wood gather、SPT 迁移和 Module pipeline 诊断。
- `controlled/`：受控离散环境的 formal freeze、统计分析、预算、holdout 和结果审查材料。

源代码、测试、冻结配置、实验运行器和小型结果摘要仍保留在原位置，以便复现历史结论。模型 checkpoint、重复轨迹、原始运行目录和生成日志不纳入 GitHub；本次整理删除了本地生成的 `.log`、`.out` 和 `.err` 文件，未删除结果摘要。

这些材料对应旧研究路线。当前项目状态见[研究路线图](../research-roadmap-2026-10-20.md)。

1. LIBERO：SPT/SPI 同族实例迁移与元学习效果；
2. Continual World：持续任务流、前向迁移和遗忘；
3. Crafter：长期记忆、探索和 Knowledge Evolution；
4. RoboCasa365：Knowledge–Skill 联合验证。

历史材料保留原始日期、预算和协议范围，引用时按原始用途标注为诊断、pilot 或历史 freeze。
