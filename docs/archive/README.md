# 项目实验归档索引

## 正式实验结果

**Crafter 知识演化 v2（中央归档于 2026-12-06）**。四臂固定执行器对照，30 个配对根流全部通过独立只读审计。正确知识槽 90/90 对 60/90，主对比采用预注册零方差规则。终局成功 450/450 对 130/450，作为观察性结果。评分纳入 114,296 个环境步，含中断尝试的全项目计费为 114,523/137,280 步。 [正式结果报告](../crafter-knowledge-formal-final-results-2026-12-05.md) [全链归档索引](../evidence/crafter-knowledge-formal-archive-index-2026-12-05.json) [独立评分报告](../../results/crafter-knowledge-formal-v2-native-20261203/independent-score-recovery-v3.json)

中央复核匹配归档索引及评分报告的 SHA，另核对 19 项凭证、两阶段共 60 组根流回执与索引及 240 份中断文件。配对统计单位是根流，结论范围为冻结的 Crafter 受控场景。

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
