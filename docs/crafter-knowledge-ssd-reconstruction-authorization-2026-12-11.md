# Crafter v2 知识视图 SSD 确定性重建许可（2026-12-11）

授权 Crafter 专线在 SSD 隔离目录 `results/crafter-knowledge-formal-v2-ssd-reconstruction-20261211-v1/`，按原冻结配置、原 CPU 运行时及原种子重建 `2026120301–2026120312` 的知识视图。已核验的 4 根优先原样引用，仅重建缺失的 `2026120305–2026120312`。每根最多一次获准执行，原知识阶段每根步数与墙钟上限保持。准入角色限 initialization、acquisition、confirmation，成本单列，禁止运行 final_downstream、评分、GPU 或参数更新。历史配置、SHA 与旧现场保留原字节。所有历史绝对路径仅作为元数据识别，先映射至 SSD 再访问。禁止扫描或读取故障盘。 [机器许可](../configs/crafter_knowledge_formal_ssd_reconstruction_permit_v1.json)

## 完整性验收

现有 SSD `run/knowledge-seal.json` 已核对为 `c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003`，它承诺 30 根及其原回执。前 4 根的 receipt、index、primary 链已通过归档验签。归档索引固定各根原 receipt/index SHA，桥接科学框架保存 12 份历史 `primary.json` 的精确 SHA。缺失 index 与 receipt 优先通过可信 SSD 备份恢复。 [正式归档索引](evidence/crafter-knowledge-formal-archive-index-2026-12-05.json) · [桥接科学框架](../configs/crafter_knowledge_skill_bridge_v2_science_framework_v1.json)

恢复保留已认证的原 seal 字节，并在独立目录逐根比对 `primary.json` 的原 SHA。原 seal 包含带历史墙钟的回执 SHA，全量签封要求原 30 根，重跑 12 根会产生新回执。重建回执和新账本须独立命名。若历史链缺件，只有同时验证原 seal 与全部 12 份 primary 的独立回执，才可作为未来版本化桥接输入的候选。原桥接受控入口仍校验历史 receipt/index，接入恢复视图须另行绑定。任何未知哈希、失配或技术失败都要保留现场并停止晋级。

当前 SSD 缺少原运行的 `manifests/commitments.json` 与 `source-closure.json`。重建启动前须从可信 SSD 副本恢复原输入，或使用冻结生成器在隔离目录复原并逐字节通过原承诺及清单校验。路径与入口适配须版本化且限制根与角色，不能直接运行原 30 根入口。本许可未启动重建，亦未签发正式桥接执行。

## 桥接 v2 12/13 收口

SSD 上的 `dev3 / witness_v2` 独立审计 SHA 为 `6462271a487998077193394bbac4d23d8c3f1795356a7e8ef03a58c828f3dd1e`。A/B/C/D 分别为 0/52/91/69（各 96），C−B 为 +39/96，D−C 为 −22/96，开发门未过。71/72 槽资格达标；第三根 D 的补木为 40/48，其余三根各有 24 次零更新跨 SPI 复用。C 的 91/96 高于既定 80–86/96 窗，D 未进 92–96/96 窗。即使第三根 D 补齐全部 24 局且其余结果不变，D−C 最多 +2/96。GPU0 保留给专线在既有开发预算内诊断与复核，原结果原样报告。12/13 前仅在恢复验收与原开发门均通过后可另签正式 12 根绑定，否则按审计结果收口。Crafter 历史实验不因 ALFWorld 的谓词设置重跑。
