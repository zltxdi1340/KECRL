# ALFWorld 正式执行绑定申请（2026-12-12）

**唯一候选冻结 SHA-256：`3634b9efc19ec748ed5784ffae53a391071103913c2e16100fbfd4fe0b70f09d`**

[唯一候选冻结](../configs/alfworld_kecrl_v1_formal_freeze_v35_2026-12-12.json) 已完成 Phase 3.5 开发联调；新签发只引用上方 SHA。旧冻结只作历史追溯，不是并列候选。本轮不枚举、不读取最终场景，未启动正式矩阵。完整依赖及开发证据 SHA 在候选 JSON 中。

## 请独立绑定并签发

1. 请主对话签发引用上方 SHA 的中央授权 JSON，提交其独立 SHA。按 [Phase 3.5 绑定契约](alfworld-phase35-production-wiring-2026-12-12.md#中央绑定契约) 指定配对训练、资格、探针和复用条目；将最终清单路径与 SHA 作为不透明引用。训练进程不得具备最终场景读取权限。
2. 通过生产监督器启动 23 配置 × 5 种子，GPU1 精确 UUID `GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`，CPU worker 最多 32。每运行 48,000 交互步；单种子配置 4,800 秒，整矩阵 576,000 秒；训练和评分共享时钟。仅从 SHA 验证的完整任务槽续跑，残缺槽自动隔离，不消除其预算历史。
3. 全部 115 份训练 seal 结束后，由独立方绑定 seal 索引和最终场景清单；终局评分 CPU-only、只读、每格一次，先核验所有 seal 再打开最终清单。任何绑定不符即拒止；不得自行补景或改写冻结。

## 复核凭证

[Phase 3.5 验收](alfworld-phase35-production-wiring-2026-12-12.md)：GPU1 36 格仅开发集闭环、2,468 步独立账本重算，50 项相关 pytest 通过。正式资格的原生前置证据见 [Phase 3](alfworld-phase3-production-readiness-2026-12-12.md)，最终评分尚未用真实最终载荷执行。
