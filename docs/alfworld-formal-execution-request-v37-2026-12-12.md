# ALFWorld v3.7 Stage 1 签发申请（2026-12-12）

**唯一候选冻结 SHA-256** `eec2637408f15672d85da3c5053ae4eec788c66b378ea98932c7d268f06a22b9`。[候选冻结](../configs/alfworld_kecrl_v1_formal_freeze_v37_2026-12-12.json)

**只读准备包 SHA-256** `188dff21010229c21fb62285eb7cf57f419c00ab8aaf45b99df21e665ee7afbc`。原名册 SHA-256 为 `b24233b2fb4826f0ee8f9711fea8c3489a4c70400d787a22fd62babc9eebd01c`。[准备包](../results/alfworld-kecrl-v1/v37-stage1-prepared-inputs.json) · [独立名册](../results/alfworld-kecrl-v1/v36-stage1-custodian-path-roster.json)

**资格路径 180/180，热冷路径 260/260，CPU 回归 68 项通过。** 四技能族共完成 492 次公开资格配方回放，分别为 NavigateTo 180、ManipulateContainer 93、TransformObject 90、TransferObject 129。热冷各 130 条，三条冷却使用同场公开可见的替代物，开／关两支使用同一物体。115 个运行键通过 Stage 1 绑定演练，每种子在 23 个配置格共享逐槽输入。每槽用 `SHA256(seed + ':' + game)` 排序选前 6 条训练与随后 2 条复用，排除四个开发冒烟场景。[原生回放](../logs/alfworld-kecrl-v1/v37-stage1-preparation-sealed.log) · [CPU 回归](../logs/alfworld-kecrl-v1/v37-regression-final.log)

## 固定表面证据与开发联调

同场重置后以同一物体和公开准备前缀分别测试已打开的柜／抽屉及固定表面。固定表面支须公开确证 `Open=False`、邻近且放入前持有，动作后仍邻近、`Open=False` 且 `In=True`。柜／抽屉支须在保持 `Open=True` 时完成放入。普通失败与 Unknown 均无法撤回守卫。两个表面范围独立于热冷账本，countertop 共 55 条（每种子 11 个楼层），sidetable 共 5 条（每种子同一楼层）。

K-only、Full、Causal HRL 各自通过 V2 账本取得有效反例后，可以撤回对应类别中 `Open(r)` 始终必要的断言。替代机制的统计确认仍需至少六个独立楼层，sidetable 当前覆盖不足以达到该门槛。Static 与 S-only 继续使用注入先验。复用与评分都要求兼容合格 Module，空库返回 `unavailable`，执行后逐步用干净公开观测检验 `p_hold`。

GPU1 联调总计 16 步，含 15 步探针及 1 步非厨房资格配方回放。只读策略前向使用 UUID `GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`。有见证时对应守卫撤回，无见证时保持阻断。账本终局重置为 0。[GPU1 联调凭证](../results/alfworld-kecrl-v1/v37-development-smoke.json)

## 独立签发

请主对话复核 55 项依赖与准备包，使用 `v37_custody.validate_prepared` 展开 115 个 `runs`，另签 `alfworld-v37-stage1-binding` 并独立保存 SHA-256。Stage 1 入口递归拒绝终局引用，训练与 CPU worker 在 Landlock 下只读取语料的 `train` 树。生产入口独占 GPU1 租约，已有计算进程时拒绝启动，最多 32 个 CPU worker，单格 4,800 秒、全矩阵 576,000 秒，仅从 SHA 核验的完整槽边界恢复。

Stage A 为默认顺序 0% FP 的 40 格，Stage B 为 40 格逆序与 35 格噪声／二值对照。全部 Stage 1 槽封存并经独立审核后，另签 `alfworld-v37-stage2-permit` 绑定完整 Stage 1 seal 和终局清单的 SHA-256，再启用独立 CPU 只读评分。当前状态为待独立签发。[生产监督器](../experiments/alfworld_kecrl_v37_supervisor.py) · [托管校验](../experiments/alfworld_kecrl_v37_custody.py)
