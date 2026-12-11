# ALFWorld v3.6 正式执行绑定申请（2026-12-12）

**唯一候选冻结 SHA-256：`2d372ec027b8c48a72461d2485c50dc6ccfc096257ceb582a65b79f49284c4b2`**

候选：`configs/alfworld_kecrl_v1_formal_freeze_v36_2026-12-12.json`。针对 [v3.5 独立审计](alfworld-v35-release-audit-2026-12-12.md) 的前两项阻断修复，不签发授权，不启动正式矩阵。v3.5 候选、绑定源码与原测试均保留原字节。

## 修复

- **只执行合格 Module。** 开发复用和终局共用 v3.6 执行器，检查契约、只读权重与 SHA；缺少兼容 Module 的子目标返回 `unavailable`，在该子目标上零动作并计非成功。动作结束后，由受信的干净 PublicDetector 从同一份公开反馈逐项验 `p_hold`；False 或 Unknown 均失败，即使原生奖励为 1 也不记成功。最终成功还须观测到有资格的动作目标。原生奖励与资格执行回执分别存档。
- **Stage 1 训练。** 监督器 `--stage train` 只收 `alfworld-v36-stage1-binding`；拒绝最终路径、字段及未声明的条目载荷，固定释放点必须尚未存在。进程及其 CPU worker 继承 Linux Landlock 白名单，原生数据只允许打开训练树；缺少 ABI ≥ 3 即拒止。115 格全部完成并独立审计后，发布只读 `stage1-seal.json`，绑定每格日志、Module 权重、所有知识／执行快照的 SHA。
- **Stage 2 评分。** 监督器 `--stage score` 需中央后续签发的 `alfworld-v36-stage2-permit`，以独立 SHA 同时绑定本候选、Stage 1 绑定、已审计的完整 Stage 1 seal 和新释放的终局清单。CPU 子进程复核封存和所选格证据后才允许读取清单；无模型更新，封存文件由内核保持只读。每格只启动一次，仍按原 48,000 步、4,800 秒/格及 576,000 秒/矩阵计账。

## 复测

- **65 项相关 pytest 全通过**，含空库／不兼容拒止、原生奖励 1 时 False/Unknown 保持条件仍计失败、Stage 1 拒收最终字段、完整 seal 生成、错误 Stage 1 SHA 拒止、Landlock 禁止读取未释放文件及修改只读输入，以及沙箱内原生 CPU worker。为保持 v3.5 哈希，新增回归放在 `tests/test_alfworld_kecrl_v36.py`，原生产回归文件随套件一并运行。
- **GPU1 两格开发验证**：Full 复用 Phase 3 已独立认证的冻结 TransferObject Module，评测 1 步、公开保持条件通过并成功；Static 空库返回 `unavailable`，评测 0 步、0 成功。每格 6 步公共准备单独报告，共 13 步；未重跑八臂矩阵。结果绑定在候选的 `development_evidence_sha256` 中。
- 本轮未枚举或读取最终场景，未触碰 GPU0，未执行 Git 写操作。没有正式 Stage 1 绑定、Stage 1 seal 或 Stage 2 许可；真实终局评分未执行。

## 请主对话独立签发

共享存储脚本的干净检出 SHA 不匹配仍由共享所有者处理；本轮没有触碰第三项阻断。请先验证可复现检出，再按上方唯一候选 SHA 独立签发 Stage 1。完整 Stage 1 矩阵 seal 验收后，方可另行释放并绑定终局清单、签发 Stage 2。候选文件不再编辑。
