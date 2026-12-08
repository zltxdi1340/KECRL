# Crafter 桥接 v1 恢复执行绑定 v3（2026-12-08）

依据用户在 2026-12-08 的明确授权，Crafter 的剩余 18 个根臂单元可与同机进程共享物理 GPU0。设备须为索引 0、UUID `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，启动时显存已用 ≤40,000 MiB 且可用 ≥8,192 MiB。计算进程与利用率只作披露。监督器监测本任务进程树的退出、墙钟和原 RSS 上限。自身 CUDA OOM 或其他执行错误将停止运行并保留现场，禁止自动重试。 [v2 修复与谱系](crafter-knowledge-skill-bridge-v1-formal-recovery-binding-v2-2026-12-08.md)

沿用原 30＋18 拓扑、同设备确定性 FP32、每单元 900 秒、独立 CPU 审计 1,800 秒以及原冻结种子、角色、资格门和统计。恢复主阶段及外围监督墙钟从 16,200 秒增至 32,400 秒。恢复新增上限仍为 91,584 环境步、6,912 次更新；旧中断成本继续单列，最后一次资格试验记为未知。原正式目录及 v1/v2 文件保留原字节。 [中央恢复裁决](crafter-knowledge-skill-bridge-v1-formal-recovery-decision-2026-12-08.md)

启动回执和设备回执记录 `shared_gpu_coexistence: true`、授权 SHA、启动设备快照与结束回执路径。主进程退出后，监督器独占写入 `gpu-end.json`，记录实际结束设备快照。独立 CPU 审计核对两次快照谱系，并在正式报告中保存这两次快照。恢复 18 个单元的墙钟包含可能的共享卡竞争，仅用于报告执行成本。完整封存和独立审计后按原规则评分。

Crafter 专线从 `/data/zl202621/KECRL` 使用 v3 签发 SHA 启动。

```bash
scripts/with_storage.sh env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/zl202621/.conda/envs/kecrl/bin/python3.10 \
  -m experiments.crafter_knowledge_skill_bridge_v1_formal_recovery_v3 execute '<v3 签发 SHA256>'
```

[恢复执行绑定 v3](../configs/crafter_knowledge_skill_bridge_v1_formal_recovery_execution_v3.json) · [CPU 回归凭证](../logs/crafter-knowledge-skill-bridge-v1/formal-recovery03-cpu-tests.xml)
