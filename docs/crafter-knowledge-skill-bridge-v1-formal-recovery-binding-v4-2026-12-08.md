# Crafter 桥接 v1 最后一个单元的恢复绑定 v4（2026-12-08）

按预注册矩阵保留 47 个已封存单元，含原运行 30 个及 v3 补跑 17 个。仅从单元起点运行 `2026120712/C`，输出、日志和检查点写入新的 `formal-v1-recovery02/`。两个中断现场以及既有 v1、v2、v3 绑定保留原路径和字节。 [v3 中断交接](crafter-knowledge-skill-bridge-v1-formal-recovery-interruption-2026-12-08.md) · [机器索引](evidence/crafter-knowledge-skill-bridge-v1-formal-recovery-interruption-index-2026-12-08.json)

使用已授权的共享物理 GPU0，索引 0、UUID `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，已用显存 ≤40,000 MiB 且可用显存 ≥8,192 MiB。保持确定性 FP32、布局和种子、配对首帧、资格门及每单元 900 秒。恢复主阶段监督上限 1,800 秒，独立 CPU 审计上限 1,800 秒。新回执与审计保留共享运行授权及启动和结束设备快照。v3 的结束快照因重启缺失，保留其启动凭证并显式记录缺失原因。 [共享卡授权](crafter-knowledge-skill-bridge-v1-formal-recovery-binding-v3-2026-12-08.md)

| 计费口径 | 环境步 | 参数更新 |
| --- | ---: | ---: |
| 47 个完整单元实际成本 | 46,084 | 13,728 |
| 原中断 B 单元可证下界 | 896 | 240 |
| v3 中断 C 单元可证下界 | 463 | 144 |
| 本次启动前全项目可证下界 | 47,443 | 14,112 |
| 新增硬上限 | 5,088 | 384 |
| 含两次中断与最后一个单元的全项目保守上界 | 61,348 | 14,880 |

第一次中断的 `wood_refill` 第 48 次资格试验执行与终止状态未知。第二次中断的开发 reset 序号 454 仅见开始，完成状态未知。两次中断成本均独立列账，整单元预留涵盖两处未知尾部。终点按 48 个完整单元计入。最后一个单元封存后，独立 CPU 审计核验三来源的 SHA、账本、资格、动作和配对首帧，再执行原 C−B 和 D−C 预注册统计。

Crafter 专线从 `/data/zl202621/KECRL` 使用 v4 签发 SHA 启动。

```bash
scripts/with_storage.sh env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/zl202621/.conda/envs/kecrl/bin/python3.10 \
  -m experiments.crafter_knowledge_skill_bridge_v1_formal_recovery_v4 execute '<v4 签发 SHA256>'
```

[恢复绑定 v4](../configs/crafter_knowledge_skill_bridge_v1_formal_recovery_execution_v4.json) · [CPU 回归凭证](../logs/crafter-knowledge-skill-bridge-v1/formal-recovery04-cpu-tests.xml)
