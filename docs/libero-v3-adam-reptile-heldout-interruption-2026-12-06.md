# LIBERO Adam-Reptile held-out 盲测中止记录（2026-12-06）

闭环监督器在 4,800 秒墙钟上限触发停止。540 条计划轨迹中，405 条已逐条落盘，余 135 条。完整独立评分进程尚未启动。本次只读核对没有计算部分成功率或臂间差值。原 validation 继续门裁决仍为未通过。 [一次性盲测裁决](libero-v3-adam-reptile-heldout-decision-2026-12-06.md) [原 validation 结果](libero-v3-adam-reptile-validation-results-2026-12-05.md) [监督器停止回执](../logs/libero-v3-adam-reptile-heldout-20261206-v1/eval-gpu1-real/stopped.json)

经授权，CUDA 和 EGL 共用物理 GPU1，EGL 索引为 0。评估启跑时该设备占用 26 MiB，无计算进程。运行期间另一计算进程进入同一设备，随后归档速度下降。监督器记录的停止原因为墙钟超限。 [评估绑定](../configs/libero-v3-adam-reptile-heldout-eval-gpu1-binding_v2.json) [设备准入回执](../results/libero-v3-adam-reptile-heldout-20261206-v1-eval/eval-started.json)

## 训练和归档核对

- A、C′、R 共 27 个目标 Policy 各完成 500 次更新，总计 13,500 次。沿用六份已审计的 C′/R 源检查点，新增源更新为 0。真实适应耗时 84.842 秒，独立 CPU 训练审计耗时 9.517 秒，9,340 项核对通过。 [训练审计](../results/libero-v3-adam-reptile-heldout-20261206-v1/train/independent-audit.json)
- 已落盘的任务覆盖为 task5 180/180、task8 180/180、task9 45/180。405 份归档 SHA 均与日志相符，索引与冻结顺序的前 405 项逐条一致，265 次同初态 reset 摘要比对一致。 [只读核对回执](../logs/libero-v3-adam-reptile-heldout-20261206-v1/eval-gpu1-real/partial-archive-integrity.json)
- 已归档轨迹合计 95,288 个物理步，其中包括 2,025 个稳定化步。中止时 task9、seed 2026120401、R 的初态 25 已获准执行，预留上限 305 步，实际完成步数未落盘。上述 95,288 步为可核验下界。已归档账本中参数更新和 HDF5 读取均为 0。 [逐条索引](../results/libero-v3-adam-reptile-heldout-20261206-v1-eval/eval/episodes.jsonl) [进度账本](../results/libero-v3-adam-reptile-heldout-20261206-v1-eval/eval/progress.json)

原绑定按约定停止，现场保留。补齐同一矩阵剩余 135 条需要另行授权的恢复绑定，新增物理步上限为 41,175。完整 540 条独立审计通过后方可汇报三臂盲测结果。
