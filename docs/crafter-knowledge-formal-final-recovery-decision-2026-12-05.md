# Crafter 终局硬中断恢复裁决

四个中断首根的部分观测仅作为故障证据，归档保留原位。四个根流均无终局终止回执，其余 26 根未启动。恢复从全新终局目录执行同一 30 根流，按原 8/8/7/7 分片使用相同场景、知识快照和固定执行器。原终局部分归档不并入终局封存，不换种子，不重跑知识阶段。裁决基于监督器故障、物理账本与阶段完整性，未读取终局任务得分。 [中央交接](crafter-knowledge-formal-central-handoff-2026-12-05.md) [前置核对](crafter-knowledge-formal-final-recovery-preflight-2026-12-05.md)

新结果目录为 `results/crafter-knowledge-formal-v2-native-20261203/run-recovery-v3/`。将原 knowledge seal 与知识归档复制到该目录，并按原索引复核文件 SHA，使恢复继续使用冻结 runner 和原独立评分入口。四份恢复 permit 的票据内容由冻结角色准入器确定，与各自原票据同 SHA。新执行绑定固定这四份许可的路径、原计划、同一 knowledge seal、监督入口及新输出目录。 [恢复执行绑定](../configs/crafter_knowledge_formal_final_recovery_binding_v3.json)

## 科学结果与实际资源账本

| 项目 | 恢复科学配额 | 单列中断账本 | 含中断的终局上限 |
| --- | ---: | ---: | ---: |
| 环境步尝试 | 23,400 | 227 | 23,627 |
| 显式 reset | 1,800 | 28 | 1,828 |
| 原生构造 | 1,800 | 28 | 1,828 |
| 受控重建 | 1,800 | 28 | 1,828 |

227 次中断尝试中，225 次确认完成，2 次无完成记录。按全部 227 次计费。基于阶段一实耗 93,600 步，含中断的全项目步数最多 117,227，低于 137,280 步硬上限。终局与全项目的实际 reset 包络各比原冻结表多 28 次，作为一次性技术恢复开销。单根 1,200 秒活动壁钟继续约束知识加恢复终局。四个中断首根各另列 130 秒的中断壁钟计账预留，依据首次监控和中断取证的时间窗口向上取整。预留不是已测得的活动秒数。

## 准入与封存

恢复使用已冻结的 Crafter Python、GPU 隐藏与四路 CPU 单线程配置。先用新绑定 SHA 做只读预检，后按同一绑定显式启动一次。新协调器在运行中监控进程状态与墙钟，四路退出后才核对终止回执和账本。封存要求原 30 根流均有新的终止回执。缺失回执保持现场并停止。完整技术故障回执仍交原预注册缺失规则处理。 [恢复监督入口](../experiments/crafter_knowledge_formal_final_recovery_v3.py)

独立评分许可继续等待新目录生成真实 `final-seal.json`，并核验恢复完成回执与含中断的实际成本。评分使用原预注册终点、对比和推断方法。 [预注册分析配置](../configs/crafter_knowledge_formal_analysis_v2.json)

本次中央预检已通过。恢复执行由 Crafter 专线在项目根目录用以下命令启动一次。

```bash
env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  scripts/with_storage.sh /home/zl202621/.conda/envs/kecrl/bin/python3.10 \
  -m experiments.crafter_knowledge_formal_final_recovery_v3 execute \
  --expected-binding-sha256 1bbc1efc524f8000e744c886661a37a1725bdc14508f2c6551cfccc19dae541b
```
