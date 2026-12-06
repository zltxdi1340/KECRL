# Crafter 正式 v2 知识阶段执行与独立审计

2026-12-03。正式知识阶段 **30/30 根流封存，独立只读完整性审计通过**。四路原生 CPU 分片为 8/8/7/7，各路退出码均为 0。技术故障和缺失根流均为 0。执行覆盖 `initialization`、`acquisition`、`confirmation`，参数更新数为 0。终局载荷读取数为 0，`final_downstream` 处于封存状态。知识效应和下游表现的评分待中央另行授权。

## 执行与实际成本

按中央注册册原样启动四份知识许可，使用 `scripts/with_storage.sh` 和绑定的 `/home/zl202621/.conda/envs/kecrl/bin/python3.10`。四路使用 `CUDA_VISIBLE_DEVICES=""`，`OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 和 `MKL_NUM_THREADS` 均为 `1`。北京时间 2026-12-03 16:08:07 启动，2026-12-03 18:12:10 进入独立审计，2026-12-03 18:17:05 写入阶段完成回执。闭包外监督脚本按 20 秒采样物理账本与退出码。退出用时为首次观测上界。[阶段注册册](../configs/crafter_knowledge_formal_stage_registry_v2.json) [启动记录](../logs/crafter-knowledge-formal-knowledge-run-20261203-v2/launch-receipt.json) [监控日志](../logs/crafter-knowledge-formal-knowledge-run-20261203-v2/progress.jsonl)

| 分片 | 已封存／计划 | 上层 env.step | 显式 reset | clone | 探针对 | 首次观测退出（秒） |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 8／8 | 24,960 | 2,392 | 21,216 | 1,144 | 7442.86 |
| 1 | 8／8 | 24,960 | 2,392 | 21,216 | 1,144 | 7442.86 |
| 2 | 7／7 | 21,840 | 2,093 | 18,564 | 1,001 | 6680.73 |
| 3 | 7／7 | 21,840 | 2,093 | 18,564 | 1,001 | 6680.73 |
| 合计 | 30／30 | 93,600 | 8,970 | 79,560 | 4,290 | — |
| 冻结上限 | 30 | 113,880 | 8,970 | 85,800 | 4,290 | 9,600／分片 |

初始化、取得、确认分别消耗 23,400、14,040、56,160 次上层 step。独立账本确认每次上层步对应 1 次原生 step 和 1 次 World tick。原生构造 8,970 次，受控重建 8,970 次。构造、显式 reset 和受控重建各发生 8,970 次内部 World.reset，单列计账。每根活动壁钟为 758.07–1027.14 秒，均低于 1,200 秒。

## 独立审计及阶段产物

独立 CPU 进程通过冻结入口 `experiments.crafter_knowledge_formal_central_authorization_v2 --stage knowledge-audit` 完成审计，用时 294.56 秒，上限 1,800 秒。审计核对了四份许可、30 份根流回执、108,750 个根流索引文件条目、共同 K0 的三份副本、物理账本及 Knowledge v2 认证与可恢复谱系。实时监控、根流回执与独立审计的物理成本一致。审计原生构造和原生 step 均为 0。已复核 119 项源码及运行依赖、3 项中央补充文件、四份知识 permit 和阶段绑定 SHA。

| 产物 | SHA256 |
|---|---|
| [执行绑定](../configs/crafter_knowledge_formal_execution_binding_v2.json) | `643c544b3fa27e4d6dc0fbeac89992f168d34e9e1e86b3b08d2ea8db942742ae` |
| [角色清单承诺](../results/crafter-knowledge-formal-v2-native-20261203/manifests/commitments.json) | `2ccac34db264d281012b2f25b80c8a60ed1a41cf0d338598c7a3c38d4c44f9a9` |
| [全局 knowledge seal](../results/crafter-knowledge-formal-v2-native-20261203/run/knowledge-seal.json) | `c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003` |
| [阶段独立审计回执](../results/crafter-knowledge-formal-v2-native-20261203/knowledge-stage-audit-v2.json) | `4c1faa867edbba70d4c6714eab86591899fcebcecd43ce55c7f30d3e3f993e57` |
| [阶段一产物清单](../results/crafter-knowledge-formal-v2-native-20261203/knowledge-stage-artifact-inventory-v2.json) | `d4b70c5a2cea76255844d02ad79337bd320d963415eaea949cefccd170ce0c13` |

原始根流归档位于 `run/knowledge/<root_seed>/`。产物清单按根流列出 `receipt.json`、`index.json`、知识快照、K0 与演化核心、探针档案和任务记录的路径及摘要。完整物理日志和 RGB 证据由对应根流索引定位。[阶段一产物清单](../results/crafter-knowledge-formal-v2-native-20261203/knowledge-stage-artifact-inventory-v2.json) [独立审计日志](../logs/crafter-knowledge-formal-knowledge-run-20261203-v2/knowledge-audit.log)

中央复核使用同一 knowledge seal 和独立审计 SHA。当前阶段状态为 `complete_pending_central_final_permit`。终局执行许可由中央签发，评分许可待终局封存后另行签发。 [中央许可契约](crafter-knowledge-formal-grants-results-2026-12-03.md)
