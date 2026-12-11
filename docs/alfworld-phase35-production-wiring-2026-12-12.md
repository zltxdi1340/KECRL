# ALFWorld Phase 3.5：生产接口验收（2026-12-12）

**等待中央绑定与签发，不启动正式矩阵。** 延续 [Phase 3 验收](alfworld-phase3-production-readiness-2026-12-12.md)。旧冻结及其实验源码、共享核心保持原样。本轮不枚举、不读取最终目录或载荷；实际 GPU 工作只使用指定 GPU1。

## 三个生产入口

| 接口 | 固定行为 |
| --- | --- |
| `alfworld_kecrl_v3_production.py` | 统一接收方法、种子、顺序、FP 档和中央绑定；八臂共享 v3 SAS 缓存、隔离 CPU worker、GPU1 在线采样策略与优化器。仅方法指定的知识、SPT 或高层对照规则不同。角色分项共同计入 48,000 步。每槽训练阶段最多使用 400 复用步，另保留全程 7,200 步终局预算。 |
| `alfworld_kecrl_v3_scorer.py` | CPU-only。核验候选/中央绑定、独立 seal 索引和全部 115 个完整训练 seal 后才打开最终清单。仅恢复封存规则和只读 Module，原生在线/终局视图成对执行，再独立复算总交互并用旧评分器聚合指标。没有新学习、重测选模或向训练回写。 |
| `alfworld_kecrl_v3_supervisor.py` | 精确 UUID 掩码、GPU1 独占锁、CPU worker ≤32、整进程组看门狗。训练、续跑和 CPU 终局评分共用每种子配置 4,800 秒及矩阵累计 576,000 秒的持久时钟；未结算异常保守保留预留时间。只恢复已校验 SHA 且审计收口的槽；残缺槽归档并阻止自动重跑。终局评估每格最多启动一次，异常须独立核对。 |

训练 worker 只回传脱去原始状态描述的公共 detector 视图。0/5/10/20% 注入进入在线规划、动作采样和反馈更新；二值对照只在决策时把 Unknown 当作 False。探针使用绑定场景的干净对照回执，资格也使用独立干净视图；普通执行失败不会提交给 Knowledge。正式 K-only/Full 的 V2 探针可进入 bank；开发探针只验物理执行、分流与计账。Causal HRL 使用自己的干预规则，不接入 KECRL 的 Knowledge Bank。

## 中央绑定契约

- 中央 JSON 使用 `alfworld-v35-central-binding`、`status=authorized`、`freeze_sha256`、`runs` 和 `sealed_final_manifest={path,sha256}`；候选冻结保持未授权，不内嵌最终清单。训练只检验最终引用的字段，不访问它指向的文件。
- `runs` 的键为 `方法:种子:顺序:FP:检测器`（FP 用 `g` 格式，例如 `0.2`）。每个键映射任务 ID 到 `{training, qualification, probe, reuse}`；同一 seed 在所有格的绑定必须一致。训练/复用条目含 `game,sha256`；资格按技能族列三个独立楼层，各条目另附 `recipe`（公开前缀、start/hold、target、参数绑定、scope）；探针条目另含 `prefix,object_id,appliance,action`。每条只在自己的角色下验 SHA 后打开。
- 未签发前没有任何正式启动。全部席位封存后，独立方提交 `cell → {path,sha256}` 的 seal 索引及单独 SHA，再提交按 seed/任务分组的最终条目（每任务位五个独立游戏路径）。新评分器既不自行搜寻场景，也不补齐或替换漏绑行。

## 复验结果

- GPU1 开发联调 **32 个交叉格 + 4 个 Full 二值对照格**（同一冻结种子 2026121102；P0/H0 两槽；0%/20%；正/逆序），每格上限 200 步，实际 **56–81 步**。独立 CPU 评分审计合计 **2,468**：探针 224、训练 1,051、资格 0、开发复用阶段 1,193。16 对开发探针均产生可见反例，**不写正式 bank**。0% 档 **0/54,156**，20% 档 **10,362/49,937 = 20.75%**；轨迹分岔后分母随观测变化，不能当作独立样本。观察到 1,051 次目标更新及 22 次来源联合更新。
- Full 逆序 20% 二值格在第一个槽边界停止并恢复；并行测试另用两个实际 CPU worker 检查配对回执。**50 项相关 pytest 全通过**，覆盖 V2 回执生成与恢复、资格清单注入（夹具）、未封存拒止、合成终局账本以及 80 分钟/160 小时看门狗。未运行可能触碰其他专线或保留集的全库测试。Phase 3 的四技能族原生资格仍是前置证据，本轮开发集冒烟不打开资格分区。
- 证据：`results/alfworld-kecrl-v1/phase35-smoke-2026-12-12.json`、`logs/alfworld-kecrl-v1/phase35-independent-audit.json`、`logs/alfworld-kecrl-v1/phase35-regression.log`。这些是接口联调，不是八臂正式效果、终局评测结果或新的满预算耗时承诺。

唯一候选及其最终 SHA 见 [正式执行绑定申请](alfworld-formal-execution-request-2026-12-12.md)。
