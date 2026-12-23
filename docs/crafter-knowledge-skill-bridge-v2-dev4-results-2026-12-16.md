# Crafter 桥接 v2 · dev4 原生开发结果

原生 16 单元和 384 局已封存并通过独立 CPU 完整性重放。**dev4 科学开发门通过。** 全量矩阵使用四条单线程 FP32 CPU 根流，CUDA 全隐藏。这四根均为开发根，正式 12 根及托管载荷继续隔离，未开始正式执行。

D 与 C 使用相同的知识、支持数据规则、48 次全批量 Adam 冷启（0.018）和任务时钟。D 唯一的实验干预是补木槽先独立资格认证冻结的旧木模块；扩域失败后只从本槽支持样本训练再验证，资格轨迹不进入训练。补木差异可能通过后续实际交接传播。四臂共用冻结的开发场景与公开当前观测；木模块支持期增加近树且已朝向的动作标签，资格与终局布局不变。

| 开发根/臂 | 见证 /12 | 跨材质 /12 | 总胜 /24 | 物理步 | 总更新 | 实际复用 /24 | 复用成功 | 回退次数 | 保持前、后 /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2026120801/A | 0 | 0 | 0 | 1,212 | 192 | 0 | 0 | 0 | 0/8, 0/8 |
| 2026120801/B | 9 | 6 | 15 | 2,260 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120801/C | 12 | 12 | 24 | 2,248 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120801/D | 12 | 12 | 24 | 2,288 | 240 | 24 | 24 | 0 | 8/8, 8/8 |
| 2026120802/A | 0 | 0 | 0 | 1,164 | 192 | 0 | 0 | 0 | 0/8, 0/8 |
| 2026120802/B | 9 | 4 | 13 | 2,237 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120802/C | 12 | 9 | 21 | 2,229 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120802/D | 12 | 10 | 22 | 2,290 | 240 | 24 | 24 | 0 | 8/8, 8/8 |
| 2026120803/A | 0 | 0 | 0 | 1,176 | 192 | 0 | 0 | 0 | 0/8, 0/8 |
| 2026120803/B | 10 | 2 | 12 | 2,237 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120803/C | 11 | 12 | 23 | 2,231 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120803/D | 11 | 12 | 23 | 2,291 | 240 | 24 | 24 | 0 | 8/8, 8/8 |
| 2026120804/A | 0 | 0 | 0 | 1,132 | 192 | 0 | 0 | 0 | 0/8, 0/8 |
| 2026120804/B | 10 | 2 | 12 | 2,221 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120804/C | 11 | 12 | 23 | 2,215 | 288 | 0 | 0 | 0 | 8/8, 8/8 |
| 2026120804/D | 11 | 10 | 21 | 2,273 | 240 | 24 | 24 | 0 | 8/8, 8/8 |

| 臂 | 见证 /48 | 跨材质 /48 | 合计 /96 | 梯度更新总数 | 平均每根更新 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 0 | 768 | 192.0 |
| B | 38 | 14 | 52 | 1152 | 288.0 |
| C | 46 | 45 | 91 | 1152 | 288.0 |
| D | 46 | 44 | 90 | 960 | 240.0 |

按开发根配对，以 96 局为每臂分母：
- **C-B：+39/96**；逐根 [9, 8, 11, 11]。
- **D-C：-1/96**；逐根 [0, 1, 0, -2]。

实际执行零更新复用且省去 48 次训练的根：4/4（[2026120801, 2026120802, 2026120803, 2026120804]）。−2/96 是预先规定的开发准入差值，不是基于置信区间的正式非劣效结论。

| 准入项 | 判定 |
| --- | --- |
| D 平均更新低于 C | 通过 |
| 独立完整性和接手覆盖 | 通过 |
| C−B ≥ +24/96 | 通过 |
| C/D 两层均 ≥39/48 | 通过 |
| B/C/D 旧木技能前后 100% | 通过 |
| D−C ≥ −2/96 | 通过 |
| 至少三根实际跨 SPI 复用且省 48 次更新 | 通过 |
| 四根六槽资格 | 通过 |

| 根/臂 | wood_open | wood_second | forge_wood | stone_far | wood_refill | forge_stone |
| --- | --- | --- | --- | --- | --- | --- |
| 2026120801/B | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120801/C | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120801/D | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120802/B | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120802/C | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120802/D | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120803/B | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120803/C | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120803/D | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120804/B | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120804/C | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |
| 2026120804/D | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) | 48/48 (passed) |

扩域首次资格与回退：
- 2026120801/D：首次扩域 48/48，Wilson 下界 0.9259；首次资格 48 局、392 步；回退训练 0 次。
- 2026120802/D：首次扩域 48/48，Wilson 下界 0.9259；首次资格 48 局、432 步；回退训练 0 次。
- 2026120803/D：首次扩域 48/48，Wilson 下界 0.9259；首次资格 48 局、432 步；回退训练 0 次。
- 2026120804/D：首次扩域 48/48，Wilson 下界 0.9259；首次资格 48 局、432 步；回退训练 0 次。

终局失败原因（来自冻结回执）：
- 2026120801/B：{'task_time_budget': 9}
- 2026120802/B：{'task_time_budget': 11}
- 2026120802/C：{'task_time_budget': 3}
- 2026120802/D：{'task_time_budget': 2}
- 2026120803/B：{'task_time_budget': 12}
- 2026120803/C：{'task_time_budget': 1}
- 2026120803/D：{'task_time_budget': 1}
- 2026120804/B：{'task_time_budget': 12}
- 2026120804/C：{'task_time_budget': 1}
- 2026120804/D：{'task_time_budget': 3}

| 成本口径 | 试验 | 梯度更新 | 环境步 |
| --- | ---: | ---: | ---: |
| 本轮 16 封存单元 | 5,280 | 4,032 | 31,704 |
| 首轮 A 中断尝试 | 88 | 192 | 1,212 |
| dev4 累计上界（含所有中断） | 5,368 | 4,224 | 32,916 |
| dev4 累计预留上限 | 5,560 | 4,416 | 75,324 |
| dev3 原生旧账（单列） | 5,283 | 4,288 | 31,356 |
| dev2 + recovery01 原生旧账上界（单列） | 5,680 | 4,672 | 35,738 |

首轮 GPU0 的 A 因漏导入中断，全部已开始操作均完成留证；修订绑定原样引用并计费，原结果未纳入 CPU 四臂对照。GPU0 复检仅余 2,342 MiB，第二份 GPU 绑定没有启动。CPU 首轮监督器在读到四份完整回执后误查 GPU 字段；版本化恢复保留并独立核验这四单元，只执行其余十二单元。16 个单元的进程耗时相加 2214.84 秒（四根并行，不是总墙钟）。独立 CPU 审计用时 63.38 秒，0 新增原生构造、物理步和更新。正式载荷读取与哈希均为 0。全量纯 CPU 合成演练胜数为 {'A': 0, 'B': 52, 'C': 85, 'D': 94}，耗时 111.47 秒，5,280 虚拟试验、4,032 CPU 更新、31,597 虚拟步，不与原生账相加。

| 索引 | SHA256 |
| --- | --- |
| [crafter_knowledge_skill_bridge_v2_development_v4_cpu_native_recovery_execution_v4.json](../configs/crafter_knowledge_skill_bridge_v2_development_v4_cpu_native_recovery_execution_v4.json) | `6c3f5f97527fb2ace4319d1f72552e25b0fbdefb57b7d1a5d0244671f8bf9e2c` |
| [completion.json](../logs/crafter-knowledge-skill-bridge-v2/development-v4-native-cpu-recovery01/completion.json) | `74cc0e4e6dc0318b014f18fe99be749789fa657d288852207f6f740426a85ee2` |
| [seal.json](../results/crafter-knowledge-skill-bridge-v2/development-v4-native-cpu-recovery01/seal.json) | `5db13457248f07447c5fd7f841324d8d5e32684870e1b690fd299b80440a2493` |
| [independent-audit.json](../logs/crafter-knowledge-skill-bridge-v2/development-v4-native-cpu-recovery01/audit/independent-audit.json) | `ada3a6f81a81dc37f6c878244c4c91ed2c69b239fff07f30378d48b499a78896` |
| [independent-audit.json](../logs/crafter-knowledge-skill-bridge-v2/development-v4-cpu-acceptance-v2/independent-audit.json) | `8b4b53d518ceaddc1ccff61d1a7208599d9921c8f05dd4003f6b4ff1e13bfc33` |
| [attempt-000001-interruption.json](../logs/crafter-knowledge-skill-bridge-v2/development-v4/attempt-000001-interruption.json) | `244ca135edde9c448871143d57c797ab72c1e064e884e1cb7cd5bd723fbd4086` |
| [cpu-regression.xml](../logs/crafter-knowledge-skill-bridge-v2/development-v4/cpu-regression.xml) | `ae4ccc814b5b9bf93d0217c27227db8eb0bfc8b784f5f83ac131bbdc78991ea8` |

开发结果满足申请门槛；正式 12 根需中央另签绑定，同时完成知识视图验签。
