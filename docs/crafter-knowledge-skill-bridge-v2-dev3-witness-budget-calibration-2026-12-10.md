# Crafter 桥接 v2 · development-v3 见证预算校准（2026-12-10）

**第二版通过完整 CPU 合成开发门。** A／B／C／D 胜数为 **0／52／85／94**，每臂 96 局。C − B 为 **+33/96**，D − C 为 **+9/96**。D − C 在两根严格胜出。B/C/D 六槽各根资格保持 48/48，D 实际完成 96 次冻结 `wood_open → wood_refill` 调用，调用更新为零。两版分别完成 16 单元、384 局及独立 CPU 审计。 [第二版独立审计](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/independent-audit.json)

## 规则与边界

- 清单沿用已核验的 1,888 项开发场景及首帧身份，场景、种子、几何与四臂配对不变。终局目标与技能启动条件沿用原协议，实际单请求上限 12 步、单局物理上限 24 步。新增任务时钟在调用动作前核对余额，余额不足时拒止并单列 `task_time_budget`。附加时间单位与 `env.step` 分账。 [既有开发清单](../configs/crafter_knowledge_skill_bridge_v2_development_manifest_v2.json) · [任务时钟实现](../experiments/crafter_knowledge_skill_bridge_v2_dev3_witness_v1.py)
- 两版的阈值见证均用 10 个时间单位，每个动作计 1，进入公开草地的移动再计 1。第一版跨材质用 14／15 个时间单位，每动作计 1。第二版跨材质用 17–20 个时间单位，改变方向且进入公开沙地时再计 1。每根每档三局，四根合并后每个预置朝向在每档三局。同一场景的四臂共用时钟，冻结策略仍从原公开观测出发。 [第一版配置](../configs/crafter_knowledge_skill_bridge_v2_development_v3_cpu_witness_budget_v1.json) · [第二版配置](../configs/crafter_knowledge_skill_bridge_v2_development_v3_cpu_witness_budget_v2.json)
- 冻结模块来自已独立审计的 `detour-sequence`，原冷启学习率 `0.018`，先验 `0.018`，迁移 `0.010`。支持、资格、保持及优化回执按 SHA 原样引用。新进程重放这些回执来复核原资格和注册，再逐步回放新终局。两版的新工作均只实际执行合成终局，参数更新为 0。B/C 使用相同权重和注册模块，每根有 12 次可实执行的见证首请求分歧。A 原端到端资格每根 24/48，终局没有可用的 `chain`。 [冻结模块原审计](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-detour-v1/independent-audit.json) · [新终局复用复算](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/reuse-time-readback.json)

第一版分层胜数 C 为 46／39，D 为 46／48，C − B 为 +35/96，D − C 为 +9/96。D − C 逐根为 `[9, 0, 0, 0]`，只有一根严格胜出，未过门。随后在封存的开发轨迹上离线探索按公开瓦片和方向变化加计时间的规则。第二版选择单一沙地转向附加时间及四档均衡额度后，从 reset 实际重跑。独立可达性枚举确认，两版的 96 个布局都分别存在满足 B、C 机制路线及预算的解。枚举使用开发几何真值，仅用于可达性诊断，未进入策略、资格或评分。 [第一版独立审计](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v1/independent-audit.json) · [第二版可达性诊断](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/offline-feasibility.json)

## 第二版判定

| 臂 | 阈值见证 / 48 | 跨材质 / 48 | 合计 / 96 | 四根依序各 / 24 |
| --- | ---: | ---: | ---: | --- |
| A | 0 | 0 | 0 | 0, 0, 0, 0 |
| B | 38 | 14 | 52 | 15, 13, 12, 12 |
| C | 46 | 39 | 85 | 18, 21, 23, 23 |
| D | 46 | 48 | 94 | 24, 24, 23, 23 |

| 配对 | 逐根差值 | 净增 / 96 | 不退化根数 | 严格胜出根数 | 判定 |
| --- | --- | ---: | ---: | ---: | --- |
| C − B | 3, 8, 11, 11 | +33 | 4 | 4 | 通过 |
| D − C | 6, 3, 0, 0 | +9 | 4 | 2 | 通过 |

C 总数 85、D 总数 94，层内最低为 C 的 39/48。B/C/D 的 72 个原子候选均 48/48，四朝向全覆盖，硬违例为 0。D 的 96 次补木调用均成功，每根 24 次，合计 432 个实际环境步、523 个补木任务时间单位。D 有 2 局完成补木后因总时限未能完成整条链。回退调用为 0。`gate.passed`、`slot_qualification_passed` 均为 `true`。 [逐根、权重与调用账本](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/reuse-time-readback.json)

新时钟在同一批开发场景上探索并验证，独立性来自审计进程和冻结回放。新的草地与沙地计价属于合成任务规则，尚未在未见开发布局或原生 Crafter 验证。本轮产物范围为 CPU 校准，原生运行绑定未签发。正式 12 根、288 项正式身份载荷与中央托管目录零读取、零哈希、零环境构造。 [CPU 专属配置](../configs/crafter_knowledge_skill_bridge_v2_development_v3_cpu_witness_budget_v2.json) · [沙盒治理](crafter-knowledge-skill-bridge-v2-development-v3-governance-2026-12-10.md)

## 分列成本与 SHA256

| 新执行 | 虚拟试验 | 新 CPU 更新 | 虚拟环境步 | 任务时间单位 | CPU 墙钟秒，含独立审计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第一版终局 | 384 | 0 | 3,215 | 3,299 | 39.90 |
| 第二版终局 | 384 | 0 | 3,193 | 3,762 | 40.24 |
| 合计 | 768 | 0 | 6,408 | 7,061 | 80.14 |

冻结合格来源的历史非终局部分为 4,896 次虚拟试验、4,288 次 CPU 更新、28,404 个虚拟环境步，供两版审计复算，单独引用且不重复计为新执行。原生构造、原生步与原生参数更新均为 0。development-v2 及 recovery01 的原封存账本上界继续单列为 5,680 次试验 / 4,672 次更新 / 35,738 步。最终 CPU 回归为 55 通过、2 排除，排除项涉及正式身份检查。 [旧账与额度](crafter-knowledge-skill-bridge-v2-development-v3-governance-2026-12-10.md)

| 凭证 | SHA256 |
| --- | --- |
| [第二版时间约束配置](../configs/crafter_knowledge_skill_bridge_v2_development_v3_cpu_witness_budget_v2.json) | `019715478644c7eeab2c0e79e64c56a6bf509059f257bc95977f1a73a8b0ebb8` |
| [第二版固定输入](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/candidate.json) | `66f414088a2d8bd4b0cb5be7cb3c66befc2d3f91357a817c26576344a974443b` |
| [第一版 16 单元封存](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v1/units.json) | `79a426f03c7e582828b01b24ca6e85e84b7b132cadc5d45742373870c8a2e5e7` |
| [第一版独立审计](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v1/independent-audit.json) | `728ed4572d4bc44949a9e020f3370042bd933f16957b4e386d5e1b14162b2db8` |
| [第二版 16 单元封存](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/units.json) | `78c11216745099e7af7497a8e08c7018f3aaacc8586b7241fec0e9b151a739dd` |
| [第二版独立审计](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/independent-audit.json) | `e69ae139cc29f6b06dbe08d62c786fa6089221087841a71a79ba7e51a538869f` |
| [第二版完成凭证](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/completion.json) | `f8f57f37c186bd142662ad598abf18f9b4ece836fa4b9f6bddf7590cef536d3f` |
| [第二版复用与时钟复核](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/reuse-time-readback.json) | `98d10f4c953950b7e90a90e2d888e442cb6637289027da19bed16ddab6b845b4` |
| [第二版可达性诊断](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-budget-v2/offline-feasibility.json) | `df17ffd76dece1ca8e14b618608514a0fc54337f6ec05c7f9f87b6d893c41` |
| [最终 CPU JUnit](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-witness-regression-v2/junit.xml) | `cc1781c74539ec5e214d11627c4ec9cfac57461b8f178deb91ed7302b9dfbe1c` |
