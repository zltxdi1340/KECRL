# Crafter 知识与技能桥接 v1 真实开发预检结果

2026-12-06。固定原子技能“采集一单位木材”的唯一末点 Policy 在 **48/48 个独立未见布局通过资格**，Wilson 95% 区间为 **[92.59%, 100%]**，下界超过事前门槛 80%。桥接 Skill Library 注册 Module `module:crafter_knowledge_skill_bridge_v1:spi:1`。独立调用的四个新布局均采集成功，原生动作及证据经只读复核。适用范围为冻结的安静受控房间、可见单树、木材初值 0、健康 9、最多 8 步。 [开发预检与白名单](crafter-knowledge-skill-bridge-v1-preflight-plan-2026-12-06.md) [独立资格回执](../results/crafter-knowledge-skill-bridge-v1/recovery01/qualification/receipt.json) [注册回执](../results/crafter-knowledge-skill-bridge-v1/recovery01/register/receipt.json)

## 首发故障与调用回执恢复

- 原 GPU0 门禁通过后，首次启动在 checkpoint 父目录创建前置遗漏处退出。训练进程未初始化 CUDA、未构造环境、未执行 step 或更新。恢复保留该现场与原窗口起点，使用同一科学协议和独立 `recovery01/` 子目录，重新检查 GPU0 后启动。训练、资格与调用各由独立进程执行，设备回执均验证逻辑 `cuda:0` 对应 `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，FP32，确定性算法，线程设置为 1。 [启动恢复说明](crafter-knowledge-skill-bridge-v1-bootstrap-recovery-2026-12-06.md) [恢复独占启动](../logs/crafter-knowledge-skill-bridge-v1/recovery01/launch.json)
- 原调用进程完成四次注册请求、8 次原生 step 和 8 次原网络动作复算，随后在最终回执分支因计数器属性误用退出。保留原 `technical_stop` 完成记录和调用日志。该分支的前置条件为四条轨迹都达到原生与公开目标且对应同一 Module。独立 CPU 读回核对原计费、公开轨迹与 SHA，分别复算每个场景的移动和采集动作。4/4 两步公开转移均一致，读回另用 8 次 CPU 前向与 1.43 秒，新增原生环境步、构造、reset 和更新均为 0。调用凭证采用这个只读恢复报告，原调用终止回执缺失。 [原调用日志](../logs/crafter-knowledge-skill-bridge-v1/recovery01/invocation/worker.log) [原协调进程回执](../results/crafter-knowledge-skill-bridge-v1/recovery01/completion.json) [独立调用读回凭证](../results/crafter-knowledge-skill-bridge-v1/recovery01/invocation-readback01.json)

## 资格、隔离与成本

开发用 112 条环境转移生成教师标签，完成固定的 256 次全批 Adam 更新。末点是唯一候选，训练损失从 1.553128 降至 0.000349。资格进程加载同一 SHA，核对参数前后摘要及公开目标与原生成就，48 次有效试验均通过，硬契约违反、未知及失败均为 0。100 个实际首帧 RGB SHA 全部不同，训练、资格与调用几何互斥。已从公开帧复算开发和资格的 Policy 输入并核对物理账本。 [训练回执](../results/crafter-knowledge-skill-bridge-v1/recovery01/train/receipt.json) [唯一封存权重](../checkpoints/crafter-knowledge-skill-bridge-v1/recovery01/train/policy.pt)

| 阶段 | 试验 | env.step 尝试／完成 | 显式 reset | 构造 | 受控重建 | 参数更新 | 其他前向 | 墙钟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 开发采集与训练 | 48 | 112/112 | 48 | 48 | 48 | 256 | 训练批次包含于更新 | 37.64 秒 |
| 独立资格 | 48 | 112/112 | 48 | 48 | 48 | 0 | 112 次 GPU | 14.34 秒 |
| 注册 | 0 | 0/0 | 0 | 0 | 0 | 0 | 0 | 计入协调器墙钟 |
| 独立调用 | 4 | 8/8 | 4 | 4 | 4 | 0 | 8 次 GPU 推理及 8 次 GPU 复算 | 计入协调器墙钟 |
| CPU 调用读回 | 0 | 0/0 | 0 | 0 | 0 | 0 | 8 次 CPU | 1.43 秒 |
| 实际合计 | 100 | **232/232** | **100** | **100** | **100** | **256** | 128 次 GPU、8 次 CPU，另计训练 | 恢复协调器 60.83 秒，CPU 读回另列 |

构造、显式 reset、受控重建分别各有 100 次内部 World.reset，单列计账。初次失败的物理成本为 0。实际 232 步低于 800 步上限。恢复协调器墙钟来自独占启动时间至原完成记录落盘，包含注册与调用阶段。调用末端异常使单独阶段的精确活动壁钟缺失。全程保留原候选与知识 seal，资格与调用证据只进入本桥接命名空间。 [首轮现场回执](../results/crafter-knowledge-skill-bridge-v1/completion.json)

## 四臂容量估算与交接

以一次预检的实耗作单技能工作量标尺，四臂每个配对根约 **928 步、1,024 次更新、243.3 秒串行协调墙钟**，另约 5.7 秒 CPU 读回。10 个配对根约 9,280 步、10,240 次更新、0.68 小时串行协调；30 根约 27,840 步、30,720 次更新、2.03 小时。若每次用满本预检 1,200 秒协调器配额，30 根四臂需 40 小时、96,000 步。实际 GPU 可用窗口、正式重复数和新增知识取证、多技能训练及组合终局的成本尚待复核。此次结果支持该原子技能在预设范围内的可学性、资格和调用。后续四臂的知识增益、技能演化与组合效果待中央科学冻结。

| 证据 | SHA256 |
| --- | --- |
| [恢复执行绑定](../configs/crafter_knowledge_skill_bridge_v1_recovery01.json) | `414075668f29015a16a5a3bf0aaa80d20bb96f3c5774bb3a8852997d0e14bea8` |
| [唯一候选 Policy](../checkpoints/crafter-knowledge-skill-bridge-v1/recovery01/train/policy.pt) | `2bcca24494ab214a828441ed4a15546bbec1354b8d2797d35c22d1fdcb17423e` |
| [独立资格](../results/crafter-knowledge-skill-bridge-v1/recovery01/qualification/receipt.json) | `9a7e28888785c379a20c9d57a0f8b2cddca4d573e1b69dd51c28d27283622fa6` |
| [桥接注册](../results/crafter-knowledge-skill-bridge-v1/recovery01/register/receipt.json) | `b85dfadf0d3e23113273c4aa7a8a73928a57cf33f7bb5fb76424585c8eec532e` |
| [调用离线读回](../results/crafter-knowledge-skill-bridge-v1/recovery01/invocation-readback01.json) | `b9cac6cfb328cf646abfcd50173a8ead482ac843c13e37428dec7732db9705ef` |
| [调用只读输入绑定](../configs/crafter_knowledge_skill_bridge_v1_invocation_readback01.json) | `f44d7fd2261a1277f255d911ed323746874882c332eb497cf1d9e17e60692685` |

交主对话复核四臂科学冻结与后续执行范围。本轮交接通过共享工作区完成。
