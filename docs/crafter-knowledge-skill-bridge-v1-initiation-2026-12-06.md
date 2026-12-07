# Crafter 知识与技能桥接 v1 立项回执

2026-12-06 裁决。批准 `crafter_knowledge_skill_bridge_v1` 的 **48 小时开发预检**。先验证一个原子技能能否用公开观测训练出可执行的神经网络 Policy，并在独立未见布局上完成资格检查。通过时可在本桥接实验的独立 Skill Library 注册带证据的真实 Module，同时记录达到资格所需的交互、训练和墙钟成本。四臂桥接保留为后续待审阶段。Crafter v2 的原结果仍按固定执行器下的知识演化研究引用。LIBERO 已完成 source、validation 和一次性 held-out 对照，原 validation 继续门为未通过。 [Crafter v2 结果](crafter-knowledge-formal-final-results-2026-12-05.md) [LIBERO 三阶段归档](evidence/libero-v3-formal-archive-index-2026-12-06.json)

## 1. 独立命名空间与只读知识谱系

新协议、入口、测试和证据采用 `crafter_knowledge_skill_bridge_v1` 专属前缀。新运行的写入范围限于 `results/crafter-knowledge-skill-bridge-v1/`、`logs/crafter-knowledge-skill-bridge-v1/` 和 `checkpoints/crafter-knowledge-skill-bridge-v1/`。以显式白名单绑定代码与输入，拒绝旧实验路径写入和未登记输入。原 v2 归档闭包、共享核心、LIBERO 与 RoboCasa365 文件维持原字节。

唯一的历史研究输入是 Crafter v2 封存知识。只读入口固定为 `results/crafter-knowledge-formal-v2-native-20261203/run/knowledge-seal.json`，本次实测 SHA256 为 `c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003`，与签发记录一致。若需要解析其引用的知识视图，先在桥接协议中明确选定规则、路径和 SHA，再读取该知识所需的最小成员。原 v2 场景清单、交互轨迹和终局评分均在桥接输入白名单之外。资格成绩只进入桥接技能证据。 [知识封存凭证](../results/crafter-knowledge-formal-v2-native-20261203/run/knowledge-seal.json) [v2 归档索引](evidence/crafter-knowledge-formal-archive-index-2026-12-05.json)

## 2. GPU0 条件授权

2026-12-06 21:29（UTC+8）复检，物理 GPU0 显存占用 1,671 MiB、利用率 99%，有两个活跃计算进程，当前拒绝启动。CPU 上可先完成协议、合成回归和独立资格审计准备。

- GPU0 只分配给本预检的轻量策略训练和经绑定的推理。启动前确认 `nvidia-smi` 所报物理索引为 0、UUID 为 `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`、无活跃计算进程、显存占用 ≤512 MiB、利用率 ≤5%。
- 以 `CUDA_VISIBLE_DEVICES=GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe` 启动，验证进程仅见一张设备，逻辑 `cuda:0` 映射到该物理 UUID。记录设备快照、精度、确定性设置和运行 PID。设备繁忙、UUID 不符或运行边界对不上时保持停机。GPU1 由 RoboCasa365 专线协调。

## 3. 开发窗口、资格和交付物

专线在首次真实交互前落盘预检方案，并通过小型合成测试核对分区拒止、预算计数、资格失败与未决时的注册拒止。方案事前锁定一个原子技能、公开观测与动作接口、原生成功谓词、训练种子、训练和资格布局清单、封存权重规则，以及环境步、更新次数、资格试验数、墙钟上限和资格阈值。48 小时从首次真实预检的独占启动回执起算，且需在 12/14 三环境总关卡前提交报告。

训练和选择仅使用桥接开发布局。独立资格使用新生成、与所有开发布局互斥的未见布局。评估前封存唯一候选 Policy，冻结参数，由独立进程执行并核对公开可检测的目标、启动与保持条件、适用范围及资源约束。资格结果分为通过、不合格或未决。通过时仅在桥接命名空间注册候选 Module，登记策略 SHA、契约、适用范围及资格回执。另用独立调用验证注册条目确实驱动已审计的神经网络 Policy，调用成本单列入账。 [资格规则](../PROJECT_BIBLE.md#93-spi-到-module-的最小资格规则)

专线回交预检方案、合成回归、独立资格与注册凭证、实测环境步和墙钟成本，以及四臂可承担规模估算。预检结论限于该原子技能的可学性、资格、实际调用与成本。知识带来的增量收益、跨技能组合和双演化效果由后续四臂配对检验。收到专线报告后再决定是否签发四臂科学冻结与正式执行绑定。
