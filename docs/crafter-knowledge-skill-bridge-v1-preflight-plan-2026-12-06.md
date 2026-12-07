# Crafter 知识与技能桥接 v1 开发预检

2026-12-06。范围是可学性、独立资格、桥接私有 Skill Library 注册、真实调用和实际成本。48 小时从独占的真实启动回执起算。正式四臂仍待中央审阅。基础归档 `ef3b84b`。 [立项回执](crafter-knowledge-skill-bridge-v1-initiation-2026-12-06.md)

## 历史诊断与本次控制

- 10/5 的六任务诊断每任务 10 次契约检查通过、0 次目标成功。未训练策略因此无法注册，后续每任务 10 次请求都返回 `unavailable`。此次独立资格同时检查目标和硬契约，调用验证必须取得真实注册项并复算神经网络动作。 [旧资格与调用诊断](archive/crafter/crafter-module-pipeline-diagnostic-2026-10-05.md)
- 10/18 v1 的跨角色初始 RGB 重复源于不同 layout seed 复用材料坐标，规范化场景记录互斥仍有视觉碰撞。v2 消除了计划池的 RGB 碰撞，但把字典序材料排列按连续索引切池，角色内 seed 置换保留了角色间的几何偏差。终局树只占一个位置，source-support 与 target-support 树位置分布 total variation 为 1。已纠正的报告保留该分布下的 B−C 诊断，偏差对迁移效应的因果贡献未识别。此次在方向、距离和朝向联合层内配平，用旋转镜像规范化几何和实际首帧 RGB 同时拒绝冲突。 [旧角色分布审计](archive/crafter/crafter-spt-spi-formal-run-2026-10-18.md)

## 冻结技能、分区与资格

原子技能固定为在 9×9 安静受控房间中**采集一单位木材**，其公开输出可供后续木镐合成。公开采集条件为木材初值 0、health=9，RGB64 中沿四条基数射线的 1–3 格范围内有唯一可辨识树。Policy 使用 12 个公开瓦片匹配位和 6 个上一公开动作位。只允许四方向移动与 `do`。房间布局、绝对坐标、原生 semantic、原生原位状态和成就均不进入 Policy 输入或教师标注。原生安装仅由可信适配器执行，资格端交叉核对原生 `collect_wood` 成就增量 1 与公开 wood 从 0 变成 1。保持条件为 health=9、木材不减少且不消耗其他资源动作，最多 8 步。目标分歧、启动不可判定和异常提前结束保留为未知，健康与约束违反硬拒止。序列化的公开轨迹仅含 RGB、wood 和 health。 [资格与最小调用协议](../PROJECT_BIBLE.md#93-spi-到-module-的最小资格规则)

布局种子为 **20261206**。训练和资格分别完整覆盖四方向 × 三距离 × 四初始朝向的 48 个配对层，直达树的路径畅通，同层目标可达步数一致。独立调用 4 个布局覆盖四方向、距离 2，规范化几何与两个集合互斥。场景身份、seed 及包含树和非轴装饰的旋转镜像规范化几何共 100 个唯一值。原生首帧碰撞在动作前拒止并记未知。开发阶段的固定公开教师只用相对 RGB 与上一动作，训练采用种子 **2026120607**、18→32→5 的 Tanh MLP、FP32、全批 Adam、学习率 0.02。仅封存 **256 次更新的末点**，资格不参与模型或检查点选择。 [开发清单](../configs/crafter_knowledge_skill_bridge_v1_train.json) [资格清单](../configs/crafter_knowledge_skill_bridge_v1_qualification.json) [调用清单](../configs/crafter_knowledge_skill_bridge_v1_invocation.json)

| 阶段 | 布局／试验上限 | 环境步上限 | 更新上限 | 显式 reset／构造／重建上限，各 | 墙钟上限 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发采集及训练 | 48 | 384 | 256 | 48 | 600 秒 |
| 独立资格 | 48 | 384 | 0 | 48 | 360 秒 |
| 桥接注册 | 0 | 0 | 0 | 0 | 60 秒 |
| 独立调用 | 4 | 32 | 0 | 4 | 180 秒 |
| 合计 | 100 | 800 | 256 | 100 | 1,200 秒 |

资格固定 48 个有效试验。达标要求 Wilson 双侧 95% 区间下界 ≥0.80 且硬契约全过，上界低于 0.80 或硬契约违反为不合格，区间跨门或有效证据不足为未决。候选 SHA 在独立资格前绑定，前后参数摘要相等。通过后复用共享 `ImplementationContract`、SPI／Module 和 Skill Library 请求规范，只写桥接注册项。另启进程解析注册项，复算公开帧投影、封存 Policy logits 和 argmax，分别计入调用 forward 与复核 forward（各最多 32）。未通过时跳过调用，资格不回写 Knowledge。 [资格与调用入口](../experiments/crafter_knowledge_skill_bridge_v1.py)

## 白名单与 CPU 回归

协议 SHA256 为 `224ee1652cbc5e7a93f116a180f6fa7bcb62dc0174e73e190f9730cc830893d6`。闭包显式绑定 11 项专属入口、测试、只读共享合约与启动依赖，67 项 Crafter 原生 Python／YAML／PNG 文件及解释器与依赖版本。阶段读取权限按清单分配，阶段产物通过 SHA 传入，新增运行文件限于三个桥接前缀。程序对白名单内外的 Python 文件打开执行拒止。唯一的 v2 研究输入是原知识 seal，按立项 SHA 固定，最小历史视图成员集合为空。此开发阶段以 seal 绑定谱系，尚未将 v2 机制内容输入 Policy。 [显式白名单和预算](../configs/crafter_knowledge_skill_bridge_v1_protocol.json)

CPU 合成 **15 项通过**，覆盖角色隔离与几何互斥、观测字段过滤、完成及失败计费、硬预算、资格三态、失败与未决拒绝注册，以及已训练 CPU 神经网络通过合成资格后由独立注册进程进入调用闭环。白名单冒烟实际拒绝了训练入口读取资格布局。CPU 预检与合成回归合计 0 原生环境构造、0 原生 step、0 CUDA 上下文。 [测试入口](../tests/crafter_knowledge_skill_bridge_v1_test.py) [合成回归](../logs/crafter-knowledge-skill-bridge-v1/cpu-synthetic-final.xml) [绑定预检](../logs/crafter-knowledge-skill-bridge-v1/cpu-preflight.json) [白名单冒烟](../logs/crafter-knowledge-skill-bridge-v1/cpu-boundary-smoke.json)

真实入口按签发的 GPU0 UUID 检查物理索引、活跃计算进程、显存 ≤512 MiB 和利用率 ≤5%。检查通过后独占启动，训练、资格和调用各在新进程绑定 `CUDA_VISIBLE_DEVICES=GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe` 和逻辑 `cuda:0`，复核映射、FP32 与确定性设置。注册在 CPU 进程。父进程只需读取设备快照。日志、结果和候选权重分别写入 `logs/crafter-knowledge-skill-bridge-v1/`、`results/crafter-knowledge-skill-bridge-v1/` 和 `checkpoints/crafter-knowledge-skill-bridge-v1/`。

```bash
scripts/with_storage.sh env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/zl202621/.conda/envs/kecrl/bin/python3.10 -m experiments.crafter_knowledge_skill_bridge_v1 execute \
  224ee1652cbc5e7a93f116a180f6fa7bcb62dc0174e73e190f9730cc830893d6
```

## 后续四臂骨架（待审）

候选四臂按知识更新与技能演化各两个水平交叉。固定初始知识和固定技能适配、仅知识演化、仅技能演化、联合演化。四臂共享配对根流、公开动作、Policy 结构、固定规划器、独立资格规则、资源上限和隔离终局。固定技能适配采用同预算且不跨 SPI 更新 SPT 的规则，技能演化臂的 SPT 更新决策只消耗独立开发反馈。用途区分为机制取证、技能训练、资格、串联下游，资格反馈仅留在技能侧。建议的下游链以木材 Capability 为前置，接到独立木镐合成技能，按正交因素报告配对效应与交互。样本量、协议取证和多步下游预算留待中央科学冻结。

使用本轮单技能上限作容量保守量纲，4 臂 × R 根约需 `3,200R` 步、`1,024R` 次训练更新和 `4,800R` 秒串行协调上限，另加知识取证、其他技能及独立下游。可承担规模待真实 CPU/GPU 墙钟和资格结果后再估。当前依据为预算上限与 CPU 合成验证。
