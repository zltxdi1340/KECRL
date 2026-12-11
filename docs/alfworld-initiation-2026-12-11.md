# ALFWorld 专线立项与资源授权（2026-12-11）

ALFWorld 接替 RoboCasa365，承担 ICML 2027 的完整 Knowledge–Skill 双演化验证与外部基线主表。采用官方 `AlfredTWEnv`，从公开文本观测执行宏观离散动作。该后端与 ALFRED 家居任务对齐，论文将证据限定于 TextWorld 后端，3D 部署边界仍由 RoboCasa365 的既有诊断说明。LIBERO v3 负责连续视觉操作与等算力 SPT 算子选择，Crafter v2 及桥接 v2 负责像素观测下的知识纠错与神经技能衔接。冻结日程为 1/11 数据、1/14 摘要、1/22 全文。CausaLoom 已用的 MiniGrid/BabyAI、SGE 与 Meta-World 不纳入本轮主矩阵。 [ALFWorld 项目](https://alfworld.github.io/) · [官方后端配置](https://github.com/alfworld/alfworld/blob/master/configs/base_config.yaml)

## 命名空间与算力

- 专线命名空间为 `alfworld_kecrl_v1`。新增代码与文档限于 `src/environments/alfworld_*`、`experiments/alfworld_*`、`configs/alfworld_*`、`tests/test_alfworld_*`、`docs/alfworld-*`。运行产物分别写入 `results/alfworld-kecrl-v1/`、`logs/alfworld-kecrl-v1/`、`checkpoints/alfworld-kecrl-v1/`。
- 安装、虚拟环境与第三方数据使用 SSD 路径 `/home/zl202621/kecrl_ssd/KECRL/third_party/alfworld-20261211/`，显式配置 `ALFWORLD_DATA`。专线可使用 CPU 与物理 GPU1（UUID `GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`）。GPU0（UUID `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`）先留给 Crafter 至 12/13 收口，释放后纳入 ALFWorld 多种子队列。启动前按 UUID 核对设备。故障机械盘禁止访问。
- 批准开发区安装、适配、测试、配对冒烟与有界试跑，由专线自主推进。记录依赖、场景、种子、实际交互与恢复成本。正式评估前冻结角色、顺序、方法、噪声、预算及聚合口径，由独立只读评分进程重算。训练、开发校准、独立资格与留存测试和正式评估角色隔离。

## 方法与接口对等

沿用 `KnowledgeEvolutionV2` 的三值观测、Beta–Binomial 后验与非单调 Refine/supersede，复用 LIBERO 选定的 (K=0) 联合先验更新及独立资格门。参数化关系谓词为 `At(x)`、`Open(x)`、`Holding(x)`、`In(x,y)`、`Heated(x)`、`Cooled(x)`、`Cleaned(x)`、`Toggled(x)`，取值 `True / False / Unknown`。激活 `p_hold` 和按容器、电器类别划定的 `applicability_scope`，检验跨类别错误先验及其修正。

主表涵盖四类外部对照。STRIPS-RL 做符号算子归纳，MSGI/MTSGI 做 AND/OR 子任务图推断与迁移，Causal HRL 做因果分层控制，Reflexion/Unverified-Rule-Update 做无受控验证的经验规则更新。四类对照与 Static、K-only、S-only、Full 四臂共用谓词词表、三值检测器、总交互上限、低层策略学习器和观测权限。以引用和配置标明原方法与接口对等适配，明确采用同一家族中的哪个算法。Static 冻结初始知识与共享 SPT，K-only 只更新知识，S-only 只更新 SPT，Full 更新两者。四臂的独立 Module 资格与注册机会一致。

## 评测约束

- Table 1 直接报告总交互步数，并列出知识探针、训练、资格和复用核验。其他发生的环境交互也计入总账，注明评估交互及中断成本。
- 冻结同一组配对任务流，至少报告默认顺序以及逆序或事前固定的随机顺序。
- 在相同噪声种子与注入条件下报告 0%–20% 检测器假阳性曲线，对照三值 Unknown 拒止和二值检测。检测器噪声使用显式实验轴。
- 旧任务留存使用独立评估与冻结 Module。旧任务环境重置结果禁止用于选择模型、先验或 checkpoint。
