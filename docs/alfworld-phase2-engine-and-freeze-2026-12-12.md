# ALFWorld Phase 2：引擎与协议锁定（2026-12-12）

**边界：锁定正式实验设计，不签发正式执行。** 本轮只用开发路径、独立资格校准和知识获取校准，不打开最终场景。共享 Knowledge/Skill 核心、其他环境和 Git 均未修改。延续 [Phase 1 报告](alfworld-setup-and-protocol-v1-2026-12-11.md)。

## 已接通

- **规划与知识。** 适配器在导入 ALFWorld 前默认设定仓库内 `ALFWORLD_DATA`；显式错误路径仍拒绝。规划器以公开事实回溯参数化目标，按容器/电器类别筛机制，检查启动与保持条件，并在真实执行前后复核。闭门热/冷有独立 V2 证据入口，旧先验反例与派生候选的新证据分别计票；失败和 Unknown 只进入技能或外部对照，不作为 KECRL 的世界规则反例。宏观动作窗口不支持连续时间必要性结论。
- **技能与资格。** 共用 256 维哈希特征和两层 128 单元 PyTorch 动作评分器。开发冒烟使用可复现的公开规划提案和采样动作混合：成功提案做正权重模仿，采样动作按实际公开子目标反馈更新。K=0 将已结束任务的同族来源等权合并，仅更新下个 SPI 的先验，不重置旧任务选模。资格先提交权重 SHA，再用独立场景运行；通过者写入只读、按 SHA 寻址的 Module 文件。
- **八臂低层对等。** Static、K-only、S-only、Full 共用资格与执行路径；外部对照分别实现符号算子归纳、MTSGI 式 AND/OR 图迁移、公开对照干预与选项值更新、以及无验证经验规则更新。它们是接口匹配的工程适配，不是原论文的逐项复现，也没有产生 SOTA 结论。
- **只读审计。** 独立评分进程重算四类交互账本，核验角色、候选提交、原生步回执、Module SHA、旧开发游戏重复训练和最终快照配对。仅当持有授权冻结文件、独立提交的日志及最终场景清单时，才接受正式评分。未评分时 Final Success、Online Retention 与 Forgetting 使用 `null`，不以开发数据填补。

## 验证与逐臂账本

CPU 回归 **33 项通过**（27 项 ALFWorld、6 项共享技能回归）；原生冒烟在取消 `ALFWORLD_DATA` 后仍能通过。GPU1 经 UUID 独占可见，PyTorch `2.6.0+cu124` 在其上通过张量运算及八臂更新。独立 CPU 评分器再次逐臂审计成功。

| 方法 | 探针 | 训练 | 资格 | 复用 | 总步数 | 秒 | 五种子满预算外推（小时） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 0 | 96 | 2 | 2 | 100 | 40.89 | 27.26 |
| K-only | 48 | 96 | 2 | 2 | 148 | 56.20 | 25.31 |
| S-only | 0 | 96 | 2 | 2 | 100 | 40.81 | 27.20 |
| Full | 48 | 96 | 2 | 2 | 148 | 57.10 | 25.72 |
| STRIPS-RL | 0 | 96 | 2 | 2 | 100 | 40.85 | 27.23 |
| MTSGI | 0 | 96 | 2 | 2 | 100 | 41.17 | 27.45 |
| Causal HRL | 48 | 96 | 2 | 2 | 148 | 57.09 | 25.72 |
| Unverified-Rule-Update | 0 | 96 | 2 | 2 | 100 | 40.91 | 27.28 |

总计 **944 步**：探针 144、训练 768、资格 16、复用 16；最终场景重置 **0**。每臂在一个留出的校准楼层通过两个导航候选的资格测试，并各完成两次导航复用；每臂另有一次训练期原生任务成功。S-only/Full 各执行一次 K=0 联合更新（两份同族来源）；K-only/Full 用三个获取楼层的闭门加热对照拒绝旧命题，并用其后两个楼层确认派生候选。该确认只适用冒烟阈值（`n_min=1`、置信度 0.5；正式为 6、0.95），不迁移至正式 Knowledge Bank。外部四臂分别有 26、49、52、49 次高层更新。上述均为链路见证，不是跨场景胜率或算法优劣比较。

复核命令（不写入已有证据）：

```bash
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 scripts/with_storage.sh third_party/alfworld-20261211/.venv/bin/python -m experiments.alfworld_kecrl_v1_evaluator results/alfworld-kecrl-v1/phase2-gpu1-smoke-2026-12-12.json
```

## 正式设计与资源外推

冻结设计保留五个种子、六类十二任务位、正/逆序及 0/5/10/20% 噪声，共 23 个实验配置（115 次配对运行）。每运行最多 48,000 步，逐位上限为 400 探针、2,000 训练、600 资格、1,000 复用；其中 7,200 步留给终局与留存配对评分，不可挪给训练。对热/冷开放机制，预留 13 个互斥获取楼层，可划分至少 6 个反例楼层和 6 个独立派生候选证据楼层；这是目录覆盖，不代表已取得有效证据。重新分配后每任务位至少 5 个开发楼层、3 个资格楼层；剔除本阶段校准所用的获取楼层和资格楼层。

本轮串行端到端 **375.02 秒 / 944 步**。按满预算比例外推，五种子单配置 **25.3–27.5 小时**；全矩阵按加权平均吞吐约 **609 小时**。该外推包含冒烟中的换场、原生加载与更新，但不是正式运行承诺，不能与 Phase 1 的纯环境吞吐混用。不适合直接用单工作进程排满矩阵；应先测量角色内环境加载复用和 CPU 并行方案。

正式运行仍缺：覆盖 12 位的生产调度器、四个技能族的多场景原生资格、其他作用域与冷处理证据、完整噪声路径及独立最终执行清单。冻结文件明确拒绝提前评分；不能把 3 个校准位置的一次联调等同于双演化主结果。

## SHA-256

[冻结文件](../configs/alfworld_kecrl_v1_formal_freeze.json) 另含共享只读依赖的完整哈希映射。

| 文件 | SHA-256 |
| --- | --- |
| `src/environments/alfworld_kecrl_adapter_v1.py` | `60031f2629f61e802afcef23c4af001d999aa3c1494f536d2a75fd4b9b93078f` |
| `experiments/alfworld_kecrl_planner_v1.py` | `1b80ddb2ef9a4fb013a05316017c44487ff95062e90a83924b1f8b1b1f1e90a9` |
| `experiments/alfworld_kecrl_skills_v1.py` | `25930a58beb84b53e33dc2e07ef203a8dad820020cae87199cc31d72fa5fb66a` |
| `experiments/alfworld_kecrl_baselines_v1.py` | `4d9d59e3afad0b9e91ecd97fd8100745b916fa84ab0281086ccf7dec7463b240` |
| `experiments/alfworld_kecrl_v1_engine.py` | `c0d8e93eb27fab765b7c680f5ca168e1a4183bd052ea82f14f619c0083aeffc6` |
| `experiments/alfworld_kecrl_v1_gates.py` | `6aad32fdf7dca64f6386a1e8a46bfdb25a9efb8424c3f0faa53b27403882da86` |
| `experiments/alfworld_kecrl_v1_evaluator.py` | `68c694101f40bd3700d4876ac7d5f3af01e601c1219446e1edebc4a57e92658b` |
| `experiments/alfworld_kecrl_v1_freeze.py` | `76d53f3f3217373289ab2d3ce6b0a5847e9e531da0db4221f68222703e5a6f75` |
| `tests/test_alfworld_kecrl_v1.py` | `590bde216a871fb18bf4984f95fbc6abd6ecfaba1009dac22099e07894df754b` |
| `configs/alfworld_kecrl_v1_phase2_requirements.lock` | `b629a538fdbd08f822833a5d79f0258722c8656ba4905e053dff5e229af6e8dd` |
| `configs/alfworld_kecrl_v1_formal_freeze.json` | `a91a1a0397e6e00e19d7ec4279501d4b8645453e8c2dd810baada1f515629ec3` |
| `results/alfworld-kecrl-v1/phase2-gpu1-smoke-2026-12-12.json` | `9a9dd93228ea622f66d2799ea20205a4df1a62e9238c7a77ceefd2ce740b4ff5` |
| `logs/alfworld-kecrl-v1/phase2-independent-audit.log` | `dfd0cccdc57259dd3d611be4c752f0009dbcc51eecf54b34c61894c89336c45f` |
