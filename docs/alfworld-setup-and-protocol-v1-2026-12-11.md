# ALFWorld v1：安装、冒烟与候选协议（2026-12-11）

**裁决：第一阶段的安装、原生 CPU 冒烟、候选协议和回归已完成；可进入主实验开发，不授权正式训练矩阵或打开最终测试。** 交接依据为 [专线立项](alfworld-initiation-2026-12-11.md) 与现行 `PROJECT_BIBLE.md`。本轮没有修改共享核心和其他专线，没有执行 Git 写操作或使用 GPU。

## 安装与复现

- 在 NVMe 物理根 `/home/zl202621/kecrl_ssd/KECRL` 使用 `scripts/with_storage.sh`；`third_party/alfworld-20261211/.venv` 是独立 Python 3.12.3 环境。使用官方 `AlfredDemangler` 与原生 `PddlEnv`，不启用 expert wrapper、THOR、视觉依赖或权重。已锁定 `alfworld==0.4.2`、`textworld==1.7.0`、`fast-downward-textworld==20.6.4` 以及 [全量版本锁](../configs/alfworld_kecrl_v1_requirements.lock)。官方 [ALFWorld](https://github.com/alfworld/alfworld/tree/0.4.2) 与 [TextWorld 版本](https://pypi.org/project/textworld/1.7.0/)。
- 按 [官方 0.4.2 下载脚本](https://github.com/alfworld/alfworld/blob/0.4.2/scripts/alfworld-download) 仅安装本后端需要的 `json_2.1.2_tw-pddl.zip`：完整性检查通过，SHA-256 `eea90499df27b9cb3147d1d1927264146d38194b575e25f70a82875545742dcb`，解包得到 4,027 个 `.tw-pddl`。没有安装视觉 Mask R-CNN、演示或 seq2seq 数据包。依赖缺失/冲突为零，版本锁与 `pip freeze --all` 一致；`pip check` 仍对 TextWorld 官方 wheel 的复合 manylinux 标签报平台不支持，实际 Python 3.12 原生加载、重置和执行已验证。
- 首次调用未显式传 `ALFWORLD_DATA` 时，上游尝试使用 `~/.cache/alfworld`，被只读文件系统拒绝；适配器现在在上游导入前强制检查 NVMe 安装路径。成功验证只使用项目内 ALFWorld 环境、数据、缓存和临时路径。

从物理根复跑（不带写结果开关，避免覆盖已存证据）：

```bash
export CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export ALFWORLD_DATA="$PWD/third_party/alfworld-20261211/data"
py=third_party/alfworld-20261211/.venv/bin/python
scripts/with_storage.sh "$py" -m pytest -q -p no:cacheprovider tests/test_alfworld_kecrl_v1.py
scripts/with_storage.sh "$py" -m experiments.alfworld_kecrl_v1_smoke --episodes 40
```

## 验证证据

| 项目 | 实测及边界 |
| --- | --- |
| 原生 Pick&Place | AMD Ryzen Threadripper PRO 7955WX、单进程 CPU、一个开发游戏；预热 1 局，测量 40/40 成功、200 步；含重置 **21.30 步/秒**，仅计 `step` **42.04 步/秒**；首次加载 0.50 秒。脚本固定动作，不是策略成功率。 |
| 原生 Heat 受控对照 | 同一开发游戏、同一公开前缀，两支都从已确认开启的微波炉开始；控制支查背包，干预支实际关门，两支随后都在手持且邻近时获得 `Heated(apple 3)`。14 步，支持该实例上“必须开门”的反例；不进入 Knowledge Bank，不支持跨场景或连续保持期的结论。 |
| 统一账本 | 本次持久化证据共 **219 步**：14 探针 + 0 训练 + 0 资格 + 205 开发执行（含预热）；43 次开发重置另计。没有资格或最终环境重置。 |
| CPU 回归 | `tests/test_alfworld_kecrl_v1.py` **13 项通过**：热/冷/清洁与开关等公开谓词；Unknown 拒止和配对噪声；隐藏字段隔离；V2 拒绝错误先验并派生未确认候选；资格角色、契约、只读权重与兼容复用；普通失败/中断计账和角色越权。回归中的 V2 与 Module 走真实共享接口，但后端是测试夹具，不是已学出的技能。 |

主证据：`results/alfworld-kecrl-v1/smoke-2026-12-11-open-contrast.json`（SHA-256 `2ec52189a2a0a90666612adeefb679beb449ffe03c5eac59680b594f414f0300`）。日志：`logs/alfworld-kecrl-v1/`。适配器只从 `feedback` 生成参数化事实，不转发隐藏事实、原生有效动作列表、最优路径或外部示教。`In` 表示直接 `in/on`；`Toggled` 只表示公开开关反馈，不是原生任务内部 latch。存储路径和原生状态隔离是受信运行器边界，不代替独立评分进程的文件权限隔离。

## 协议交接

[候选清单](../configs/alfworld_kecrl_v1_protocol_draft.json) 固定 12 个任务位（六类各两位）、正序/逆序、5 个配对种子、0/5/10/20% 假阳性和按楼层互斥的开发、知识获取、独立资格及最终角色。仅审计目录成员名：每任务位至少 11 个开发楼层、3 个资格楼层、5 个最终游戏路径；未打开资格和最终游戏负载，未验证这些保留游戏的任务可达性。热/冷与光照的最终覆盖各只有一个官方未见楼层，需单独报告场景聚类限制。两道冒烟游戏已排除出正式池。

总交互上限 **48,000 步/运行**，含最终评分；5 种子 × 单方法/顺序/噪声配置为 240,000 步，按原生实测折算单 CPU 工作进程约 **3.13 小时**。23 个配置（主矩阵 16，噪声新增 7）约 552 万步或 **72 小时**纯环境执行；不含换场加载、学习、图推断与调度，需要先用有界试跑实测。Unknown 不是 False；三值拒止不修复已显式翻成 True 的误报，噪声对照需要测量而不是预设优势。

外部四类方案共享低层接口并在清单中限定为对等适配：[STRIPS](https://ijcai.org/proceedings/1971/63)-RL、[MTSGI](https://proceedings.mlr.press/v180/sohn22a.html)、[目标干预 Causal HRL](https://arxiv.org/abs/2507.04373)、[Reflexion](https://papers.neurips.cc/paper_files/paper/2023/file/1b44b878bb782e6954cd888628510e90-Paper-Conference.pdf) 启发的无验证规则更新。不能把这些适配规格称为已复现的 SOTA；内部四臂都保留同等资格和注册机会。

**正式开放前还需完成：** 共享神经动作评分器和 K=0 等源更新、四外部算法、一致的阶段/分账上限和持久化 Module 注册、完整范围的原生资格及知识证据验证。已接通热/冷开放性 V2 接口；只有热的原生开发对照验证，`p_hold` 当前仅是可见宏观边界检查，其他作用域证据、时序归因和派生候选的独立确认不得从本次外推。正式运行前必须生成绑定具体游戏与 SHA 的执行清单、隔离最终评分进程并发布单独授权。目标节点仍为 2026-12-13 冻结可执行协议、2026-12-24 完成运行矩阵、2027-01-11 冻结全项目实验数据。
