# ALFWorld v5 开发验收与正式冻结前报告

2026-12-16。单种子 2026121101 的 41 格原生 train 冒烟在 20 路静态分片上完成，用时 **10.81 分钟**。十臂默认条件、两类噪声及历史代码隔离验收通过。当前状态为候选协议，正式评分待签发。

## 知识统计门

共享 statistics_v2 使用截断正态近似。v5 独立用 SciPy 的反正则化不完全 Beta 函数求等尾分位点，后验为 Beta(1+s, 1+c)。相同 95% 区间、最少 6 个有效楼层样本、确认下界 0.55 与拒绝上界 0.45 下，120 个后验配置有 4 个门状态不同，最大端点绝对差 0.08429。

| 有效 n | 支持 | 旧近似区间 | v5 精确区间 | 旧近似门 → v5 门 |
|---:|---:|---:|---:|---|
| 8 | 1 | [0.00000, 0.44792] | [0.02814, 0.48250] | rejected → testing |
| 8 | 7 | [0.55208, 1.00000] | [0.51750, 0.97186] | confirmed → testing |
| 12 | 2 | [0.00000, 0.42922] | [0.05038, 0.45447] | rejected → testing |
| 12 | 10 | [0.57078, 1.00000] | [0.54553, 0.94962] | confirmed → testing |

三值观测被遮蔽时记录未决，既不计支持也不计反证。closed world 将同一缺失映射为 False。固定表面可达见证可撤回普遍 Open 先验，替代命题的确认仍走精确分位门。热冷按同一电器成对控制 Open，固定表面改用同一游戏和物体的可开启容器对照。后者验证固定表面放置可达性，未在同一个体上操纵不可开启表面的 Open。

## 十臂规范与原生验收

十臂的决策输入来自相同的八类参数化公开谓词与相同候选命令，所有格计公共准备以及实际训练、资格、探针和复用步，预算上限 48,000，预留终局 7,200。神经基线直接对全动作候选打分。符号臂通过合格模块和干净物理守卫执行动作，但由各自方法决定四个可学习的 Open 守卫。本轮每槽目标更新 4 轮、原生训练及开发复用的每局上限为 20 步，探针每作用域最多两对。完整候选档设定 12 轮、60 步及最多 16 对，最终以独立楼层可用数量为准。

- Static、K-only、S-only、Full 使用同一低层网络及独立三楼层 Module 资格。Unverified-Rule-Update 属内部消融，用普通交互成败调整 Open 要求，可以撤回或重新收紧。
- STRIPS-RL 从已执行的公开转移归纳带类型的前置条件及 add/delete，学习结果直接决定资格放行与候选优先级。MTSGI 从正负上下文推断 AND/OR eligibility DNF，跨槽转移并用新负样本修正先验。
- Causal HRL 对四个作用域都运行自己的经验比较器，依据配对收益放行，并用 SMDP 形式的选项值更新排序。该臂没有 KECRL SurfaceKnowledge 或精确 Beta 门。
- ER-CRL 使用单体网络、回放缓冲、截断重要性权重和行为策略克隆。Modular-Router 的神经路由读同一公开特征，已完成技能网络冻结，并由学习中的任务网络与历史模块共同给动作打分。

| 臂 | 原生成功 /24 | 总计费步 | 模块数 | 说明 |
|---|---:|---:|---:|---|
| Static | 12 | 2,547 | 13 | 独立资格 |
| K-only | 12 | 2,625 | 13 | 独立资格 |
| S-only | 12 | 2,547 | 13 | 独立资格 |
| Full | 12 | 2,625 | 13 | 独立资格 |
| Unverified-Rule-Update | 19 | 2,458 | 13 | 独立资格 |
| STRIPS-RL | 9 | 2,600 | 13 | 独立资格 |
| MTSGI | 19 | 2,458 | 13 | 独立资格 |
| Causal HRL | 4 | 2,743 | 13 | 独立资格 |
| ER-CRL | 0 | 2,595 | 0 | 28 次神经优化 |
| Modular-Router | 0 | 2,595 | 12 | 28 次神经优化 |

本轮神经基线的原生成功率在短预算下为 0。优化、回放、模块冻结和公开特征接线已执行，性能结论需要完整预算。

| 规则臂 | microwave 更新 | fridge 更新 | countertop 更新 | sidetable 更新 |
|---|---:|---:|---:|---:|
| STRIPS-RL | 1 | 1 | 1 | 1 |
| MTSGI | 1 | 1 | 1 | 1 |
| Unverified-Rule-Update | 1 | 1 | 1 | 1 |
| Causal HRL | 1 | 1 | 1 | 1 |

STRIPS-RL、MTSGI、Unverified-Rule-Update 的原生普通交互回执同时记录了四域的前置守卫从阻止到放行。Causal HRL 日志含独立四域配对，CPU 单测在禁用旧知识库构造时也通过该臂守卫及选项值验证。

## 双噪声与种子

两条单轴扫描分别注入 False→True 和已知→Unknown，零档去重。下表为开发原生成功数，每格 24 局。自然缺失和遮蔽在三值分支中均保留为 Unknown。用于验证守卫的干净公共输入不进策略特征。

| 臂 / 视图 | FP 0% | FP 5% | FP 10% | FP 20% | 缺失 10% | 缺失 20% |
|---|---:|---:|---:|---:|---:|---:|
| Full / trivalent | 12 | 13 | 13 | 14 | 12 | 10 |
| Full / closed_world | 12 | 13 | 13 | 14 | 12 | 11 |
| Causal HRL / trivalent | 4 | 3 | 3 | 1 | 3 | 2 |
| STRIPS-RL / trivalent | 9 | 9 | 10 | 3 | 12 | 7 |
| MTSGI / trivalent | 19 | 19 | 19 | 18 | 16 | 13 |
| Unverified-Rule-Update / trivalent | 19 | 19 | 19 | 18 | 16 | 13 |

| Full 视图 | 缺失 | 支持 | 有效反证 | 未决 |
|---|---:|---:|---:|---:|
| trivalent | 0% | 7 | 0 | 0 |
| closed_world | 0% | 7 | 0 | 0 |
| trivalent | 10% | 5 | 0 | 2 |
| closed_world | 10% | 5 | 1 | 1 |
| trivalent | 20% | 5 | 0 | 2 |
| closed_world | 20% | 5 | 1 | 1 |

主矩阵和 S1 共用 2026121101 至 2026121110。后五颗种子从同角色、同槽位公共游戏池按种子和游戏 SHA 排序确定。10 颗种子都已验证原生资产与 S1 的 12 个顺序 SPI 分离。双侧精确符号翻转理论最小 p 为 0.001953125。Holm 7、8、9 重比较的首项理论下界分别是 0.01367、0.01563、0.01758。

## 20 路 CPU 耗时测算

| 范围 | 计量 | 20 路墙钟 |
|---|---|---:|
| 开发冒烟 | 实测 41 格 | 10.81 分钟 |
| S1 开发探针 | 实测一颗种子，k=12，48 个 SPI 截面与 144 次独立资格 | 1.03 分钟 |
| 主矩阵和双噪声 | 510 格按序号取模，以实测短档单格外推 | 1.59 小时 |
| 主矩阵和双噪声 | 完整预算保守计划，按最重交互倍率放大 | 12.73 小时 |
| 10 种子 S1 全曲线 | 120 条轨迹按 20 路分片，六档资格计时外推 | 23.75 分钟 |
| 训练与 S1 合计 | 以上两种训练口径 | 1.99 小时 至 13.13 小时 |
| 若另计独立终局评分 | 按 v4 20 路阶段耗时折算到 510 格 | 2.32 小时 |

合并终局评分参考后，全项目规划约 **4.30 小时 至 15.45 小时**。短档数据与最重倍率上界共同给出资源区间。S1 画像包含原生重置和资格开销，画像时同机也在跑冒烟。终局评分耗时仅取公开的历史计时参考，本轮没有打开终局数据或启动该阶段。 [历史计时](alfworld-v4-formal-final-results-2026-12-14.md)

## 执行与产物

- 独立 Python 3.12 环境位于 SSD 仓库内。PyTorch 2.6.0+cpu、ALFWorld 0.4.2、TextWorld 1.7.0、Fast Downward 20.6.4 和 SciPy 1.15.3。官方归档通过 HTTP 范围请求提取 3,553 个训练游戏，只读取训练成员数据，运行子进程的 Landlock 仅准入物理 train 目录和本地运行时。已复验历史开发计划中的 193 个独立训练游戏路径及内容 SHA。 [官方发布](https://github.com/alfworld/alfworld/releases/tag/0.4.0)
- 11 项 v5 纯 CPU 回归通过。共享知识核心与 v3/v4 既有文件保持原字节。候选协议和资产版本锁均为独立 v5 路径。 [候选配置](../configs/alfworld_kecrl_v5_protocol.json) · [版本锁](../configs/alfworld_kecrl_v5_requirements.lock)
- 原生结果含每格计费、公开守卫、规则更新、证据和噪声计数。 [41 格机器摘要](../logs/alfworld-kecrl-v5/native-dev-seed1/report.json) · [S1 时间画像](../logs/alfworld-kecrl-v5/s1-native-profile/summary.json)

运行入口

```bash
bash scripts/with_alfworld_v5_storage.sh -m pytest -q -p no:cacheprovider tests/test_alfworld_kecrl_v5.py
bash scripts/with_alfworld_v5_storage.sh -m experiments.alfworld_kecrl_v5 --smoke --workers 20 --output logs/alfworld-kecrl-v5/native-dev-recheck
bash scripts/with_alfworld_v5_storage.sh -m experiments.alfworld_kecrl_v5_skill_s1 --workers 20 --profile-budget 12 --output logs/alfworld-kecrl-v5/s1-profile-recheck
```
