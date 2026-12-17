# ALFWorld v5 冻结前完整预算开发复验

2026-12-17。种子 2026121101，20 路纯 CPU，共 24 格，墙钟 **1146.47 秒**。每格 24 局，结构化目标适应 12 轮，每局最多 60 步，单域最多 16 对探针。工作进程使用独立 v5 Python 3.12、PyTorch 2.6.0+cpu 与只准入训练树的 Landlock。

**停止于开发复验。未生成 v5 唯一候选冻结或正式执行申请。**

| 复验门 | 结果 |
| --- | --- |
| 两个神经臂均至少成功 1 局 | 未过 |
| Causal HRL 最多落后 Static 2 局 | 通过 |
| MTSGI 与 Unverified 有可核验的开发轨迹分化 | 通过 |
| 闭盖真实反证在 FP 20% 出现翻转且精确门保持关闭 | 通过 |
| Missing 10% 和 20% 两档均有终态门与运行时动作分化 | 未过 |
| Full 零噪声及两档高噪声合计均严格领先 Static 和 Unverified | 未过 |
| v4 冻结与两阶段 seal SHA 一致 | 通过 |

## 零噪声十臂

结构化臂的模块数为合格技能数，Modular-Router 为通过三楼层验证的冻结网络数。物理步以每格实际原生账本为准，计费步包含共享准备。新增获取配方发现与核验实际共 751 步，只执行一次并对每格全额计费。复验进程已启动后补齐固定准备费，逐格重新核算，48,000 步上限及 7,200 步预留均未触及。

| 臂 | 成功 | 物理步 | 计费步 | 目标/SPT 源梯度 | 模块 | 跨槽调用 | 单格秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static | 18/24 | 1511 | 4117 | 504/0 | 13 | 410 | 463.45 |
| K-only | 20/24 | 2108 | 4714 | 504/0 | 13 | 340 | 685.09 |
| S-only | 18/24 | 1511 | 4117 | 504/140 | 13 | 410 | 464.98 |
| Full | 20/24 | 2108 | 4714 | 504/140 | 13 | 340 | 692.44 |
| Unverified-Rule-Update | 20/24 | 1435 | 4041 | 504/0 | 13 | 340 | 435.68 |
| STRIPS-RL | 7/24 | 2576 | 5182 | 504/0 | 13 | 1047 | 523.46 |
| MTSGI | 20/24 | 1435 | 4041 | 504/0 | 13 | 340 | 443.35 |
| Causal HRL | 21/24 | 1450 | 4056 | 504/0 | 13 | 209 | 635.77 |
| ER-CRL | 0/24 | 3002 | 5608 | 348/0 | 0 | 0 | 505.66 |
| Modular-Router | 0/24 | 3722 | 6328 | 348/0 | 0 | 0 | 546.67 |

## 双噪声与外部基线

每格为成功数和开发复用步。相对 Static、Unverified 的成功差分别为 [2, 2, 3] 和 [0, -1, 2]，顺序为零噪声、FP 20%、Missing 20%。

| 臂 | 零噪声 | FP 20% | Missing 10% | Missing 20% |
| --- | --- | --- | --- | --- |
| Full / trivalent | 20/24 · 470 | 20/24 · 484 | 20/24 · 498 | 20/24 · 569 |
| Full / closed_world | 未测 | 20/24 · 484 | 20/24 · 509 | 20/24 · 575 |
| Static / trivalent | 18/24 · 540 | 18/24 · 591 | 未测 | 17/24 · 685 |
| Unverified-Rule-Update / trivalent | 20/24 · 470 | 21/24 · 479 | 未测 | 18/24 · 674 |
| MTSGI / trivalent | 20/24 · 470 | 21/24 · 479 | 未测 | 19/24 · 632 |
| Causal HRL / trivalent | 21/24 · 339 | 23/24 · 361 | 未测 | 20/24 · 646 |

| 臂 | 60 步失败局 | 原生拒止/开发步 | 路由独立资格通过 |
| --- | --- | --- | --- |
| ER-CRL | 24 | 52/1440 | 0 |
| Modular-Router | 24 | 52/1440 | 0 |
| Causal HRL | 3 | 0/339 | 0 |
| Static | 6 | 0/540 | 0 |

| FP / Missing | MTSGI | Unverified | 不同开发轨迹 | 闭盖采集 eligibility 分歧 |
| --- | --- | --- | --- | --- |
| 0% / 0% | 20 | 20 | 0/24 | 0 |
| 20% / 0% | 21 | 21 | 0/24 | 0 |
| 0% / 20% | 19 | 18 | 2/24 | 1 |

## 精确 Beta 与实际守卫

公开配方新增 15 个可用 sidetable 独立楼层，含原始 1 对达到 16 对。新增 10 个闭盖负对照楼层。独立探针和共同普通探索分别计费。

| 条件 | 视图 | 作用域 | 支持/反证/未决 | 精确 95% 区间 | 门状态 | 首次确认楼层/回落次数 | 运行时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 零噪声 | trivalent | closed_container | 0/10/0 | 0.00230–0.28491 | rejected | —/0 | 维持 Open |
| 零噪声 | trivalent | countertop | 10/0/0 | 0.71509–0.99770 | confirmed | 19/0 | 放行 |
| 零噪声 | trivalent | fridge | 12/0/0 | 0.75295–0.99805 | confirmed | 11/0 | 放行 |
| 零噪声 | trivalent | microwave | 12/0/0 | 0.75295–0.99805 | confirmed | 13/0 | 放行 |
| 零噪声 | trivalent | sidetable | 16/0/0 | 0.80494–0.99851 | confirmed | 229/0 | 放行 |
| FP 20% | trivalent | closed_container | 2/8/0 | 0.06022–0.51776 | testing | —/0 | 维持 Open |
| FP 20% | trivalent | countertop | 10/0/0 | 0.71509–0.99770 | confirmed | 19/0 | 放行 |
| FP 20% | trivalent | fridge | 12/0/0 | 0.75295–0.99805 | confirmed | 11/0 | 放行 |
| FP 20% | trivalent | microwave | 12/0/0 | 0.75295–0.99805 | confirmed | 13/0 | 放行 |
| FP 20% | trivalent | sidetable | 16/0/0 | 0.80494–0.99851 | confirmed | 229/0 | 放行 |
| FP 20% | closed_world | closed_container | 2/8/0 | 0.06022–0.51776 | testing | —/0 | 维持 Open |
| FP 20% | closed_world | countertop | 10/0/0 | 0.71509–0.99770 | confirmed | 19/0 | 放行 |
| FP 20% | closed_world | fridge | 12/0/0 | 0.75295–0.99805 | confirmed | 11/0 | 放行 |
| FP 20% | closed_world | microwave | 12/0/0 | 0.75295–0.99805 | confirmed | 13/0 | 放行 |
| FP 20% | closed_world | sidetable | 16/0/0 | 0.80494–0.99851 | confirmed | 229/0 | 放行 |
| Missing 10% | trivalent | closed_container | 0/7/3 | 0.00316–0.36942 | rejected | —/0 | 维持 Open |
| Missing 10% | trivalent | countertop | 6/0/4 | 0.59038–0.99639 | confirmed | 20/0 | 放行 |
| Missing 10% | trivalent | fridge | 9/0/3 | 0.69150–0.99747 | confirmed | 12/0 | 放行 |
| Missing 10% | trivalent | microwave | 9/0/3 | 0.69150–0.99747 | confirmed | 26/0 | 放行 |
| Missing 10% | trivalent | sidetable | 13/0/3 | 0.76836–0.99819 | confirmed | 229/0 | 放行 |
| Missing 10% | closed_world | closed_container | 0/9/1 | 0.00253–0.30850 | rejected | —/0 | 维持 Open |
| Missing 10% | closed_world | countertop | 6/0/4 | 0.59038–0.99639 | confirmed | 20/0 | 放行 |
| Missing 10% | closed_world | fridge | 9/1/2 | 0.58722–0.97717 | confirmed | 30/0 | 放行 |
| Missing 10% | closed_world | microwave | 9/2/1 | 0.51586–0.94514 | testing | 30/1 | 维持 Open |
| Missing 10% | closed_world | sidetable | 13/1/2 | 0.68052–0.98342 | confirmed | 229/0 | 放行 |
| Missing 20% | trivalent | closed_container | 0/7/3 | 0.00316–0.36942 | rejected | —/0 | 维持 Open |
| Missing 20% | trivalent | countertop | 5/0/5 | 0.54074–0.99579 | testing | —/0 | 放行 |
| Missing 20% | trivalent | fridge | 8/0/4 | 0.66373–0.99719 | confirmed | 13/0 | 放行 |
| Missing 20% | trivalent | microwave | 8/0/4 | 0.66373–0.99719 | confirmed | 26/0 | 放行 |
| Missing 20% | trivalent | sidetable | 10/0/6 | 0.71509–0.99770 | confirmed | 310/0 | 放行 |
| Missing 20% | closed_world | closed_container | 0/9/1 | 0.00253–0.30850 | rejected | —/0 | 维持 Open |
| Missing 20% | closed_world | countertop | 5/1/4 | 0.42128–0.96331 | testing | —/0 | 放行 |
| Missing 20% | closed_world | fridge | 8/1/3 | 0.55498–0.97479 | confirmed | 18/0 | 放行 |
| Missing 20% | closed_world | microwave | 8/1/3 | 0.55498–0.97479 | confirmed | 12/0 | 放行 |
| Missing 20% | closed_world | sidetable | 10/2/4 | 0.54553–0.94962 | testing | —/0 | 放行 |

闭盖干预分支在 FP 20% 出现 **2** 次 False→True。精确门实际误开 **0** 次。

动作数顺序为 open microwave、heat、open fridge、cool。

| Missing | 三值执行 | 二值执行 | 三值/二值复用步 | 实际分化 |
| --- | --- | --- | --- | --- |
| 10% | [1, 5, 1, 3] | [5, 4, 1, 3] | [498, 509] | 是 |
| 20% | [1, 4, 1, 3] | [1, 4, 1, 3] | [569, 575] | 否 |

## 修复明细与仍未解决的机制

1. 两个神经臂使用同一个任务条件化全动作批构造器。公开训练帧的 28 个 cabinet 导航输入逐元素可区分，任务物体、去向、加工阶段和当前位置均以公开谓词派生。手持已有物体时，各臂共用的动作枚举删除第二次 take。ER-CRL 与 Modular-Router 各用 348 次小批更新。开发动作原生拒止均为 52/1,440，上一轮完整预算分别是 663/1,440 和 841/1,440。两个神经臂的 24 局仍全部跑满 60 步。改善集中在动作合法率和局部子目标进展，尚未学到能完成整局的动作序列。Modular-Router 的三楼层新资格没有注册任何网络，避免旧规则以导航进展登记 12 份网络。下一次机制排查可用同一公开信息和预算分开检查示范的任务阶段覆盖、开发闭环进展向终局完成的转换，以及路由在三个独立楼层丢失的是哪些阶段。
2. Causal HRL 保留独立四域见证。Q 以公开任务目标阶段、持有、加工与放置进度条件化，由实际规划可执行、已去重的后继选项自举。导航不再获得固定完成奖励，探索排序先使用公开实体访问次数，再使用 Q。
3. 热冷免开捷径只在精确门当前为 confirmed 时可用。testing 仍生成合法开门路径，已确认后回落也收回捷径。固定表面继续用干净可达见证撤回 Open，统计确认另算。闭盖反证在独立获取楼层先核验同物体同容器的开盖成功和闭盖失败，再用共享公开噪声视图扰动目标。普通探索和独立受控获取各有账本。各方法在复用与评分路径仍受干净物理 Open 守卫约束。
4. 规则学习从公开 Holding 派生 HandEmpty，不引入新的模拟器状态接口。MTSGI 用该上下文继续学习 DNF 图，Unverified 仍只按普通成败更新 Open 假设。共享开闭状态多样化的探索可让两臂接触同一批带物放置正负样本，实际可分性以逐局公开轨迹摘要核对。

18 项纯 CPU 回归通过。开发原生输出与成本封存保留原始逐格哈希，固定获取准备费通过独立封存追加计入。四类角色和样本仅源自训练树的互斥楼层。

FP 20% 下，同一批 10 条闭盖普通转移里有 2 条原生失败被观测为成功。对每条转移分别用其干净闭盖上下文检查刚更新的规则，Unverified 有 1 次误判 eligibility 为真，MTSGI 有 2 次，物理守卫仍禁止在复用路径直接执行闭盖放置。Full 的独立干预账本则为 2 支持、8 反证，停留 testing，零次开放闭盖捷径。

Missing 10% 下，microwave 三值为 9/0/3、二值为 9/2/1。二值曾确认，后验回落后实际恢复 Open 要求。三值与二值的 microwave 开门次数为 1 和 5，复用总差 11 步，成功仍同为 20/24。Missing 20% 两个电器在两视图下均维持确认，热冷动作合计相同。sidetable 的三值统计确认与二值 testing 有别，但固定表面的单次干净可达见证按协议维持两个运行时守卫均放行。因此 Missing 20% 的 6 步复用差不能归因于 Beta 门改变了热冷捷径。


## 封存与只读统计

24 格成本封存记载协议与物理四渠道分账、目标与 SPT 源梯度及跨槽复用。Stage 2 配对封存以槽及局对齐两个快照，验证 Module SHA。合成快照验证了 10 种子的 2×2、1,024 种精确符号翻转、Holm 校正、10,000 次 bootstrap、遗忘、FWT、BWT 和 LaTeX 输出。正式 Stage 2 与正式 S1 未运行。 [封存实现](../experiments/alfworld_kecrl_v5_seals.py) · [汇总与 LaTeX](../experiments/alfworld_kecrl_v5_report.py) · [合成 LaTeX 样例](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/synthetic-stage2/export/tables.tex)

20 路点估计为 Stage 1 **4.07 小时**、Stage 2 **2.32 小时**、S1 **17.1 分钟**，合计 **6.67 小时**。Stage 1 使用本轮满档逐格画像，未测噪声及逆序以同臂最近画像代理。Stage 2 用 v4 历史数据折算，S1 用先前完整六档单种子画像外推。 [历史计时](alfworld-v4-formal-final-results-2026-12-14.md)

[开发原生结果](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/summary.json) · [门判定与逐格成本封存 SHA](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/gate.json)

未访问 /data 或终局语料，未启动正式全矩阵。v4 冻结与两份封存 SHA 复核一致。
