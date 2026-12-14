# ALFWorld v3.8 尸检与 v4 最小修复蓝图（2026-12-14）

**v3.8 的端到端地板首先是可执行能力覆盖缺失。** 五种子、60 个种子槽位的资格准备中，43 组 `TransferObject` 全部只声明 `Holding`，31 组 `ManipulateContainer` 全部只声明 `Open`。没有 `In` 放置组，也没有 `Toggled` 点灯组。共享的资格和注册入口只接收这些准备行，全部 115 格都受到这一约束。五种子、八臂和噪声对照的 0% 成功结果继续按原冻结解释。扩大已有 Module 的可调用范围可以延长执行，却补不出缺失的输出契约。[终局归档](alfworld-v38-formal-final-results-2026-12-14.md) · [原资格配方选择](../experiments/alfworld_kecrl_v37_stage1_recipes.py) · [原资格与兼容实现](../experiments/alfworld_kecrl_v3_production.py)

工作边界为归档提交 `9c8442962900a556d66edcab0277ff7190c7a079`。终局分析只读既有 115 份结果和回执。所有新增交互在 CPU、`CUDA_VISIBLE_DEVICES=""`、Landlock 下进行，适配器只接收种子 `2026121101` 已绑的 `development` 复用行，逐场校验 SHA，语料可读范围为 `train`。原库权重按 SHA 加载且只推理。临时调度和作用域映射均在内存中，交互按变体登记。历史文件及封存保持原字节，未执行终局重放或 Git 写操作。

## 终局 13,800 局分解

| 快照 | 不可用 | 执行前守卫拒止 | 60 步截断 | 执行后 hold 失败 | 原生终止失败 |
|---|---:|---:|---:|---:|---:|
| 在线 | 6,152 | 731 | 17 | 0 | 0 |
| 终局 | 5,838 | 1,032 | 30 | 0 | 0 |
| 合计 | 11,990 | 1,763 | 47 | 0 | 0 |

以原生 reset 划分每局并与 `scores` 一一对齐。按实际返回顺序分类 `failure`，末步 `actual_hold ≠ expected_hold` 优先，继而检查 `truncated`、`terminated` 和循环预算。剩下的 1,763 局均未截断、未终止、未出现 hold 差异、少于 60 步，只能从匹配到 Module 后的干净 `start ∪ hold` 前检返回。502 局在零动作时返回 `failure`，1,261 局执行过至少一步。全部执行前拒止来自 Full 正 FP 格，5%／10%／20% 分别为 599／714／450。各档截断为 0% 的 12 局、5% 的 29 局、10% 的 6 局、20% 的 0 局。归档回执没有保存拒止提案或触发字面，因此无法从终局数据细分哪条原子守卫为 False 或 Unknown。全部 13,800 局的原生终止奖励为 1 的次数为 0。不可用局动作数 0–59，均值 10.68，580 局零动作。失败局动作数 0–60，均值 11.82。[执行器分支](../experiments/alfworld_kecrl_v36_production.py:24) · [封存评分核心](../experiments/alfworld_kecrl_v37_scorer.py:89)

`unavailable` 的静态出口有三处。空库直接退出。`Controller.choose()` 无最终提案时退出，其中包括候选生成耗尽和候选被 `QualifiedProposer` 全部筛除。已选提案找不到兼容 Module 时也会退出，但冻结实现先按相同 `_compatible()` 过滤，五个受检臂的 `proposal` 都只从传入列表选择，这一二次查找是防御性分支。终局账本不保存这些子原因。现有证据不支持把 47 次超时解释成全局的步数不足，也不支持把 1,763 次前检拒止归为执行后的 `p_hold` Unknown。[提案门](../experiments/alfworld_kecrl_v37_production.py:28) · [控制器](../experiments/alfworld_kecrl_v3_production.py:220)

## Full 种子 1 的三层瓶颈

1. **资格输出缺项。** 同族单候选以三楼层精确交集选配方，优先级只有排序作用。种子 1 的偶数分片优先 `Holding`，奇数分片即使优先 `In` 也没有选中该输出。两个照明槽的准备包均无 `Toggled`，整个五种子准备包也没有该组。Full 提交了 8 组 TransferObject 并通过 4 组，候选和通过者的输出均为 `Holding`。放置从未进入候选资格，不能归咎于对 `In` 的资格通过率。照明的原生结束条件还需验证 `use` 是否足以结束，或需要有独立认证的 `examine` 操作。[配方交集与优先级](../experiments/alfworld_kecrl_v37_stage1_recipes.py:247)
2. **调用作用域窄，合格过滤处于探索分支之后。** `category('drawer 12')` 生成 `drawer`，因此作用域绑定的是家具类名，未绑定编号。原 `_compatible()` 先要求作用域字典完全相等，再对符号变量做置换，并分别比较 `start`、`hold` 与 `output` 的字面集合。调度器先用未过滤的 `options` 决定是否探索，之后才过滤合格实现。已有任务提案但全部不适配时，当步不会重新走合格探索。24 局 CPU 基线均在该过滤点停止，224 个拒止提案均有同族同签名 Module，去掉作用域这一条件即可配对。没有观察到置换代码误拒同作用域同签名。另有设计性的过强相等约束，例如未纠正热冷先验的请求多出 `Open` 前件，已持有且邻近的处理 Module 与之结构兼容却会被集合相等拒止。将这一点修为经验证的包含关系时应继续检查两方联合守卫。
3. **低层动作未锁定已选提案的参数。** 现有网络接收的是 `goal` 和 `family`，候选动作中包括其它家具、操作动词以及 `look`／`inventory`。Full 基线 535 步中只有 330 步选中计划指令（61.7%），292 步在动作后达到了所请求的公开子目标。152 步返回 `Nothing happens.`。只放宽范围加合格探索后，动作增长到 1,330 步，545 步同指令（41.0%），477 步为 `Nothing happens.`。原控制器在提案时就记录目标位置已访问。实际执行了别的移动或空操作时也消耗该位置的搜索机会。0% FP 的这批 development 回放没有发现 clean hold 误报，v3.7 的 `normal` 公开反馈扩展也没有恢复这些轨迹上的任何 hold。

24/24 局 CPU 基线复现相同的 `unavailable`。其中 20 局与封存的步级 `module／target／hold`、末状态及已用 Module 集完全一致。4 局轨迹未精确重现，因此该 4 局的具体拒止元组来自 CPU 回放。原封存每局使用 1–4 个**不同** Module，均值 3.17，实际动作数量见附表。原封存缺少被拒止时的提案，不能倒填精确命令。

## Development 反事实

每臂使用相同 12 槽、24 个复用场景、逐槽在线 Module 快照、逐槽知识快照及既有基线状态。0% FP，每局上限 60 个原生动作。基础对照保持原匹配。作用域对照将已知放置受体分为固定表面、开闭容器、家电，处理和灯的机制 scope 保持细粒度，签名和当前提案守卫照旧。合格探索对照另在任务候选被筛空时搜索当前可执行的合格导航或开容器 Module。两项改变从未把没有资格输出的技能当成已合格能力。作用域变更本身仍需要 v4 的独立跨实例资格复核，实验中的临时映射不作为正式资格扩展。

接地前检对照在合格探索之上，按原库顺序检查多个兼容冻结 Module。只有模型自己的 argmax 与请求接地一致时才执行。模型拒绝计入规划诊断，且无后端动作。单局离散提案上限为 180，原生步数仍限 60。候选拒绝后既不替换成符号指令，也不根据环境奖励换选旧权重。

表中三元组依次为成功／不可用／失败，括号为实际原生步数。每个三元组共 24 局。

| 方法 | 原配置 CPU 重放 | 仅作用域映射 | 映射＋合格探索 | 加动作接地前检 |
|---|---:|---:|---:|---:|
| Full | 0/24/0（535） | 0/22/2（819） | 0/7/17（1330） | 0/20/4（688） |
| Static | 0/24/0（553） | — | 0/9/15（1275） | 0/18/6（753） |
| K-only | 0/24/0（479） | — | 0/6/18（1287） | 0/20/4（720） |
| S-only | 0/24/0（536） | — | 0/7/17（1298） | 0/20/4（681） |
| Unverified-Rule-Update | 0/24/0（340） | — | 0/10/14（1265） | 0/19/5（653） |

Full 接地前检共拒绝 3,746 次模型候选，实际执行 688 步，其中 645 步达到公开子目标。前检能削减空操作与超时，但没有补出放置／点灯实现。五臂所有实测变体均为 0/24，错误先验相关的放置与热冷槽也没有观察到方法梯度。**这组反事实未通过 v4 开跑准入。** 本轮实证覆盖范围和调度接地修复，v4 的新输出训练、跨楼层重新资格和共同配对验收仍待实现。

五工作进程执行两批 development 诊断，最长臂用时之和约 340 秒。该数字不含 v4 新候选训练。每种变体使用独立诊断账本，未计入原冻结实验。

## v4 最小实施方案

| 拟新增文件 | 最小改动 |
|---|---|
| `experiments/alfworld_kecrl_v4_control.py` | 以 `(操作, 输出谓词, 功能范围, 参数型, start, hold)` 登记候选，将 `take→Holding`、`put→In`、`open→Open`、`use→Toggled` 各自资格化。处理按实际电器类型。只有三楼层实测覆盖了对应角色绑定的范围才注册。保持世界知识 scope 的细粒度，固定表面证据与柜门、热冷干预各自独立。 |
| `experiments/alfworld_kecrl_v4_driver.py` | 接入同一 Actor、K=0、探针、审计和只读评分核心。在选路时筛查合格实现，在验证实际接地和子目标后提交 `visited`。对候选用公开参数绑定缩小低层搜索空间，只有冻结策略真实选择且命令符合该实现契约时才调用后端。没有可执行 Module 时返回结构化 `unavailable`。日志记录请求、候选、拒止守卫及执行回执。训练、资格与评分使用同一动作选择语义。 |
| `tests/test_alfworld_kecrl_v4.py` | 测无兼容 Module 零动作、超窄类型及变量作用域、错绑定不得执行、`p_hold` 为 False/Unknown 拒止、资格楼层互斥、放置与照明原生结束、完整账本、显存边界和占用进程留痕。 |
| `configs/alfworld_kecrl_v4_protocol.json` | 冻结资格覆盖矩阵、开发准入、既有科学矩阵和预算，区分开发诊断与正式独立分割。通过开发门后再生成 v4 独立冻结与许可。 |

调用时将 Module 守卫和所选机制守卫取并集，用干净的 `PublicDetector` 在执行前验完整条件，执行后逐项验有效 `p_hold`。仅在输出和原生任务结束均验证时计成功，`False` 或 `Unknown` 按原门控处理。不存在合格实现时，规划器只返回结构化拒止，避免把脚本动作当回退。参数绑定不能把非本技能的动作换成计划命令。可用实现多于一个时，替换来自预先合格的只读版本，按冻结次序，避免在旧任务上选权重。`Open` 错先验的撤回或确认继续走独立公开干预，策略失败只进技能诊断。保持三楼层独立资格，至少 2/3 成功且全部守卫、角色与资源合规。正式预算统一计入探针、训练、资格和复用，保留 48,000 步／格、7,200 步终局预留和既有墙钟。设备准入复用 v3.8 的 UUID、实际节点、锁和显存余量 ≥4,096 MiB 判定。进程列表用于留痕。[v3.8 监督器](../experiments/alfworld_kecrl_v38_supervisor.py)

## 10 分钟 development 准入与全矩阵预算

先锁定种子 `2026121101`、五臂、12 槽各两局的配对 development 验收集。训练例、开发资格例和验收局按楼层切分，开发资格在三楼层执行且不向生产库登记。提前标出错误先验相关评价对，包括固定表面需 `Open=False` 的放置、以及经独立公开证据确认的闭盖热／冷。统一的动作、范围和资格实现用于所有臂。对照臂保留各自知识和 SPT 规则。预检使用缓存、并行 CPU 环境、单种子、每臂最多 24×60 步验收。目标分配为 2 分钟检查输入和缺项、5 分钟成对训练与开发资格、3 分钟验收和审计。超时按未通过处理。

建议预注册的**工程通过门**为 Full 至少 6/24 成功，且比 K-only、S-only 和 Unverified-Rule-Update 分别至少多 2 局。在事先固定的 prior 子集上，K-only 和 Full 各自至少比 Static 与 S-only 多成功 2 局。Full 的 `unavailable` 不超过 12/24。放置和照明各有至少一条通过开发资格的可执行契约。同一账本成本、每步守卫、角色互斥与原生完成必须对齐。这些阈值用于阻止再次冻结地板实验，单种子差异不作正式显著性结论。通过后再锁 v4 版本，正式终局仅接受独立托管的许可。

v3.8 实测 Stage 1 为 591,248 步、9.11 小时，Stage 2 为 149,478 步、6.06 小时。对应约 18.0 步／秒和 6.86 步／秒。若 v4 的覆盖和完成率提升使每矩阵训练侧达到 60–90 万步、终局达到 30–60 万步，按实测速率预计 **22–39 小时串行**。实际速率以开发验收后的小批记录重新估计。硬上限仍为 4,800 秒／格和 576,000 秒／矩阵，额外候选只能在格内统一预算中重分配。[历史账本](alfworld-v38-formal-final-results-2026-12-14.md)

## 附录 A · Full 种子 1 的 28 个实际 Module

下表 ID 省略共同前缀 `module:v35:`。表中所有字面值均为 `True`，空集用 ∅。范围字段是 `applicability_scope` 的完整内容。

| ID | 家族 | 范围 | start | hold | output |
|---|---|---|---|---|---|
| 0:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"drawer"}` | `At($r)` | `At($r)` | `Open($r)` |
| 0:NavigateTo:1 | NavigateTo | `{"receptacle_class":"drawer"}` | `∅` | `∅` | `At($r)` |
| 1:NavigateTo:1 | NavigateTo | `{"receptacle_class":"bed"}` | `∅` | `∅` | `At($r)` |
| 1:TransferObject:1 | TransferObject | `{"receptacle_class":"bed"}` | `At($r), In($o, $r)` | `At($r)` | `Holding($o)` |
| 2:NavigateTo:1 | NavigateTo | `{"receptacle_class":"countertop"}` | `∅` | `∅` | `At($r)` |
| 2:TransformObject:1 | TransformObject | `{"appliance_class":"sinkbasin"}` | `Holding($o), At($r)` | `Holding($o), At($r)` | `Cleaned($o)` |
| 3:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"cabinet"}` | `At($r)` | `At($r)` | `Open($r)` |
| 3:NavigateTo:1 | NavigateTo | `{"receptacle_class":"cabinet"}` | `∅` | `∅` | `At($r)` |
| 3:TransformObject:1 | TransformObject | `{"appliance_class":"microwave"}` | `Holding($o), At($r)` | `Holding($o), At($r)` | `Heated($o)` |
| 4:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"cabinet"}` | `At($r)` | `At($r)` | `Open($r)` |
| 4:NavigateTo:1 | NavigateTo | `{"receptacle_class":"cabinet"}` | `∅` | `∅` | `At($r)` |
| 4:TransferObject:1 | TransferObject | `{"receptacle_class":"fridge"}` | `At($r), Open($r), In($o, $r)` | `At($r), Open($r)` | `Holding($o)` |
| 5:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"drawer"}` | `At($r)` | `At($r)` | `Open($r)` |
| 5:NavigateTo:1 | NavigateTo | `{"receptacle_class":"drawer"}` | `∅` | `∅` | `At($r)` |
| 5:TransferObject:1 | TransferObject | `{"receptacle_class":"drawer"}` | `At($r), Open($r), In($o, $r)` | `At($r), Open($r)` | `Holding($o)` |
| 6:NavigateTo:1 | NavigateTo | `{"receptacle_class":"countertop"}` | `∅` | `∅` | `At($r)` |
| 6:TransformObject:1 | TransformObject | `{"appliance_class":"sinkbasin"}` | `Holding($o), At($r)` | `Holding($o), At($r)` | `Cleaned($o)` |
| 7:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"drawer"}` | `At($r)` | `At($r)` | `Open($r)` |
| 7:NavigateTo:1 | NavigateTo | `{"receptacle_class":"drawer"}` | `∅` | `∅` | `At($r)` |
| 8:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"cabinet"}` | `At($r)` | `At($r)` | `Open($r)` |
| 8:NavigateTo:1 | NavigateTo | `{"receptacle_class":"cabinet"}` | `∅` | `∅` | `At($r)` |
| 8:TransformObject:1 | TransformObject | `{"appliance_class":"fridge"}` | `Holding($o), At($r)` | `Holding($o), At($r)` | `Cooled($o)` |
| 9:NavigateTo:1 | NavigateTo | `{"receptacle_class":"garbagecan"}` | `∅` | `∅` | `At($r)` |
| 10:ManipulateContainer:1 | ManipulateContainer | `{"receptacle_class":"cabinet"}` | `At($r)` | `At($r)` | `Open($r)` |
| 10:NavigateTo:1 | NavigateTo | `{"receptacle_class":"cabinet"}` | `∅` | `∅` | `At($r)` |
| 10:TransferObject:1 | TransferObject | `{"receptacle_class":"fridge"}` | `At($r), Open($r), In($o, $r)` | `At($r), Open($r)` | `Holding($o)` |
| 10:TransformObject:1 | TransformObject | `{"appliance_class":"microwave"}` | `Holding($o), At($r)` | `Holding($o), At($r)` | `Heated($o)` |
| 11:NavigateTo:1 | NavigateTo | `{"receptacle_class":"countertop"}` | `∅` | `∅` | `At($r)` |

## 附录 B · 24 局逐局拒止点

原封存合计 542 步和 76 个逐局去重 Module 计数。CPU 重放为 535 步。列“步数”为原封存→CPU 重放，“精确”指逐步回执一致。任务对象和目的地来自公开任务摘要，点灯任务的目的地为灯类。224 个 ready 提案分别为导航 177、开容器 5、拿取 42。六局结束时已有具名待办子目标，其余 18 局未形成可见具名待办。

| development 局 | 任务对象→目的地 | 步数 | 不同 Module | 精确 | ready 数 |
|---|---|---:|---:|---|---:|
| `reuse:P0:0` | laptop → desk | 10→10 | 2 | 是 | 6 |
| `reuse:P0:1` | soapbottle → drawer | 16→16 | 2 | 是 | 13 |
| `reuse:L0:0` | pillow → desklamp／点灯 | 26→26 | 4 | 是 | 9 |
| `reuse:L0:1` | alarmclock → desklamp／点灯 | 2→2 | 2 | 是 | 1 |
| `reuse:W0:0` | mug → coffeemachine／Cleaned | 11→11 | 3 | 是 | 34 |
| `reuse:W0:1` | soapbar → toilet／Cleaned | 2→2 | 2 | 是 | 9 |
| `reuse:H0:0` | potato → garbagecan／Heated | 34→34 | 4 | 是 | 13 |
| `reuse:H0:1` | potato → garbagecan／Heated | 34→34 | 4 | 是 | 13 |
| `reuse:C0:0` | tomato → microwave／Cooled | 26→26 | 3 | 是 | 1 |
| `reuse:C0:1` | pan → stoveburner／Cooled | 26→26 | 3 | 是 | 1 |
| `reuse:D0:0` | spraybottle → garbagecan ×2 | 2→2 | 1 | 是 | 3 |
| `reuse:D0:1` | creditcard → shelf ×2 | 4→4 | 2 | 是 | 36 |
| `reuse:W1:0` | mug → coffeemachine／Cleaned | 37→35 | 4 | 否 | 10 |
| `reuse:W1:1` | kettle → cabinet／Cleaned | 36→34 | 4 | 否 | 13 |
| `reuse:P1:0` | lettuce → countertop | 33→33 | 4 | 是 | 10 |
| `reuse:P1:1` | dishsponge → cabinet | 39→39 | 4 | 是 | 13 |
| `reuse:C1:0` | pot → stoveburner／Cooled | 38→36 | 4 | 否 | 1 |
| `reuse:C1:1` | bowl → microwave／Cooled | 52→52 | 4 | 是 | 10 |
| `reuse:L1:0` | laptop → desklamp／点灯 | 9→9 | 3 | 是 | 7 |
| `reuse:L1:1` | watch → desklamp／点灯 | 9→9 | 3 | 是 | 9 |
| `reuse:H1:0` | apple → diningtable／Heated | 38→37 | 4 | 否 | 1 |
| `reuse:H1:1` | mug → coffeemachine／Heated | 27→27 | 3 | 是 | 1 |
| `reuse:D1:0` | cd → garbagecan ×2 | 6→6 | 3 | 是 | 2 |
| `reuse:D1:1` | watch → dresser ×2 | 25→25 | 4 | 是 | 8 |

以下列出全部 ready 提案，同元组用次数合并。每条括号内为具体范围值，字段名为 receptacle_class。完整元组可按三个族展开。导航 go to r 对应 (At(r), NavigateTo, go to r, scope, ∅, ∅)。开容器 open r 对应 (Open(r), ManipulateContainer, open r, scope, At(r), At(r))。拿取 take o from r 对应 (Holding(o), TransferObject, take o from r, scope, At(r) ∧ In(o,r), At(r))。本表所有拿取拒止的受体都是固定表面。

- `reuse:P0:0`（无可见具名待办） · `go to bed 1` (bed)、`go to desk 1` (desk)、`go to garbagecan 1` (garbagecan)、`go to laundryhamper 1` (laundryhamper)、`go to shelf 1` (shelf)、`go to sidetable 1` (sidetable)。
- `reuse:P0:1`（无可见具名待办） · `go to bathtubbasin 1` (bathtubbasin)、`go to countertop 1` (countertop)、`go to countertop 2` (countertop)、`go to garbagecan 1` (garbagecan)、`go to handtowelholder 1` (handtowelholder)、`go to handtowelholder 2` (handtowelholder)、`go to handtowelholder 3` (handtowelholder)、`go to handtowelholder 4` (handtowelholder)、`go to sinkbasin 1` (sinkbasin)、`go to sinkbasin 2` (sinkbasin)、`go to toilet 1` (toilet)、`go to toiletpaperhanger 1` (toiletpaperhanger)、`go to towelholder 1` (towelholder)。
- `reuse:L0:0`（`Holding(pillow 1)`、`Holding(pillow 2)`） · `go to desk 1` (desk)、`go to dresser 1` (dresser)、`go to garbagecan 1` (garbagecan)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to shelf 4` (shelf)、`go to shelf 5` (shelf)、`go to shelf 6` (shelf)。
- `reuse:L0:1`（无可见具名待办） · `open safe 1` (safe)。
- `reuse:W0:0`（无可见具名待办） · `go to cabinet 1` (cabinet)、`go to cabinet 10` (cabinet)、`go to cabinet 11` (cabinet)、`go to cabinet 12` (cabinet)、`go to cabinet 13` (cabinet)、`go to cabinet 14` (cabinet)、`go to cabinet 15` (cabinet)、`go to cabinet 16` (cabinet)、`go to cabinet 17` (cabinet)、`go to cabinet 18` (cabinet)、`go to cabinet 19` (cabinet)、`go to cabinet 2` (cabinet)、`go to cabinet 20` (cabinet)、`go to cabinet 21` (cabinet)、`go to cabinet 22` (cabinet)、`go to cabinet 23` (cabinet)、`go to cabinet 3` (cabinet)、`go to cabinet 4` (cabinet)、`go to cabinet 5` (cabinet)、`go to cabinet 6` (cabinet)、`go to cabinet 7` (cabinet)、`go to cabinet 8` (cabinet)、`go to cabinet 9` (cabinet)、`go to coffeemachine 1` (coffeemachine)、`go to diningtable 1` (diningtable)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:W0:1`（无可见具名待办） · `go to bathtubbasin 1` (bathtubbasin)、`go to garbagecan 1` (garbagecan)、`go to handtowelholder 1` (handtowelholder)、`go to sidetable 1` (sidetable)、`go to sinkbasin 1` (sinkbasin)、`go to toilet 1` (toilet)、`go to toiletpaperhanger 1` (toiletpaperhanger)、`go to towelholder 1` (towelholder)、`go to towelholder 2` (towelholder)。
- `reuse:H0:0`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:H0:1`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:C0:0`（无可见具名待办） · `open microwave 1` (microwave)。
- `reuse:C0:1`（无可见具名待办） · `open microwave 1` (microwave)。
- `reuse:D0:0`（`In(spraybottle 1, garbagecan 1)`、`In(spraybottle 2, garbagecan 1)`、`In(spraybottle 3, garbagecan 1)`） · `take spraybottle 1 from countertop 2` (countertop)、`take spraybottle 2 from countertop 2` (countertop)、`take spraybottle 3 from countertop 2` (countertop)。
- `reuse:D0:1`（In ×36） · `take creditcard 1 from dresser 1` (dresser) ×12、`take creditcard 2 from dresser 1` (dresser) ×12、`take creditcard 3 from dresser 1` (dresser) ×12。
- `reuse:W1:0`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:W1:1`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:P1:0`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:P1:1`（无可见具名待办） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:C1:0`（无可见具名待办） · `open fridge 1` (fridge)。
- `reuse:C1:1`（`Cooled(bowl 2)`） · `go to coffeemachine 1` (coffeemachine)、`go to fridge 1` (fridge)、`go to garbagecan 1` (garbagecan)、`go to microwave 1` (microwave)、`go to sinkbasin 1` (sinkbasin)、`go to stoveburner 1` (stoveburner)、`go to stoveburner 2` (stoveburner)、`go to stoveburner 3` (stoveburner)、`go to stoveburner 4` (stoveburner)、`go to toaster 1` (toaster)。
- `reuse:L1:0`（无可见具名待办） · `go to armchair 1` (armchair)、`go to diningtable 1` (diningtable)、`go to shelf 1` (shelf)、`go to sidetable 1` (sidetable)、`go to sidetable 2` (sidetable)、`go to sidetable 3` (sidetable)、`go to sofa 1` (sofa)。
- `reuse:L1:1`（无可见具名待办） · `go to armchair 1` (armchair)、`go to armchair 2` (armchair)、`go to diningtable 1` (diningtable)、`go to dresser 1` (dresser)、`go to ottoman 1` (ottoman)、`go to sidetable 1` (sidetable)、`go to sidetable 2` (sidetable)、`go to sidetable 3` (sidetable)、`go to sofa 1` (sofa)。
- `reuse:H1:0`（无可见具名待办） · `open fridge 1` (fridge)。
- `reuse:H1:1`（`Heated(mug 1)`） · `take mug 1 from countertop 1` (countertop)。
- `reuse:D1:0`（`In(cd 2, garbagecan 1)`、`In(cd 4, garbagecan 1)`） · `take cd 2 from desk 1` (desk)、`take cd 4 from desk 1` (desk)。
- `reuse:D1:1`（无可见具名待办） · `go to desk 1` (desk)、`go to dresser 1` (dresser)、`go to shelf 1` (shelf)、`go to shelf 2` (shelf)、`go to shelf 3` (shelf)、`go to shelf 4` (shelf)、`go to shelf 5` (shelf)、`go to shelf 6` (shelf)。

### 可复现断点

- L0:1 两步后拦截 open safe 1。第二步请求 go to drawer 1，导航网络实际选择 go to safe 1。公开反馈变为 safe 关闭，当时只有抽屉的开合实现。回放与封存逐步一致。
- D0:0 走到 countertop 2，公开可见三只 spraybottle。拿取目标 Holding(spraybottle 1) 需 At(countertop 2) ∧ In(spraybottle 1,countertop 2)，保持 At(countertop 2)。当前有 bed 的同签名拿取权重，countertop 作用域不相等。即使放开取物调用，随后 In(spraybottle 1,garbagecan 1) 仍缺可执行资格输出。
- H1:1 请求 open cabinet 9，网络实际选择 open cabinet 1，反馈 Nothing happens.。走到 countertop 1 看到 mug 时，take mug 1 from countertop 1 被范围拦截。该局全程与封存回执一致。
- C1:1 公开反馈称物体位于 cabinet 13 表面，随后 open cabinet 13 失败。这说明类名本身无法决定具体实例可开，v4 范围归并还需用公开实例状态约束可开闭候选。
