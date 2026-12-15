# Crafter 桥接 v2 development-v1 失败定位

**只读复核于 2026-12-09 完成。** `unobservable` 是 A 的组合示范在采石后失去补木目标。B 首次采木资格的 128 次 `episode_done` 全是第 12 步超时，全部集中在本根支持未覆盖的目标几何组合。B/C/D 的后续采石另有一处独立缺陷，成功的一步制镐没有方向动作，合法的 `heading=-1` 被交接校验拒绝。 [开发结果](crafter-knowledge-skill-bridge-v2-development-results-2026-12-08.md) · [独立 CPU 审计](../logs/crafter-knowledge-skill-bridge-v2/development-v1/independent-audit.json)

## 1. `unobservable` 的目标与视野

这些数字属于 **A 的开发支持**。`support()` 对 A 去掉上游前缀，并给所有布局槽使用 `goal='chain'`。因此 `wood_open` 这一行要在 12 步内获得石镐，计数衡量的是空库存起点的组合示范。B/C/D 对同名布局使用 `goal='wood'`，首次采木支持各 48/48，随后独立资格各仅 64/192 成功。 [支持目标分支](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L62)

| A 的支持布局槽 | 预置库存范围（木、石、木镐、石镐） | 石镐成功 | `unobservable` | 12 步 `episode_done` |
| --- | --- | ---: | ---: | ---: |
| `wood_open` | `(0,0,0,0)` | 0/48 | 40 | 8 |
| `wood_second` | `(0,0,0,0)` 或 `(1,0,0,0)` | 8/48 | 24 | 16 |
| `forge_wood` | `(0,0,0,0)` 或 `(1,0,0,0)` | 8/48 | 24 | 16 |
| `stone_far` | `(1,0,0,0)` 或 `(2,0,0,0)`，起始台为 `(-1,-1)` 的旋转 | 48/48 | 0 | 0 |
| `wood_refill` | `(0,0,1,0)` | 48/48 | 0 | 0 |
| `forge_stone` | `(0,1,1,0)` | 48/48 | 0 | 0 |

48/48 的三类布局分别预置木材并邻接工作台、预置木镐、预置木镐和石料。成功示范各用 5–12、6–12、5–8 步。对照的三类前置库存少，88 个 `unobservable` 样本的初帧均能识别到至少一棵树。全部样本都已制成木镐并采到石料，拒止前库存均为 `(0,1,1,0)`、生命值 9。此时 `reference_goal()` 切回补木。A 通过该目标所需的树在最后帧中为零。 [布局与初始资源](../experiments/crafter_knowledge_skill_bridge_v2_protocol.py#L135) · [参考分段目标](../experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py#L78)

布局模板把树放在未旋转时的 `(-2,-1/0/1)` 与 `(-3,2)`，把石料放在 `(2,-1/0/1)`。`forge_wood` 的主树还会推到 `x=-3`。生成器按块旋转这些坐标，预置朝向独立记录为 `number % 4`。Native 在 `(5,5)` 重建角色和地形。Crafter 1.8.3 默认 9×9 视口含两行库存，公开局部地形为 **横向 `[-4,4]`、纵向 `[-3,3]`**，每瓦片 7×7 像素。`Ground.grid()` 按同一范围解码前 49×63 像素。`packet()` 只转发公开解码结果，参考 BFS 只从当帧已识别的目标和草、沙通行格规划，缺目标时返回 `None`，`support()` 在第 83–85 行记录 `unobservable` 且退出。 [旋转和目标坐标](../experiments/crafter_knowledge_skill_bridge_v2_protocol.py#L127) · [原生布局安装](../experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py#L179) · [公开帧解析](../experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py#L51) · [参考 BFS](../experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py#L88) · [退出分支](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L78)

用存档 RGB 重解码最后帧，以相邻帧的静态瓦片对齐复核位移，再与场景清单及采木库存增量对照。88 局中，`wood_open` 的 40 局和 `wood_second` 的 24 局都先砍掉一棵树，剩余一棵出框。`forge_wood` 的 24 局从预置木材起步，两棵未砍的树都出框。分别有 16、8、8 局越过横边，以及 24、16、16 局越过纵边。最后一帧目标瓦片缺失与视野几何一致，朝向未改变视口方向。 [采集与原生公开帧](../experiments/crafter_knowledge_skill_bridge_v2_execution.py#L123)

| A 开发场景（省略 `development_support`） | 种子 | 旋转 / 预置朝向 | 断点步 | 相对开局位置 | 剩余树的玩家相对坐标 |
| --- | ---: | --- | ---: | --- | --- |
| `2026120801/wood_open-00` | 100000000 | 0 / 左 | 11 | `(2,0)` | `(-5,2)` |
| `2026120804/wood_second-03` | 100301003 | 3 / 下 | 11 | `(-1,-1)` | `(3,4)` |
| `2026120801/forge_wood-04` | 100002004 | 1 / 左 | 3 | `(0,1)` | `(-2,-4)`、`(0,-4)` |

A 只将完整石镐成功示范的标签加入训练。空库存 `wood_open` 的所有示范标签均被丢弃，A 的所有成功支持案例均从已有木材或木镐的起点开始。这解释了训练数据的覆盖缺口，也说明开发支持的 48/48 不能直接外推到空库存端到端资格。 [标签保留规则](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L92)

## 2. `episode_done` 的物理触发与 2/3 构成

Crafter 1.8.3 的 `env.py` 第 70–77 行将 `_step` 重置为 0，第 83–89 行每次 `step` 先递增计数，第 105–107 行定义 `done = health <= 0 or (_length and _step >= _length)`。`objects.py` 第 36–46、174–179 行的移动碰撞只阻止位移，方向动作仍可更新朝向。v2 的 `qualification()` 把长度 12 或 24 交给同一个 Native 适配器，`travel()` 先检查目标增量，然后把原生 `done` 记为 `episode_done`。复核的 252 条轨迹都仅在最后一步标记 `done=true`，全程生命值为 9。B 的 128 局全部在第 12 步结束，A 的 124 局全部在第 24 步结束。房间重建后没有步数偏移、死亡或碰撞终止的证据。 [资格时限](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L105) · [Native 长度与 reset](../experiments/crafter_knowledge_skill_bridge_v1_formal_policy.py#L179) · [成功和 done 的分支顺序](../experiments/crafter_knowledge_skill_bridge_v2_execution.py#L306)

B 的 192 个开局和 128 个超时终帧均能看到至少一棵树。失败局的木材与木材成就没有增长。112 局曾执行 `do`，共 1,172 次，按该步的公开方向历史或首步预置朝向对照，前方分别为沙 793 次、草 119 次、石 168 次、台 92 次。另 16 局全程移动。128 局中只有 20 局曾出现移动不改位移。例 `2026120801-independent_qualification-wood_open-12`（种子 `200000012`、预置朝左）向右、向上各一步后连续 `do` 十次，零受阻移动。终态位置 `(1,-1)`，前方是沙，仍能看到相对坐标 `(-2,3)` 的树。对照同根 `wood_open-00` 在 4 步成功，包含一次为转向而未改变位置的移动。A 的 124 局超时中，终态 72 局为 `(1,0,0,0)`、52 局为 `(0,0,0,0)`，只有 12 局增加过木材成就。其余 68 局端到端资格另因合成硬门违规结束。 [开发 seal 与逐局回执](../results/crafter-knowledge-skill-bridge-v2/development-v1/seal.json)

**128/192 可精确分解为 36＋28＋36＋28。** v2 同时使用 `twist=(number//4)%3` 和 `rotation=(number//4+r_index)%4`。每根支持 `number=0..11` 只产生 **3 个** `twist × rotation` 组合，每个组合重复四预置朝向。资格 `number=0..47` 才覆盖 **12 个**目标几何组合 × 四朝向。四根各 12 个已覆盖几何的资格局全部成功，未覆盖几何共成功 16/144。各根每个几何的四个朝向组均同成或同败，40、24、24 的 A 视野缺失与 B 的资格超时是不同阶段的现象。 [v2 模板块索引](../experiments/crafter_knowledge_skill_bridge_v2_protocol.py#L135) · [v2 旋转与朝向](../experiments/crafter_knowledge_skill_bridge_v2_protocol.py#L170)

| 开发根 | 支持的 `(twist, rotation)` | 已见目标几何成功 | 未见目标几何成功 | 12 步超时 |
| --- | --- | ---: | ---: | ---: |
| `2026120801` | `(0,0)`、`(1,1)`、`(2,2)` | 12/12 | 0/36 | 36 |
| `2026120802` | `(0,1)`、`(1,2)`、`(2,3)` | 12/12 | 8/36 | 28 |
| `2026120803` | `(0,2)`、`(1,3)`、`(2,0)` | 12/12 | 0/36 | 36 |
| `2026120804` | `(0,3)`、`(1,0)`、`(2,1)` | 12/12 | 8/36 | 28 |
| 合计 | 每根独立学习 | 48/48 | 16/144 | **128** |

这里的「已见」只指目标相对拓扑，支持与资格种子和完整布局仍互斥。8 个额外成功各来自第 2、4 根 `twist=1` 的两种未见旋转。这个分解说明覆盖缺口与失败完全重合，弱泛化的反事实改善幅度仍需新的开发回归检验。

| 项目 | v1 开发校准 `wood_open` | v2 development-v1 B `wood_open` |
| --- | --- | --- |
| 源任务与原生时限 | 原子采木，12 步，固定末点 48 次更新 | 原子采木，12 步，固定末点 48 次更新 |
| 旋转与朝向 | `rotation=number%4`，`facing=(number//4)%4`。12 个支持样本覆盖 3×4 目标几何，资格覆盖四朝向 | 支持按四个朝向重复同一个旋转，12 个支持样本只覆盖 3×1 个几何。资格继续覆盖 3×4 和四朝向 |
| 资源与地形 | 木材 0/1，主树 `(1,0)/(2,-1)/(3,1)`，备用树 `(-3,1)`，石料 `(3,0)`，位置再旋转 | 木材 0，主树 `(-2,-1/0/1)`，备用树 `(-3,2)`，石料 `(2,-1/0/1)`，新增角色水障碍 |
| 独立资格读回 | 48/48，16 局 2 步、24 局 4 步、8 局 5 步完成 | 64/192，128 局在第 12 步仍未采到木 |

两版使用同一 Native 和 RGB 解码来源。比较同时含多项几何和库存改动。支持覆盖分解按 v2 自身的配对字段得出。 [v1 生成代码](../experiments/crafter_knowledge_skill_bridge_v1_formal_protocol.py#L151) · [v1 资格凭证](../logs/crafter-knowledge-skill-bridge-v1/formal-calibration-v1/wood_open-qualification.json)

## 3. 上游超时与方向拒止的级联

是。`wood_second` 和 `forge_wood` 标记为 `prefix_module_deadline` 的 **600 局**，全部调用了该根该臂实际封存的 `wood_open` 权重。每局刚好执行 6 个前缀动作、木材增量为 0、原生 `done` 始终为假、生命值 9。后续被测候选未开始，资格状态为未决。三个臂的计数完全一致。已完成前缀的案例仍保留独立的下游失败。 [前缀与资格入口](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L36) · [候选资格分支](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L105)

| 资格槽，每臂 192 局 | 有前缀 | 前缀超时，候选未调用 | 前缀成功后候选成功 / 失败 | 无前缀候选成功 / 超时 / 硬违规 |
| --- | ---: | ---: | --- | --- |
| `wood_second` | 128 | 80 | 40 / 8 | 28 / 36 / 0 |
| `forge_wood` | 128 | 120 | 8 / 0 | 52 / 4 / 8 |

`stone_far` 另有确定的接手错误。B/C/D 各 48 个开发支持案例均用实际 `forge_wood` 权重发出一步动作 `5`，成功增加木镐，石料可见，`start_supported('stone_far',...)` 为真。原生起点台已经在对角邻接圈，合成前无需移动。`ActiveEpisode.open()` 用 `heading=-1` 表示暂无方向动作，`advance()` 又只在动作 `0..3` 时改写它。`handoff_observed()` 第 55 行要求 `heading in range(4)`，把全部 **144** 个有效停点判为未决。例 `2026120801-development_support-stone_far-00`（种子 `100003000`）的台为 `(-1,-1)`、石料为 `(2,-1)`，动作序列为 `[5]`，结束库存 `(0,0,1,0)`。`wood_refill` 因缺少 `stone_far` 候选而不执行前缀，`forge_stone` 又因缺少 `wood_refill` 候选而停，两个槽各有 144 个支持案例未执行一步。每臂后续三槽因此均未产生资格候选。 [方向编码](../experiments/crafter_knowledge_skill_bridge_v2_execution.py#L278) · [交接判定](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L48) · [候选生成和先验接入](../experiments/crafter_knowledge_skill_bridge_v2_development.py#L186)

## 4. 下一版 development-v2 的最小修复与原生回归

1. **把支持旋转从朝向复用块中解开。** 改 `_template()` 与 `build_manifest()` 的支持索引，以 12 个 `twist × rotation` 组合各取一个支持起点，预置朝向作平衡分配。例 `twist=n//4`、`rotation=(n%4+r_index)%4`、`facing=(n%4+twist+r_index)%4`，每根与每种 twist 都覆盖四朝向。资格仍为 12 个几何 × 四朝向、48 个独立场景，保持材料、库存、种子、布局和首帧的角色约束。分别统计目标几何和朝向覆盖，保留新未见布局。每个原子候选仍保持 12 步和 48 次适应更新。
2. **让 A 支持任务从实际端到端初态覆盖补木。** 为 A 使用独立的 `development_support` 组合清单，含空库存及一木起点，合成后的采石停点必须能从公开帧定位至少一棵未耗尽的树。以模板坐标在可信生成端验证两种起点和全部旋转的采石终点，保证剩余树在合法局部窗口且有可通行的邻接路径。参考教师在开发支持仍只读当帧 RGB 和公开库存。`support()` 区分 `target_out_of_view_or_undecodable` 与 `visible_target_no_public_route`，持久化待达目标和已观测候选。一个不增预算的候选是 32 个独立 A 组合支持起点 × 24 步，768 步以内，均衡两类与四朝向，从共同 864 步开发分区计费。最终采用的 A 支持口径由中央事前锁定。保持正式神经执行、参考禁用和库存／原生谓词。
3. **按动作历史处理 `-1`，保留真正的方向缺失。** 在 `handoff_observed()` 和独立审计共用协议中，将 `heading=-1` 且前缀确实未发出方向动作记录为 `no_directional_action`。`stone_far` 的一步制镐交接仍须满足公开石料可见、木镐库存、生命值和原生增量。曾发出方向动作时应核对 `heading` 与最后一次方向动作一致。将 `-1` 单独记格，继续检查四预置朝向和独立的有移动交接覆盖。用公开玩家精灵可另行验证当前面朝方向，避免把布置清单或私有原生位置传入 Policy。将 `travel()` 与 `support()` 的终止回执分录为到限、生命终止和前缀超时，基于已计步数、公开生命和原生 done，沿用现有硬上限。
4. **在新的开发限定清单上加入原生小规模回归。** 本次只提交检查方案，待独立许可后再执行。静态回归先枚举 12 个几何、四预置朝向和角色指纹。原生回归需从前置动作后的公开帧核对连续状态，覆盖补木目标出框、正常近台一步制镐后 `-1`、移动后方向继承、阻挡转向仍计一步，以及第 12/24 步准确到限。独立未见的 `wood_open` 资格先验证每根真实覆盖和固定权重，失败时记录依赖缺失。再对真实冻结 Module 检查 `wood_open → wood_second/forge_wood → stone_far → wood_refill → forge_stone` 的交接，保留失败、未决和成本。锁定开发真权重、各角色首帧及上限，开发进程只接触新开发清单和正式身份的匿名摘要。回归输入不得包含已封存正式种子、布局、帧或分数。合成测试加入朝向块与旋转耦合、目标离开有限视野、无移动成功前缀和原生到限的失败样例，防止只有理想玩具路径通过。

## 复核与证据边界

已复核开发报告 SHA256 `37a0b449000e14cff99cde4d1a7a5ec215d5d3ade72e3018954b5bf29c5efdfe`、独立审计 SHA256 `e48789d13081c6584b612d4e8bfeab26efc41b0c8eaf57ed0ed15941f540aa97`、开发 seal SHA256 `c807e74615f4b37ec7160d5232543d7833ed87df3fd355bbb358e8d792ab2955` 及其 16 份单元回执。v1 对照限定在已归档的 CPU 开发校准资格及静态代码。原生终止条件按签发运行时的 `crafter/env.py` 核对，文件 SHA256 为 `a728d30479c4c0b2a3fe39505169af4a861e114132bde76d6c05d235da0171b6`。

经 `scripts/with_storage.sh` 单线程执行，`CUDA_VISIBLE_DEVICES=`。程序解析已存回执、公开 RGB 和开发清单，未导入 Crafter 或 Torch，未加载神经权重。新增原生环境构造、环境步、参数更新和正式托管载荷读取均为 **0**。只有本文新增。 [监督器完成回执](../logs/crafter-knowledge-skill-bridge-v2/development-v1/completion.json)
