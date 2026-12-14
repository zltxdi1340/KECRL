# ALFWorld v4 单种子 development 准入（2026-12-14）

**完整开发准入未通过，停止在 development。** 未修改门槛，也未生成正式 v4 冻结、启动全矩阵或访问终局语料。

## 原生边界与版本化改动

- 在既有公开 L0 场景，拿起 `pillow 1`、走到灯的家具后，`use desklamp 1` 直接返回 `done=True, reward=1`。`examine desklamp 1` 只返回 `Nothing happens.`。手持目标前连续两次 `use` 都返回点亮反馈，未观察到关灯效果。照明的准备契约保留未知初始灯态，执行前必须验证手持、邻近和灯位于当前家具。在三楼层资格中必须同时观察到 `Toggled=True` 和原生终止奖励 1 才将该案例计为成功。
- C1 的 `cabinet 13` 公开反馈为物体在其表面，`open cabinet 13` 返回 `Nothing happens.`。v4 只有在公开反馈建立可开合实例证据后才提供开容器提案。处理电器继续按实际类型单列，技能范围的归并不会合并世界知识银行。
- v4 将导航、拿取、放置、开合、照明和三种处理分别建为带操作、输出、范围、参数型和守卫的合同。冻结策略对公开实体周边的多个动词及查询干扰项评分，实际选出的指令通过参数检查及前置联合守卫才执行。执行后以干净观测复核有效 `p_hold`，并在已验证到达后才登记 `visited`。空库或不兼容候选返回结构化 `unavailable`。资格为独立楼层三选二，负例和未验证状态按各自口径入账。[控制模块](../experiments/alfworld_kecrl_v4_control.py) · [运行入口](../experiments/alfworld_kecrl_v4_driver.py)

## 开发验收约定

种子 `2026121101`，五臂共用 12 槽 × 2 局。训练、开发资格与验收分别限定在互斥楼层。按已锁定规则，先验子集为 H0、C0、C1、H1 各两局。事前为 P0/P1 优先挑固定表面目标，但验收楼层的候选中没有该类任务。固定表面的错误先验阻断由独立原生边界和联合守卫回归覆盖，成对成功率只检验热／冷子集。

五臂从相同随机种子重新初始化低层策略。S-only、Full 使用现有 K=0 多源联合更新。Full、K-only 按槽恢复 v3.8 阶段一已经独立核验的分范围获取证据，未继承旧 Module 权重。开发批次不重新执行旧探针；历史探针消耗属于原账本。所有新增公开准备、训练、资格和复用动作记入开发账本，公共准备只物理执行一遍并按同额计入各臂。正式配置预算保留 48,000 步/格、7,200 步终局预留和 v3.8 的 ≥4,096 MiB 显存准入及进程留痕。全程 CPU、CUDA 隐藏，原生子进程 Landlock 只允许读取 `train` 树。[准入协议](../configs/alfworld_kecrl_v4_protocol.json) · [CPU 回归](../logs/alfworld-kecrl-v1/v4-cpu-regression-native-final.log)

首个工程预检因旧分区类要求保留全部角色键，在创建场景前退出。第二个工程预检发现了错误的灯态准备前缀，在出具五臂验收结果前停止。更正后沿用同一楼层、选景排序、种子、预算和指标，执行完整的限时验收。CUDA 版 PyTorch 的后向初始化日志中出现了驱动探测被拒的警告，权重和训练张量均留在 CPU。

## 10 分钟限时验收结果

| 方法 | 成功／24 | 先验子集成功／8 | unavailable | failure | 合格契约 | 原生复用步数 |
|---|---:|---:|---:|---:|---:|---:|
| Static | 0/24 (0.0%) | 0/8 | 18 | 6 | 11 | 825 |
| K-only | 0/24 (0.0%) | 0/8 | 19 | 5 | 11 | 824 |
| S-only | 0/24 (0.0%) | 0/8 | 18 | 6 | 11 | 825 |
| Full | 0/24 (0.0%) | 0/8 | 19 | 5 | 11 | 824 |
| Unverified-Rule-Update | 5/24 (20.8%) | 2/8 | 12 | 7 | 11 | 870 |

| 准入项 | 结果 |
|---|---|
| Full 有至少一条 In 和一条 Toggled 接受三楼层独立资格 | 通过 |
| Full 至少 6/24 原生成功 | 未通过 |
| Full 分别领先 K-only、S-only 和未验证更新臂至少 2 局 | 未通过 |
| 先验子集上 K-only、Full 分别领先 Static、S-only 至少 2 局 | 未通过 |
| Full unavailable 不超过 12/24 | 未通过 |
| 楼层、每步守卫、原生结束与交互账本复核 | 通过 |
| 墙钟不超过 600 秒 | 通过 |

### 未通过的具体断点

Full 在 L0 的点灯契约于楼层 216、218、303 达到 3/3。在 H0 的家电放置契约于楼层 22、24、25 达到 3/3，因而通过最低能力覆盖门。五臂实际注册的 11 个签名相同，固定表面与普通开闭柜的放置签名都没有合格 Module。Full 的执行日志出现 145 次固定表面放置候选缺失、129 次普通开闭容器放置候选缺失和 543 次模型接地拒止。这些重复候选解释了为何局部资格通过仍未转成端到端完成。

Static、S-only 各出现 4 次训练执行前的旧先验守卫阻断，K-only、Full 为 0 次。结果有可观测的守卫行为差异，8 局热冷先验子集上两组仍都为 0 成功。Full 与 S-only 分别完成 35 次 K=0 源更新，各累计 128 个源梯度，验收成功数均为 0。未验证更新臂成功分布在 W1、C1、L1 两局、H1。单个开发种子的这五局用于判定本次领先门未过。

### 资格覆盖与停机诊断

下表列出真实通过或失败的资格候选。楼层后的三位字母分别对应三个环境，S 为成功、F 为有验证状态的失败、U 为未验证或守卫违例。星号为已注册。相同能力在新槽若仍未注册，允许练出新的单一候选；已有 Module 保持冻结。

| 臂 | 槽 | 契约 | 三楼层 | 结果 |
|---|---|---|---|---|
| Static | P0 | `go/At/navigable/receptacle:\|` | 216, 218, 303 | SSS * |
| Static | P0 | `open/Open/openable_container/receptacle:At(r)\|At(r)` | 216, 218, 303 | SSS * |
| Static | P0 | `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)\|At(r)` | 216, 218, 303 | SSS * |
| Static | P0 | `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 216, 218, 22 | SSS * |
| Static | P0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | P0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | L0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | L0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | L0 | `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)\|At(r)+Holding(o)` | 216, 218, 303 | SSS * |
| Static | W0 | `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Static | W0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | H0 | `open/Open/appliance/receptacle:At(r)\|At(r)` | 22, 24, 25 | SSS * |
| Static | H0 | `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Static | H0 | `heat/Heated/appliance/object,microwave:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Static | H0 | `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Static | H0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | H0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | C0 | `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Static | C0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | C0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | D0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | D0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | W1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FFF |
| Static | W1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | P1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | C1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | C1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | L1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | L1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | H1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Static | H1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Static | D1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | P0 | `go/At/navigable/receptacle:\|` | 216, 218, 303 | SSS * |
| K-only | P0 | `open/Open/openable_container/receptacle:At(r)\|At(r)` | 216, 218, 303 | SSS * |
| K-only | P0 | `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)\|At(r)` | 216, 218, 303 | SSS * |
| K-only | P0 | `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 216, 218, 22 | SSS * |
| K-only | P0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | P0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | L0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | L0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | L0 | `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)\|At(r)+Holding(o)` | 216, 218, 303 | SSS * |
| K-only | W0 | `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| K-only | W0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | H0 | `open/Open/appliance/receptacle:At(r)\|At(r)` | 22, 24, 25 | SSS * |
| K-only | H0 | `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| K-only | H0 | `heat/Heated/appliance/object,microwave:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| K-only | H0 | `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| K-only | H0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | H0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | C0 | `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| K-only | C0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | C0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | D0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | D0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | W1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FFF |
| K-only | W1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | P1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | C1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | C1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | L1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | L1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | H1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| K-only | H1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| K-only | D1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | P0 | `go/At/navigable/receptacle:\|` | 216, 218, 303 | SSS * |
| S-only | P0 | `open/Open/openable_container/receptacle:At(r)\|At(r)` | 216, 218, 303 | SSS * |
| S-only | P0 | `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)\|At(r)` | 216, 218, 303 | SSS * |
| S-only | P0 | `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 216, 218, 22 | SSS * |
| S-only | P0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | P0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | L0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | L0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | L0 | `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)\|At(r)+Holding(o)` | 216, 218, 303 | SSS * |
| S-only | W0 | `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| S-only | W0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | H0 | `open/Open/appliance/receptacle:At(r)\|At(r)` | 22, 24, 25 | SSS * |
| S-only | H0 | `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| S-only | H0 | `heat/Heated/appliance/object,microwave:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| S-only | H0 | `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| S-only | H0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | H0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | C0 | `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| S-only | C0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | C0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | D0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | D0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | W1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | W1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | P1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | C1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | C1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | L1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | L1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | H1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| S-only | H1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| S-only | D1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | P0 | `go/At/navigable/receptacle:\|` | 216, 218, 303 | SSS * |
| Full | P0 | `open/Open/openable_container/receptacle:At(r)\|At(r)` | 216, 218, 303 | SSS * |
| Full | P0 | `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)\|At(r)` | 216, 218, 303 | SSS * |
| Full | P0 | `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 216, 218, 22 | SSS * |
| Full | P0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | P0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | L0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | L0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | L0 | `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)\|At(r)+Holding(o)` | 216, 218, 303 | SSS * |
| Full | W0 | `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Full | W0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | H0 | `open/Open/appliance/receptacle:At(r)\|At(r)` | 22, 24, 25 | SSS * |
| Full | H0 | `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Full | H0 | `heat/Heated/appliance/object,microwave:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Full | H0 | `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Full | H0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | H0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | C0 | `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Full | C0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | C0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | D0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | D0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | W1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | W1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | P1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | C1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | C1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | L1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | L1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | H1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Full | H1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Full | D1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | P0 | `go/At/navigable/receptacle:\|` | 216, 218, 303 | SSS * |
| Unverified-Rule-Update | P0 | `open/Open/openable_container/receptacle:At(r)\|At(r)` | 216, 218, 303 | SSS * |
| Unverified-Rule-Update | P0 | `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)\|At(r)` | 216, 218, 303 | SSS * |
| Unverified-Rule-Update | P0 | `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 216, 218, 22 | SSS * |
| Unverified-Rule-Update | P0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | P0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | L0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | L0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | L0 | `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)\|At(r)+Holding(o)` | 216, 218, 303 | SSS * |
| Unverified-Rule-Update | W0 | `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | W0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | H0 | `open/Open/appliance/receptacle:At(r)\|At(r)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | H0 | `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | H0 | `heat/Heated/appliance/object,microwave:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | H0 | `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | H0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | H0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | C0 | `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)\|At(r)+Holding(o)` | 22, 24, 25 | SSS * |
| Unverified-Rule-Update | C0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | C0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | D0 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | D0 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | W1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FFF |
| Unverified-Rule-Update | W1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | P1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | C1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | C1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | L1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | L1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | H1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |
| Unverified-Rule-Update | H1 | `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)\|At(r)+Open(r)` | 216, 218, 303 | FFS |
| Unverified-Rule-Update | D1 | `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)\|At(r)` | 216, 218, 303 | FSF |

资格准备阶段的支持楼层如下。只有同一签名的三个独立楼层可进入资格，支持楼层数不计作所选模型的通过数。

- `clean/Cleaned/appliance/object,sinkbasin:At(r)+Holding(o)|At(r)+Holding(o)` · 22, 24, 25。
- `cool/Cooled/appliance/object,fridge:At(r)+Holding(o)|At(r)+Holding(o)` · 22, 24, 25。
- `go/At/navigable/receptacle:|` · 22, 24, 25, 216, 218, 303。
- `heat/Heated/appliance/object,microwave:At(r)+Holding(o)|At(r)+Holding(o)` · 22, 24, 25。
- `move/In/appliance/object,receptacle:At(r)+Open(r)+Holding(o)|At(r)+Open(r)` · 22, 24, 25。
- `move/In/fixed_surface/object,receptacle:At(r)+Holding(o)|At(r)` · 22, 24, 25, 216, 218, 303。
- `move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)|At(r)+Open(r)` · 22, 24, 25, 216, 218, 303。
- `open/Open/appliance/receptacle:At(r)|At(r)` · 22, 24, 25。
- `open/Open/openable_container/receptacle:At(r)|At(r)` · 22, 24, 25, 216, 218, 303。
- `take/Holding/appliance/object,receptacle:At(r)+In(o,r)|At(r)` · 22。
- `take/Holding/appliance/object,receptacle:At(r)+Open(r)+In(o,r)|At(r)+Open(r)` · 22, 24, 25。
- `take/Holding/fixed_surface/object,receptacle:At(r)+In(o,r)|At(r)` · 22, 24, 25, 216, 218, 303。
- `take/Holding/openable_container/object,receptacle:At(r)+Open(r)+In(o,r)|At(r)+Open(r)` · 22, 24, 25, 216, 218。
- `use/Toggled/appliance/object,receptacle,lamp:At(r)+Holding(o)+In(l,r)|At(r)+Holding(o)` · 216, 218, 303。

Full 中反复出现的诊断计数为 `binding_rejected` 543、`missing:move/In/fixed_surface/object,receptacle:At(r)+Holding(o)|At(r)` 145、`missing:move/In/openable_container/object,receptacle:At(r)+Open(r)+Holding(o)|At(r)+Open(r)` 129、`missing:open/Open/appliance/receptacle:At(r)|At(r)` 42。计数单位为被处理的候选或停止事件，同局可以多次出现，不能相加成局数。

### 计账与预计耗时

| 方法 | 训练 | 开发资格 | development 复用 | 另计公共准备 | 计费合计 |
|---|---:|---:|---:|---:|---:|
| Static | 301 | 400 | 825 | 1372 | 2898 |
| K-only | 305 | 400 | 824 | 1372 | 2901 |
| S-only | 301 | 405 | 825 | 1372 | 2903 |
| Full | 305 | 405 | 824 | 1372 | 2906 |
| Unverified-Rule-Update | 301 | 400 | 870 | 1372 | 2943 |

本次验收耗时 **162.70 秒**，公共准备 19.50 秒。物理合计 9,063 步，共同准备按臂分摊后的预算账本合计 14,551 步。并行实测含准备、模型更新与审计约 **55.70 步/秒**。v3.8 实测单格串行链路为训练侧约 18.0 步/秒、评分侧约 6.86 步/秒。若 v4 将来通过门槛且矩阵训练侧约 60–90 万步、评分侧约 30–60 万步，仍以 **22–39 小时**作为混合设备串行规划区间。当前 CPU 开发吞吐是多臂合计，不可直接用作正式单格速度。

证据 SHA-256 为 `35c5775b755db79926208ae688b1f455ea37e51f0092a494878f500bf9accc23`，准入配置 SHA-256 为 `c8b402df58d2f67b4682ddd103170c05323c921f68693c09860148a1c9d5099e`，验收计划 SHA-256 为 `d673bb9275e7a337282990961c25c98ee4dfa32dcea60ac30c442e2ec45ad078`。82 项 CPU 回归通过。[完整 JSON 凭证](../results/alfworld-kecrl-v1/v4-development-gate-2026-12-14.json) · [运行日志](../logs/alfworld-kecrl-v1/v4-development-gate-native.log)
