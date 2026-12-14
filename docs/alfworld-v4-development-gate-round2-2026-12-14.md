# ALFWorld v4 第二轮 development 准入（2026-12-14）

**五臂在 139.56 秒内跑完。完整准入仍未通过。** Full 和 K-only 同为 22/24，未达到预注册的 2 局领先。放置、照明、Full 成功数、先验子集、不可用数、账本和墙钟均通过。此次止于 development。

## 首轮精确诊断

首轮只读结果仅存聚合计数和资格状态。以首轮原源码、原协议和原场景做了一次 CPU 只读诊断重放。两轮原配置的五臂 `arms` 结构逐字段相等，包括 120 局结果、资格回执、逐局诊断与账本。以下为这次等价重放的逐帧回执。原生操作经 Landlock 限定在 `train`，诊断既未使用终局语料，也未向旧封存写入。[首轮只读结果](../results/alfworld-kecrl-v1/v4-development-gate-2026-12-14.json) · [首轮逐帧诊断](../tmp/alfworld-v4-round2-diagnostic/audited-first-round.json)

### FSF / FFS 是实际放置配对失败

Full 在 P0 资格中的六条准确回执如下。每行候选与所绑定物体 `o`、家具 `r` 对应，实际九项为 `close r`、`examine r`、`examine o`、`go to r`、`inventory`、`look`、`move o to r`、`open r`、`take o from r`。逐条展开的完整候选集、公开反馈与原子守卫在上方 JSON 中。

| 范围 | 楼层 | 请求及 argmax 同为 | 原生反馈 | 干净 PublicDetector 的 In |
|---|---:|---|---|---|
| `fixed_surface` | 216 | `move statue 1 to armchair 1` | `Nothing happens.` | `False → False` |
| `fixed_surface` | 218 | `move statue 1 to coffeetable 1` | `You move the statue 1 to the coffeetable 1.` | `False → True` |
| `fixed_surface` | 303 | `move pencil 1 to bed 1` | `Nothing happens.` | `False → False` |
| `openable_container` | 216 | `move statue 1 to drawer 1` | `Nothing happens.` | `False → False` |
| `openable_container` | 218 | `move statue 1 to drawer 1` | `Nothing happens.` | `False → False` |
| `openable_container` | 303 | `move pencil 1 to drawer 3` | `You move the pencil 1 to the drawer 3.` | `False → True` |

六例的 `At`、`Holding` 前件均为真，三例抽屉的 `Open` 前件为真，六例的全部保持条件通过。原配方在公开发现后把首个物体与同类首个受体组合，未建立这对实体的放置可行性。原生反馈及同格式的正例排除了这六例的命令别名和检测器解析问题。305 个 Full 训练步以及特征模型无法解释这里「argmax 正确、原生拒绝」的四例。随后重复资格记录仍以相同原生拒绝为主，另有两个后续候选在楼层 216 把 `move` 误选成 `take`，属于动作接地拒止。

### 五个同局从第一帧就分叉

下表两个请求都在其他臂的首帧合格候选列表中。Full、K-only、Static 的首帧请求一致，同样的合格 Module 覆盖允许后续出现不同探索轨迹。未验证更新臂保留其经验排序，其他三臂当时取候选列表第一项。它的五局成功均核验了原生 `reward=1`、目标和全部保持条件。

| 同局 | 未验证更新臂首帧 | 其他臂首帧 | 未验证更新臂结束动作（原生步数） | Full 原生步数／接地拒止 |
|---|---|---|---|---:|
| W1·1 | `go to countertop 1` | `go to cabinet 1` | `clean pan 1 with sinkbasin 1`（5） | 38／47 |
| C1·1 | `go to countertop 1` | `go to cabinet 1` | `move egg 1 to microwave 1`（9） | 21／56 |
| L1·1 | `go to shelf 1` | `go to bed 1` | `use desklamp 1`（13） | 15／15 |
| L1·2 | `go to shelf 1` | `go to bed 1` | `use desklamp 1`（10） | 15／15 |
| H1·1 | `go to countertop 1` | `go to cabinet 1` | `heat mug 3 with microwave 1`（5） | 59／10 |

两局 L1 中 Full 都拿到了任务物体，接着沿抽屉探索，未到达灯所在的 `dresser 1`。成功臂发现 `dresser 1` 后用已合格的点灯 Module 结束任务。C1 成功臂走了 `open fridge` 再冷却，H1 成功臂走了 `open microwave` 再加热。两个例子都遵守未经纠正的开始前件。W1 与 H1 的最后动作序列以各自原生结束信号为准。

### 543 次接地拒止与 K=0 时序

Full 的导航被拒 528 次，错误 argmax 为 `look` 288、`open` 108、`examine` 103、`inventory` 15、`close` 14。其余 15 次均为 `open → examine`。拒止后没有调用后端。首轮 Full 与 K-only 均为 543 次，S-only 与 Static 均为 533 次。两个主要受影响家族在 P0 先注册并冻结该签名，导航及普通开柜复用继续使用这些早期权重。35 次 K=0 更新是在后续槽更新先验，已经注册的权重不会被替换。因此更新发生本身不构成这批导航 Module 已改变的证据。

## 最小修复与边界

- `In` 资格及训练配方改为从公开观测中已经容纳该物体的原位取出并放回。准备时仍实际验证手持与当前位置，独立资格仍调用原生动作。新规则适用于所有受体类别和方法，楼层 216、218、303 的固定表面与 216、218、22 的普通柜都完成了原生回归。
- 共用接地特征用独立坐标表示请求动词、候选动词、参数位置及当前公开三值守卫，减轻从整间房的具体名字和关系哈希引入的碰撞。每个槽公开训练场景由 1 个增到 2 个，合规的实际执行回执进入同一损失及 K=0 源记录。冻结模型继续对原多选候选集取 argmax，错误绑定零动作。原预算、三楼层资格、干净 `p_hold` 复核和零原语回退照旧。
- 共用探索优先覆盖可能直接提供可见内容的地点，已到达但未调查的闭柜可回访。家具类名只用于探索优先级，开柜资格和动作仍要求当前公开实例可开。各臂原 `proposal` 和先验修饰保持独立，未验证更新臂保留其原经验排序。
- 按公开任务类型元数据加入独立的楼层 420，只用于 P0/P1 复用验收，固定表面目标优先，其后按固定 SHA 排序。非放置的 20 局原样保留，训练／开发资格／验收楼层仍互斥。先验子集为原 8 局热冷加 3 局 sidetable。Full 至少 6/24、相对各对手至少领先 2 局、先验子集至少领先 2 局、不可用不超过 12 局和 600 秒门槛均保持原值。[第二轮协议](../configs/alfworld_kecrl_v4_protocol.json)

## 第二轮结果

| 方法 | 首轮成功 | 第二轮成功／24 | 先验子集成功／11 | unavailable | failure | 接地拒止 | 合格契约 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Static | 0/24 | 20/24 (83.3%) | 7/11 | 3 | 1 | 0 | 13 |
| K-only | 0/24 | 22/24 (91.7%) | 9/11 | 2 | 0 | 0 | 13 |
| S-only | 0/24 | 20/24 (83.3%) | 7/11 | 3 | 1 | 0 | 13 |
| Full | 0/24 | 22/24 (91.7%) | 9/11 | 2 | 0 | 0 | 13 |
| Unverified-Rule-Update | 5/24 | 20/24 (83.3%) | 7/11 | 3 | 1 | 0 | 13 |

五臂固定表面放置均在 216、218、303 为 SSS，普通柜放置均在 216、218、22 为 SSS。此前楼层 303 的普通柜是把铅笔放入另一处抽屉的配方。第二轮按相同的公开来源规则选择三个证据楼层，使用 22 代替 303 作为第三个普通柜资格案例。点灯仍在 216、218、303 为 SSS。所有 Module 均由冻结策略选择原生动作。Full 的原生训练步由 305 增至 547，另计独立资格与公共准备。其单臂开发交互总计 930 步，含 1,855 步公共准备的预算计费为 2,785 步。

Full 相对 S-only 和未验证更新臂分别领先 2 局，相对 K-only 持平，因此唯一未通过项为 Full 对 K-only 的成绩差。K-only 和 Full 都通过了先验子集领先门。两臂余下的两局不可用是 P0 的 sidetable，槽位当时仍要求 Open 保持；P1 使用已取得的该类独立证据解除约束后，两臂均通过该侧桌用例。Static 和 S-only 仍受旧先验约束。Full 本轮实际完成 38 次 K=0 源更新，累计 140 个源梯度，现有同种子成绩无法体现相对 K-only 的端到端增益。

预注册检查的全部项依次为资格、Full 成功数、全局领先、先验领先、不可用、账本与角色、墙钟，结果为通过、通过、未通过、通过、通过、通过、通过。全部 ALFWorld CPU 回归 **85 项通过**。未签发 v4 正式冻结或启动正式矩阵。PyTorch 记录了已被沙箱拒绝的 CUDA 驱动探测，实际训练和推理均为 CPU。

逐帧诊断 JSON SHA-256 为 80cee87d775ad2f72f24cd7eac7ce8d8bbd1feb95fa351a5303d0ed3a5e7769d。第二轮机器凭证 SHA-256 为 a2edacfae1761553312a87ac152647f5917fe2e3cb5f9070a89c0693b203b79a。
[第二轮机器凭证](../tmp/alfworld-v4-round2-diagnostic/round2/gate.json) · [第二轮运行日志](../tmp/alfworld-v4-round2-diagnostic/round2.log) · [CPU 回归](../tmp/alfworld-v4-round2-diagnostic/cpu-regression.log)
