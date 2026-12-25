# 复算 Mars 空技术库实验

[协议](protocol.md) · [结果](results.md) · [入口](../../scripts/mars_cold_v32.sh)

在规范目录使用既有 Mars 环境和历史排重清单。工作区镜像只复制代码、测试和文档。

```bash
cd /data/zl202621/KECRL
scripts/mars_cold_v32.sh check
```

默认只读，核对哈希、地图、种子、空库存、实付步数、候选分数、动作、知识证据、资格版本、复用和根级统计。对已经归档的批次使用 `replay` 重跑模拟器，将每个单元的完整未压缩序列逐字节与原轨迹比对。首次生成用 `run`，已有文件必须与本次计算吻合。使用 Python 3.10.22、24 个 CPU 工作进程、每进程 1 线程，离散条件拟合，无梯度训练。运行依赖原主机路径和冻结 v30 的完整性检查。

## 证据

规范目录下的 `results/mars-cold-v32-20261225/` 存储两阶段结果。日志在 `logs/mars-cold-v32-20261225/`。两阶段使用分开的世界与策略种子。世界、控制器、逐生随机种子的公式见[运行器](../../experiments/mars_cold_v32.py)，评分、冻结和资格见[技能实现](../../src/skills/mars_cold_v32.py)。

- `pilot/` 有 2 根 × 3 组 × 840 步，9 个不同地图身份。用于验证接口，单列 5,040 步。
- `open/design.json` 记录依赖、协议、测试、分析入口的摘要和运行配置。`gate.json` 绑定 72 份轨迹及地图身份。根与生命序号相同则要求地图相同，其他身份之间不得重复。预检与历史地图排重通过。模拟器全量重跑额外执行 307,440 步，未增加样本量。
- `open/{根号}-{组名}.gz` 记录每生初始状态、决策、备选项、动作、观测与技能日志。`menu.technology` 每行依次为目标、跨生的条件次数、动作次数、成功次数和评分、仅本生的相同四项。`shadow` 是仅本生评分下的同随机数选择。只在 persistent 组解释为去掉过去评分历史的单步对照。所有根均从 0 编号，原始生命号从 0 开始。
- [预先定义的复算](../../experiments/check_mars_cold_v32.py)生成 `open/audit.json`。逐根结果在 `rows`，汇总在 `summary`，配对差在 `paired`。主指标为 `chain`。对 24 个根差值有放回抽样 20,000 次，种子 250311，取 2.5% 与 97.5% 分位。
- [事后分解](../../experiments/trace_mars_cold_v32.py)生成 `open/exploratory.json`。各版本的观察、检查与调用时间在 `rows[].paths`，用累计步与从 1 开始的生命号表示。筛选根 17、persistent、manufacture/wood_sword 可复算正文例子。地图边缘复核用失败的 `skills` 调用事件的累计步匹配原始动作，检查行动前 `near.up` 或 `near.left` 是否等于 `edge`，死亡优先单列。技术使用失败不从预算中删除。
- [新增回归](../../tests/test_mars_cold_v32.py) 9 项通过，覆盖空库、合成的非游戏配方、跨生资格、错误引用、复验失败、经验切换、被动发现与身份隔离。扩大到相邻 Mars、v29、v30、v31 测试共 128 项通过。日志见 `targeted.log`、`extended.log`、`replay.log` 和 `verify.log`。未跑全仓库测试。

| open 文件 | SHA-256 |
|---|---|
| design.json | `424e5338cd302fc16941a44f1e78b800dfc94db8a45bad058ffa530bfa5a85dd` |
| gate.json | `ee2b9ab4f286ae57e846c483e4d91962dcee3840b33b739e08d3e58f45637a57` |
| audit.json | `b516e74c52e0eb202b03caa7a79a291b57772362d6db0b7a6e99cab3b58e0351` |
| exploratory.json | `0c7331da45978d8be8620b56ad5a4c5b43ebb93e1d64b6ad63753c615be410ba` |
