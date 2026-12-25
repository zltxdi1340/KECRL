# Mars v31 复算与证据索引

[结果](results.md) · [受控发现](protocol.md) · [开放检查](stream.md) · [边界复核](scope.md)

在规范目录 `/data/zl202621/KECRL` 运行。下列入口默认为只读复算。

```bash
cd /data/zl202621/KECRL
scripts/mars_tech_v31.sh check
```

同一脚本的 `run` 参数只生成缺少的批次并检查结果，`replay` 参数会重新执行模拟器并逐字节核对。要求 Python 3.10.22、原环境、冻结 v30 及此前受保护地图身份清单可用。路径和随机性设置在[入口](../../scripts/mars_tech_v31.sh)内。独立证据在 `results/mars-tech-v31-20261225/`，日志在同名 logs 目录。工作区镜像不复制原始轨迹。

## 版本与预算

- v30 锁仍为 `10fa894a071120998f1e7214973c4d672dd110d920472ef044ccd4f2d21e7891`。新增实验保留旧技能和选择器源文件。v31 使用 CPU，实验台 16 个工作进程，开放流和边界 12 个工作进程。离散条件拟合与单步 Policy，无优化器或梯度训练。运行库和源代码绑定见各阶段 design.json。
- 开发台用 2136100000 起的分段种子，每角色间隔 100000，按材料或动作共用匹配种子。开放流两批分别从 2136500000 和 2137000000 起，根间隔 10000，生命编号顺延。边界从 2136800000 起。排除已绑定旧实验与各角色初始图重叠。受控布局的地图哈希为干预前身份，重置参数和实际可见状态另存。
- 开发台 234 步、边界 96 步、两批开放流 100800 步，首遍合计 101130 步。另完整复跑 101130 步。此前有四次单步接口预检，以及一次在发现阶段完成 124 步后遇到序列化比较失败的复跑。复跑与预检不增加样本。
- 原实验台首次运行正确发布 JSON。直接重复调用首发程序时，仓库发布器对内存 tuple 和 JSON array 使用 Python 相等判断，导致 frozen.json 重发校验失败。临时文件和原文件 SHA 相同，未改原文件。统一入口改走 [只读复跑核验](../../experiments/check_mars_tech_v31.py)，按相同序列化设置检查实际字节，包括规则、证据、Module 与场景。开放流重新执行原始动作和轨迹核对，并从事件重建菜单、资格、响应、种子与消耗。另核对两批条件响应路径。119 项相关测试通过。未跑全仓库或跨环境正式实验。

## 代码

- [技术 SPT、SPI 与资格](../../src/skills/mars_tech_v31.py)、[条件响应](../../src/knowledge/mars_tech_v31.py)、[重置接口](../../src/environments/mars_tech_v31.py)、[实验台](../../experiments/mars_tech_v31.py)。
- [开放流接入](../../experiments/mars_tech_stream_v31.py)、[边界布局](../../src/environments/mars_edge_v31.py)、[适用范围](../../src/skills/mars_edge_v31.py)、[配对检查](../../experiments/mars_edge_v31.py)。
- [取证来源](../../experiments/audit_mars_tech_paths_v31.py)、[回归测试](../../tests/test_mars_tech_v31.py)。

|相对证据路径|SHA-256|
|---|---|
|design.json|37cdc897e22c32fad8995efe41e40188a6bbe5d7d171c495320b0135631d6e84|
|lab.json|c61017113b53c439e4ee8a52fef52eeb709269ad33f1dea339d017768ba51d9b|
|frozen.json|1b3cb37acdda003cccb65ef5f2a246fb5c74af78f3cb2772508e33b6608c3bea|
|modules.json|e818b7d5c0d03b07ee67fdf32ca6ed8375c077de3f5f72b5cab6a16d74c610eb|
|stream/rows.json|4b0f62e86d8cf3206a05b0ed613193ce1b6c2f2cb0e03b2e511380e91a8ffeed|
|scoped/pairs.json|765376aee8622713df59610dc2561c288ebcae9464410e3f8bd69bcb2ef035c8|
|scoped/rows.json|39730b09901782db0511ab573255e7a587e1c9edc08dcc6f7a7363a451ea16a3|
|paths.json|381a1d42f3a26dfa125e27a40714c98daa162bf8784ab1189644dd602e01ea22|
