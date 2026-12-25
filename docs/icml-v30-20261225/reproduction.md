# Mars v30 证据与独立复算

[结果](results.md) · [诊断](diagnosis.md) · [协议](protocol.md)

规范目录 `/data/zl202621/KECRL`。用户工作区同步本轮代码、测试与 Markdown。原始轨迹只在规范目录 `results/icml-v30-20261225/`。所有时间为 2026-12-25 北京时间，使用本机内容哈希锁定。

## 复算已发布记录

```bash
cd /data/zl202621/KECRL
scripts/icml_v30_check.sh all
```

[只读核验器](../../experiments/check_icml_v30.py) 先检查锁与内容摘要。从原始观测和动作重新构造逐个未重复位置的响应与实付成本，单独计算后验均值、五个检查点与归一化面积，独立计算 14 项差的区间、符号翻转概率、Holm 和门槛。开发核对 24 根、96 条主轨迹、240 条分叉、24 组评分面板。正式核对 48 根、720 条轨迹、48 组评分面板和 2311 份封箱文件。两项均已通过。核验器在正式执行期间另行编写，未参与选版或原统计裁决。

## 代码与身份

- [开发执行和公共环境循环](../../experiments/icml_v30_dev.py)、[分叉](../../experiments/icml_v30_forks.py)、[开发分析](../../experiments/stats_icml_v30_dev.py)、[逐题分解](../../experiments/icml_v30_questions.py)、[追加一次决策对照](../../experiments/icml_v30_delay.py)。开发面板由同一执行循环生成，标签只供离线分析。开发不是盲测。原定四分支完成后补做短推迟。
- [算法](../../src/algorithms/mars_marginal_v30.py)、[正式执行和统计](../../experiments/icml_v30.py)、[回归测试](../../tests/test_icml_v30.py)。入口按原 v29 锁核对环境与依赖，对在线循环和评分循环做语法树同一性检查。所有 v30 臂均使用新种子。
- 解释器 `third_party/kecrl-env-20261221/mpy/bin/python`，Python 3.10.22。环境变量见 [核验脚本](../../scripts/icml_v30_check.sh)。正式执行使用 28 个 CPU worker。有限程序搜索，无优化器或 GPU 训练。开发及正式日志保存在 `logs/icml-v30-20261225/`。多进程打印有行交叠，完成数按每个身份独立的 run 与 replay 回执核对。
- 10:51:32 预检通过并锁定，11:12:27 正式在线全量复跑和审计完成，11:17:53 独立评分复跑和审计完成，11:18:00 封箱。正式锁定到封箱 26 分 28 秒。在线初始地图身份 983 个，评分 3840 个。同根同局共享，开发、预检与历史受保护身份排重。
- 24 根开发主轨迹 403200 步、开发面板 1920 步、分叉含前缀和尾部 142113 步。预检 12600 步。正式在线 3024000 步，正式面板 3840 步，完整复跑另付 3027840 步。合计 6615513 个模拟器交互步，复跑不增加统计样本。离线复算不消耗模拟器交互。
- 测试覆盖 v23 到 v26 相关策略和审计、v29 与 v30，96 项通过。仅出现 pygame 对 pkg_resources 的弃用提示。未执行全仓库或机器人环境测试。

## 主要绑定

|相对证据路径|SHA-256|
|---|---|
|dev/summary.json|071382b740295b0f31fdef905d7152c491fa82697f3059a41db4edfa4eac0f86|
|dev/delay.json|edcf02fcda88e18ccfb849e0fe06566e918423c008af3bdf2e277e19160c4e2e|
|formal/lock.json|10fa894a071120998f1e7214973c4d672dd110d920472ef044ccd4f2d21e7891|
|formal/online.json|c0fdc5f3779b60b49fe066ceb6df53030127102330d0853befe7e973cd69c8d5|
|formal/panel.json|bc40e1c3be13c946b3ff6da64c78cef918fc37ed36f8afc0e7926085d1b7a8c4|
|formal/rows.json|eac9fa2e1c198ed72fc31e4876aef6a2346dad94b7485805768fc4d159235aaa|
|formal/summary.json|70b31a7a6eb3e7c880a6eb7c40b26d89bc4a9804653133a668735f7fd7ccb10e|
|formal/receipt.json|2b6ee2b3fc9216ed4123f752fae3f5f701b7e6800ed1938aa0969a89967bc46d|
