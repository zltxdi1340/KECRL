# 审查记录与复算

[结论](results.md) · [设计](design.md) · [旧轨迹](history.md)

2026-12-25 北京时间。旧 v30 的 lock.json 仍为 `10fa894a071120998f1e7214973c4d672dd110d920472ef044ccd4f2d21e7891`，receipt.json 仍为 `2b6ee2b3fc9216ed4123f752fae3f5f701b7e6800ed1938aa0969a89967bc46d`。原算法、对照、正式面板和分析未改。历史 v30 全部 720 条轨迹、48 组面板和 14 项检验先通过旧核验器。

- 11:53:25 绑定[新诊断执行器](../../experiments/mars_v30_causal.py)、研究设计和旧正式回执。复用原执行与评分函数字节码，单独绑定新种子，不改原模块的全局变量。有限程序搜索，CPU 24 进程，无优化器。11:56:23 完成 192 条在线轨迹和实付步数、资格、证据、前缀及 930 张在线地图身份核对。11:59:10 完成 3840 张评分地图及诊断回执，实付 806400 在线步加 3840 个面板步。
- 本轮没有做第二遍完整模拟器复跑。[分析代码](../../experiments/analyze_mars_v30_causal.py)在采集中完成，未随设计事前锁定。额外的[项目成本](../../experiments/mars_v30_skill_costs.py)、[首次决策状态](../../experiments/mars_v30_anchor_audit.py)、[入水追踪](../../experiments/mars_v30_water_entry.py)属于解释性分析。未重新指定正式门槛。
- [只读核验](../../experiments/check_mars_v30_causal.py)复算原批次七臂、独立诊断四臂、实付成本、前缀与 50/210/420 步时点。另从原始事件重建全预算预测，并单独核对 210 步配对区间。通过。含 [7 项新增回归](../../tests/test_mars_v30_causal.py)在内的 29 项相关测试通过，pygame 有弃用提示，未跑全仓库测试。

在规范目录执行，不启动新世界。

```bash
cd /data/zl202621/KECRL
scripts/icml_v30_check.sh formal
scripts/check_mars_v30_causal.sh
```

结果根目录为 `results/mars-v30-causal-20261225/`。运行和核验日志在同名 logs 子目录。用户工作区只同步源代码、测试、核验脚本与 Markdown。

|相对路径|SHA-256|
|---|---|
|lock.json|3bfe2f6cae36a0ef351a1238a5bb6f2f0f36efbbfcd876504822ee81659bbbdb|
|online.json|35c1c33b79d8764aed49acfb2ebf5058480a241ddecf358802db07312a6b0e49|
|panel.json|58b2e2a664e01be765b588c9b6516e7459a644e5d4a04f2826b203d44d1a0420|
|receipt.json|94e5ea3cd36d7d168f3188e41b6d344dfa15fc04362e70cbe40418d42bce6cc2|
|history-rows.json|f72a91cac8ef3d8787c80d0a8532a79ffc17e4899b670eafaa34c8a8f779ec2f|
|history-summary.json|9d5fa35377bffc63a5da2bd1ed83bff3ceead85b3239d95758c5c113292fb287|
|paired-rows.json|034dec51435303452fb1aeb9935711d9d79c3ebe2becf94833b13d619744b4f8|
|paired-summary.json|0dbb4435709546a9cc1540f2e8eb575a4c9b11227716bdf675baee4a1eca30ad|
|costs.json|5c42fbf959e4820f8634467e416ca485c2aac65de8edd49444fe72851c08df51|
|anchor-audit.json|8ee6f80716bc926b56add067b7a0706cbe1a76ee0996747cbd37b32c85809bdc|
|entry.json|0f125c027735ea714f168e78931ebac78f09d052f72b389420316ce3397bde23|
