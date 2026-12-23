# Mars v2 证据与复核

在 /data/zl202621/KECRL（d49d13d）执行，仅同步新增代码、文档与测试到用户工作区（e53247b）。没有改旧记录、上游世界、论文或注册表。本轮读取了上一轮开发控制器及配套 train.json，未读取历史封存评估。预案为 plan.md，结果后只读检查为 audit.md。使用 Mars d705e19f299a2303ff962121bf927949a58776c6、Python 3.10.22、NumPy 2.2.6、Torch 2.14.1+cu130，CPU 单线程。环境包清单见 logs/mars-warp-20261221/mars-packages.txt，Gym 的原有警告仍在。本轮定向回归 11 项通过，未跑全库或 CUDA。

## 身份与账目

- results/mars-repair-20261221/dev/ids.json 记录分组与抽样，布局划分种子 70152，根内随机数种子 620000 加根号。训练和资格记录在 train.json。world-0 至 world-2 按 default、world_npc_ach、world_terr_npc_ach 分开记录动作和库存。环境加载串行。采用公开像素和已执行动作，内部位置只供安装与审计。主分析 summary.json，追加诊断 audit.json。权重位于 checkpoints/mars-repair-20261221/dev。
- 先检查 6 族，再在另外 6 族全部计算练习候选，最后分别资格。分析按需要读取选中动作的潜在轨迹，不能视为实际在线自选的证据。公开规划使用初始画面和已知规则，不需要练习。手工回程使用旧 B 到制镐、反向重放出程、交给 A。原 B 沿用上一轮权重，所有控制器都用新站位计算。条件标签按动作阶段划分，不等同于已经建立失败原因的因果模型。
- 自动规则的训练触发只用探测结果、已知的示教预算和任务流长度。选择练习后需要独立资格 14/18。若失败，原 B 也需通过本轮资格才可回退，否则仅用 A。旧 B 的两条无门槛回放以 diagnostic 标识，仅为消融。每根前 8、32、128 个案例分别重算，温度或优化器不随结果改变。取证后的后验只在该例内有效。分层估计假设执行失败不揭示世界类型。
- 物理运行各分支合计为探测 1,032 步、示教 784、全部资格 7,472、评估路线 56,619、真值探针 2,048，合计 67,955。另有技术试跑 3 局 26 步。两种学习器合计 1,024 次 Adam 更新，训练与评估内部计时 9.06 秒、55.51 秒。单策略回放单独计费，不累加各行。例如 128 例自动方案每根多付 129 步探测、98 步示教、150.25 步局部资格和 150.25 步旧 B 资格。历史准备成本相同，未重复计入。平均每例损失含两个独立测量步。
- 只读核对按分支检查动作、库存、朝向、成败、步数、角色、前缀和首帧。独立脚本复算三条主对照的 72 组根与长度账目。试验输出记录了动作、库存与首帧摘要，不含逐步录像。不能把 10 个评估布局族视作 1,024 个独立样本。

## 只读复核

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" C="$PWD/checkpoints/mars-sand-20261221"
export V="$PWD/results/mars-repair-20261221" K="$PWD/checkpoints/mars-repair-20261221"
export J="$PWD/logs/mars-repair-20261221" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$J/learn.sha256" "$J/eval.sha256" "$J/receipts.sha256"
"$MP" -m experiments.mars_repair_analysis_v2 "$V/dev" | cmp - "$V/summary.json"
"$MP" -m experiments.mars_repair_audit_v2 "$V/dev" "$C/dev1" "$K/dev" | cmp - "$V/audit.json"
"$MP" -m experiments.mars_repair_verify_v2 "$V"
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars*.py
```

## 隔离重跑

```bash
set -e
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-repair-replay-XXXXXXXX")"
P="$(mktemp -d "$KECRL_CHECKPOINT_ROOT/mars-repair-replay-XXXXXXXX")"
"$MP" -m experiments.mars_repair_v2 "$N/dev" "$P/dev" "$C/dev1" "$S/dev1/train.json" learn
"$MP" -m experiments.mars_repair_v2 "$N/dev" "$P/dev" "$C/dev1" "$S/dev1/train.json" evaluate
"$MP" -m experiments.mars_repair_analysis_v2 "$N/dev" > "$N/summary.json"
"$MP" -m experiments.mars_repair_audit_v2 "$N/dev" "$C/dev1" "$P/dev" > "$N/audit.json"
"$MP" -m experiments.mars_repair_verify_v2 "$N"
"$MP" -m experiments.mars_repair_plot_v2 "$N" "$N/figure.png"
```
