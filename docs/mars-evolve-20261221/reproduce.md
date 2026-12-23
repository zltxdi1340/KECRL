# Mars v5 复核记录

2026-12-21。工作目录 /data/zl202621/KECRL，基线 d49d13d。用户工作区 e53247b 只同步 v5 新增文件。Mars d705e19f299a2303ff962121bf927949a58776c6，Python 3.10.22、NumPy 2.2.6、Torch 2.14.1+cu130，CPU 单线程。环境使用旧 Gym，运行时警告保留。5 项新测试、合计 23 项 Mars 测试通过，未跑全仓、GPU 或正式评估。

[开发方案](plan.md)与[回放设定](selector.md)在相应执行前记录。训练前绑定方案和上游文件，资格后绑定快照及选择器。选择器中的根编号直接取 3211 至 3218。训练和各评估角色共用同组旧 A 权重。新原生种子跨角色分离，每根内部干预配对。R 的训练局交替安排矿点有无，和左右方向相关，但 Q 状态只含前格材质与有无石料。图和原始干预表均含未合格快照。R 资格通过数依次为 25、25、0、21、23、22、18、21，每根 32 次。[路线禁用](checks.md)、[朝向修复](turn.md)与[竞争条件](competition.md)均属事后检查。编号互换和带探索的首胜记忆为竞争结果后的敏感性分析。

## 记录与成本

- dev/ids.json、train.json 和 checkpoints 下 32 份 Q 表对应练习及资格。按动作和库存重建 Q 值，核对全部快照。每根 Q 更新次数保存在 summary.json 的 roots 下。
- dev/panel-*.json、flow-*.json 保存未选分支。summary.json 和 traces.json 是汇总与逐次选择。probe 为故障版本，turn 为前格对齐复跑。competition 中 history.json 保存两种情形的每次选择。sensitivity.json 用两种编号各 100 次的均值，不作独立样本。独立复核脚本按第一次真正持镐对齐制镐时间，随机补救可能在缺木时提前尝试制镐并失败。
- 环境步逐个动作计费，零动作停止记零。练习 1,576，资格 672 + 1,440 + 812，干预 25,889，选择流 13,087，追加绕行 10,688 与 11,578，追加竞争 15,069，合计 80,811。按阶段计时约 4.74、29.29、16.39、11.22、12.34、20.25 秒，干预和主选择流并行。原生分支总量与单个策略实际应付成本分列。选择流中有矿时先计一次 M，缺矿不挥空，另计 A 独立副本；不同选择策略的回放不重复计入原生执行总量。
- 追加竞争流的每个策略均执行同一 A 探针，变化条件下固定 0、固定 1、首次成功、累积、最近经验分别花费 8,706、9,435、11,534、11,136、10,999 步。保持旧 B 时依次为 7,212、7,422、11,534、11,029、10,840 步。不包含准备。两种流不可直接当作训练前后成本比较。

## 只读复核

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" C="$PWD/checkpoints/mars-sand-20261221"
export E="$PWD/results/mars-evolve-20261221" EK="$PWD/checkpoints/mars-evolve-20261221"
export EL="$PWD/logs/mars-evolve-20261221" ED="$PWD/docs/mars-evolve-20261221"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$EL"/{train,eval,probe,turn,competition,receipts}.sha256
"$MP" -m experiments.mars_evolve_verify_v5 "$E" "$EK/dev"
"$MP" -m experiments.mars_evolve_competition_v5 "$E/competition"
"$MP" -m experiments.mars_evolve_sensitivity_v5 "$E" | cmp - "$E/sensitivity.json"
"$MP" -m pytest -q tests/test_mars*.py
```

## 可选重跑至新目录

继承上面的变量。脚本采用断言，不可禁用。probe 用来复现审计中发现的错误，绕行结论只用 turn。

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-evolve-replay-XXXXXXXX")"
K="$(mktemp -d "$KECRL_CHECKPOINT_ROOT/mars-evolve-replay-XXXXXXXX")"
args=("$N/dev" "$K/dev" "$C/dev1" "$S/dev1/train.json")
for phase in train panel flow; do
    "$MP" -m experiments.mars_evolve_v5 "${args[@]}" "$phase"
done
"$MP" -m experiments.mars_evolve_bypass_v5 "${args[@]}" "$N/probe"
"$MP" -m experiments.mars_evolve_turn_v5 "${args[@]}" "$N/turn"
"$MP" -m experiments.mars_evolve_analysis_v5 "$N" "$K/dev" "$N/summary.json" "$N/traces.json"
"$MP" -m experiments.mars_evolve_verify_v5 "$N" "$K/dev"
"$MP" -m experiments.mars_evolve_competition_v5 "${args[@]}" "$N/competition"
"$MP" -m experiments.mars_evolve_sensitivity_v5 "$N" > "$N/sensitivity.json"
"$MP" -m experiments.mars_evolve_plot_v5 "$N/summary.json" "$N/dependency.png"
for item in summary.json traces.json competition/summary.json competition/history.json sensitivity.json; do
    cmp "$E/$item" "$N/$item"
done
```
