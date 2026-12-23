# v21 复查与重建

主实验由匿名控制器和独立评分进程执行。运行环境为 CPU、Python 3.10.22、NumPy 2.2.6、Mars d705e19f299a2303ff962121bf927949a58776c6。没有梯度训练。软件接口隔离环境实现和选择器，未使用不可信代码沙箱。所有标签解码在主批执行之后。协议及执行代码在主跑前绑定，评分代码在事后独立实现。风险评分按决策点取下一步，过去各生按年龄每 40 步和位置 8×8 分箱，按 20 个全局均值样本平滑，附加该生开始前冻结的最大四邻超额风险后裁到 1。真实生命值变化只用于评价。

在 /data/zl202621/KECRL 运行。每条原始记录包括种子、运行时间、地图和配置摘要、首尾记忆摘要、每次匿名选择及产生的全部观察。replay 下保存评分用的私有映射、逐根资格历史和计数。summary.json 是主批配对结果。without 及 repeat 为追加分支及复现。check 和 burst 为接口开发，未合并。

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
G=$PWD/results/mars-growth-v21-20261223
L=$PWD/logs/mars-growth-v21-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
for k in before traces audit busy after; do sha256sum -c "$L/$k.sha256"; done
"$MP" -m experiments.readout_mars_growth_v21 "$G"
cat "$L/summary.log" "$L/busy.log"
"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

使用以下命令重建到全新目录。主结果共 576 生，追加分支 64 生只用于事后诊断，重放均不增加样本量。墙钟不参与终点计算。

```bash
NEW=$(mktemp -d "$G/rebuild.XXXXXXXX")
mkdir "$NEW"/{run,replay,without,repeat}
seq 0 15 | xargs -n1 -P8 "$MP" -m experiments.mars_growth_v21 "$NEW/run" > "$NEW/run.log" 2>&1
seq 0 15 | xargs -n1 -P8 "$MP" -m experiments.replay_mars_growth_v21 "$NEW" > "$NEW/replay.log" 2>&1
awk '/^MATCH/{n++; s+=$5}END{print n,s; if(n!=576 || s!=109029)exit 1}' "$NEW/replay.log"
seq 0 15 | xargs -n1 -P8 "$MP" -m experiments.audit_mars_growth_v21 "$NEW"
"$MP" -m experiments.audit_mars_growth_v21 "$NEW"
"$MP" -m experiments.readout_mars_growth_v21 "$NEW"
for mode in without repeat; do
  seq 0 15 | xargs -n1 -P8 "$MP" -m experiments.busy_mars_growth_v21 "$NEW" "$mode" > "$NEW/$mode.log" 2>&1
done
"$MP" -m experiments.busy_mars_growth_v21 "$NEW" analyze
```
