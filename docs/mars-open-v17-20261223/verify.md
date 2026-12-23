# v17b 复核

在 /data/zl202621/KECRL 运行。原始证据只保存在该目录。使用 Python 3.10.22、NumPy 2.2.6、CPU，未运行优化器。Mars d705e19f299a2303ff962121bf927949a58776c6。原 Gym 的维护提示未阻塞运行。

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
G=$PWD/results/mars-open-v17-20261223
L=$PWD/logs/mars-open-v17-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum -c "$L/before.sha256"
sha256sum -c "$L/stable.sha256"
sha256sum -c "$L/verified-stable.sha256"
"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
"$MP" -m experiments.inspect_mars_open_v17 "$G/stable/run"
```

复核原件时读取 stable/run/audit.json、日志 stable-audit.log、stable-replay.log 和 sensitivity.log。每生 life.json 记录原语、局部观察、决策时间、步数、种子和墙钟。每个策略接收的局部输入不含 Mars 自行保存的地形图片。只有 stable 子目录对应修订后数据。原版 run 及其失败的 replay 均保留。

如需独立重建，在上面的环境中执行以下命令。输出目录必须全新。原版分析器独占新建 audit.json，重放从相同种子按记录动作执行，无新决策。

```bash
NEW=$(mktemp -d "$G/replication.XXXXXXXX")
mkdir "$NEW/run" "$NEW/replay"
for mode in run replay; do
  seq 0 23 | xargs -n1 -P6 "$MP" -m experiments.mars_open_v17b "$mode" "$NEW" > "$NEW/$mode.log" 2>&1
done
awk '/^MATCH/{n+=1;s+=$4}END{print n,s; if(n!=120 || s!=22843) exit 1}' "$NEW/replay.log"
"$MP" -m experiments.audit_mars_open_v17 "$NEW/run"
"$MP" -m experiments.inspect_mars_open_v17 "$NEW/run"
```

首批与修订批使用相同决策器、SPT 与 SPI、分析器和回归测试。修订入口仅在该进程内替换环境适配器。开发前绑定见 before.sha256 和 stable.sha256，事后证据及追加诊断见 verified-stable.sha256。测试 222 项通过。原生动作重放覆盖 24 张不同地图、120 生、22,843 步，每步局部观测一致。
