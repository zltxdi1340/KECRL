# Mars v19 复核

使用 /data/zl202621/KECRL，Python 3.10.22、NumPy 2.2.6、CPU，Mars d705e19f299a2303ff962121bf927949a58776c6。使用有限候选程序，无梯度更新。原件中的 wall 为逐生墙钟秒数，不是并行总时长。

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
G=$PWD/results/mars-life-v19-20261223
L=$PWD/logs/mars-life-v19-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
for k in before damage after; do sha256sum -c "$L/$k.sha256"; done
"$MP" -m experiments.summarize_mars_life_v19 "$G"
"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

run/根号/臂名/life.json 保存种子、预算、初始世界摘要、局部状态、请求动作与实际动作、资格结果和逐生耗时。run/audit.json 含逐根计数、成本、储备时钟和配对差。damage 下为事后伤害复核，记录生命值下降时的调用者。test1 和 test2 是早期预检，未计入。before 绑定主批协议及代码，damage 绑定原轨迹和伤害复核代码，after 绑定补充结果。以下命令新建独立目录完整重跑。

```bash
NEW=$(mktemp -d "$G/recheck.XXXXXXXX")
mkdir "$NEW"/{run,replay,damage}
for mode in run replay; do
  seq 0 23 | xargs -n1 -P8 "$MP" -m experiments.mars_life_v19 "$NEW" "$mode" > "$NEW/$mode.log" 2>&1
done
"$MP" -m experiments.audit_mars_life_v19 "$NEW/run"
seq 0 23 | xargs -n1 -P8 "$MP" -m experiments.damage_mars_life_v19 "$NEW" > "$NEW/damage.log" 2>&1
for mode in replay damage; do
  awk '/^MATCH/{n++;s+=$4}END{print n,s; if(n!=120 || s!=27264)exit 1}' "$NEW/$mode.log"
done
"$MP" -m experiments.summarize_mars_life_v19 "$NEW"
```
