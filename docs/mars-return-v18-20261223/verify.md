# Mars v18 复核入口

在 /data/zl202621/KECRL 运行。Mars d705e19f299a2303ff962121bf927949a58776c6，Python 3.10.22、NumPy 2.2.6、CPU，有限动作程序搜索，无梯度优化。原始证据和散列清单留在该目录。接口种子索引 −1 独立排除。原 Gym 维护提示不影响检查。

```bash
set -eo pipefail
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
G=$PWD/results/mars-return-v18-20261223
L=$PWD/logs/mars-return-v18-20261223
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum -c "$L/before.sha256"
sha256sum -c "$L/shore.sha256"
sha256sum -c "$L/after.sha256"
"$MP" -m experiments.summarize_mars_return_v18 "$G/run"
cat "$L/shore-analysis.log"
"$MP" -m pytest -q tests/test_skill_learnability_v16.py tests/test_library_capacity_v15b.py tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

每生 life.json 含局部观察、动作、开销、种子和逐通道预测。主批 run/summary.json 含逐根得分、资格时间、有效样本与配对统计。shore/summary.json 只包含满足上岸条件的配对。下列命令使用新目录从头重建，保留已有产物。

```bash
NEW=$(mktemp -d "$G/rebuild.XXXXXXXX")
mkdir "$NEW"/{run,replay,shore,recheck}
for mode in run replay; do
  seq 0 47 | xargs -n1 -P8 "$MP" -m experiments.mars_return_v18 "$NEW" "$mode" > "$NEW/$mode.log" 2>&1
done
awk '/^MATCH/{n+=1;s+=$4}END{print n,s; if(n!=288 || s!=57174)exit 1}' "$NEW/replay.log"
"$MP" -m experiments.audit_mars_return_v18 "$NEW/run"
"$MP" -m experiments.summarize_mars_return_v18 "$NEW/run"
for mode in shore recheck; do
  seq 0 47 | xargs -n1 -P8 "$MP" -m experiments.shore_mars_return_v18 "$NEW" "$mode" > "$NEW/$mode.log" 2>&1
done
awk '/^recheck/{n++;s+=$4}END{print n,s; if(n!=48 || s!=9475)exit 1}' "$NEW/recheck.log"
"$MP" -m experiments.shore_mars_return_v18 "$NEW" analyze
```

复算同一 32 根的即时禁用差值时，按 shore/summary.json 的 pairs 中的 index 取 run/summary.json 的 rows，计算 multi 与 locked 的 after 之差后平均。实际墙钟随设备变化，不作为配对终点。
