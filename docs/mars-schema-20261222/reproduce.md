# Mars v10 复核与重放

2026-12-22 · [开发结果](report.md) · [运行协议](protocol.md)

执行目录为 /data/zl202621/KECRL，基线 d49d13d。用户工作区基线 e53247b。新增源代码、测试及 Markdown 同步至用户工作区，原生数据和日志仅存数据盘。沿用本机 Mars d705e19f299a2303ff962121bf927949a58776c6 及 world_terr_npc_ach。CPU 单线程，Python 3.10.22、Torch 2.14.1+cu130、NumPy 2.2.6。Gym 旧版兼容性警告保留在日志中。

## 只读复核

以下命令在数据盘仓库根目录运行。使用启用断言的解释器。原始实验绑定保存在 before.sha256，事后补充的审计器、报告、路径测试与结果在 receipts.sha256 中。

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export B="$PWD/results/mars-schema-20261222" BL="$PWD/logs/mars-schema-20261222"
sha256sum --quiet -c "$BL"/{before,receipts}.sha256
"$MP" -m experiments.mars_schema_audit_v10 "$B/dev" "$B/summary.json"
"$MP" -m pytest -q tests/test_mars_schema*_v10.py
"$MP" -m pytest -q tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

[审计器](../../experiments/mars_schema_audit_v10.py) 在汇总文件已存在时逐项比较。它从记录核验种子、布局、物料、移动、目标物、资格及请求绑定，重算成本和命中数。v10 聚焦测试 8 项通过，包含这些测试的扩展回归 187 项通过。未跑全仓、GPU 或正式评估。

## 隔离重放

以下命令会在新目录重复 505 步，沿用上节环境变量。运行器要求目标 dev 目录尚不存在。

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-schema-replay-XXXXXXXX")"
"$MP" -m experiments.mars_schema_v10 "$N/dev"
"$MP" -m experiments.mars_schema_audit_v10 "$N/dev" "$N/summary.json"
cmp "$N/summary.json" "$B/summary.json"
for f in qualification.json candidates.json cases-{0..7}.json world_terr_npc_ach/world.yaml
do
    cmp "$N/dev/$f" "$B/dev/$f"
done
```

[运行器](../../experiments/mars_schema_v10.py) 的初始种子为 994000000。资格种子为 994000100 + 100 × 需求顺序号 + 试次，开发种子为 994100000 + 100 × 批号 + 动作序号，均从零计数。共 73 个不同种子，配对端从相同种子重复复位。复跑目录为 results/mars-schema-replay-LeyZcTuN，比较项全部逐字节一致。runtime.json 中的实测时间允许变化，不纳入文件相等性比较。复跑只用于验证可复现性，不增加研究样本量。
