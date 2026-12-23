# Mars v15b 复算记录

[结果与结论](report.md) · [协议](protocol.md) · [重启记录](restart.md)

主目录为 /data/zl202621/KECRL。docs/mars-v15-20261223 保留设计及报告。成功运行归档在 results/mars-v15b-20261223 和 logs/mars-v15b-20261223。未完成的 v15 入口与现场仅留在主目录供追溯。请使用带 b 的入口。两次分区逐字节相同。

- 复用 v14 的工坊、原生执行、资格、布局、交互价格与知识模型。src/algorithms/library_capacity.py 实现通用的独立需求评分和边际收益。experiments/mars_capacity_v15b.py 接入选择和冷启动，并对冻结快照执行独立需求测量。scripts/mars_capacity_v15b.sh 分 learn 和 evaluate 两段，预检通过才允许评价。每阶段六个 CPU 进程。没有改动 v14、长期知识库或其他已封存数据。
- learn 前锁定协议及执行器，learn 后、评分前锁定 experiments/mars_capacity_audit_v15b.py，通过原始观测重算预算、选择、资格、配对和完整 512 状态预测。复用 v14 的动作重放工具；独立枚举合取假设、重算候选价值和能力增量。evaluate 在封存轨迹上用独立身份实测，不把结果交还决策器。主运行学习 32,928 步，能力测量 32,238 步，认知评分 2,304 步，合计 67,470 步。能力测量共 54,432 个需求位置，未派遣即失败，只有实际执行计费。不含中止与单独回归检查。
- 212 项 CPU 相关测试通过，含 124 号根独立原生序列化和快照执行回归。没有跑整个仓库或 GPU 训练。测试、复算、诊断详情见 final-tests.log、audit.log 和 diagnosis.log。以下命令只读验证成功档案。

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
G=$PWD/results/mars-v15b-20261223
L=$PWD/logs/mars-v15b-20261223
sha256sum --quiet -c "$L/receipts.sha256"
export T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$T/mpy/bin/python" - "$G" "$L" <<'PY'
from pathlib import Path
import sys,json
from experiments.mars_capacity_audit_v15b import run
g,l=map(Path,sys.argv[1:])
assert run(g,l,"audit")==json.loads((g/"audit.json").read_bytes())
PY
```
