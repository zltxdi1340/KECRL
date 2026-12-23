# v16 实验与复算

[结论和边界](report.md) · [主协议](protocol.md) · [追加诊断](dose.md)

根目录 /data/zl202621/KECRL。成功档案 results/mars-v16-20261223，校验与日志 logs/mars-v16-20261223。工作区同步源码、测试、脚本和 Markdown。旧实验及资格结果保持原样。

- src/algorithms/skill_learnability.py 实现对当前控制器的有限枚举和同族经验预测。tests/test_skill_learnability_v16.py 包括 4 项定向检查，另做共 216 项相关 CPU 回归。无 GPU 神经网络训练、全库测试或正式评分。Gym 维护提示仍然存在。
- scripts/mars_learnability_v16.sh 的 learn 阶段生成分区、运行公共资格面板和独立决策流。每阶段 6 个 CPU 进程。公共面板 events.jsonl 每次先写预测再生成原生轨迹；决策流在执行前写全候选估值。分区靠进程入参与摘要控制，无 OS 级隔离。代码、主指标和参数在执行前固定。审计程序在训练之后、能力及认知独立评分之前绑定，通过预检再开放 evaluate。
- experiments/mars_learnability_audit_v16.py 使用每种情境首次过门轮次的分布重建预测。重放动作、资格和费用，复算 512 状态概率与选择，复用先前的控制器、观测和配对校验代码。后测不参与训练。配对根为推断单位，点估计和 SD 为开发描述。完整分箱、逐根输出及汇总在 audit.json。
- 主实验公共预测 7,600 步，独立决策 24,691 步，独立测量 28,872 步，其中制作标签 2,304 步。追加剂量实验先绑定代码及 dose-plan.json，再独立运行 18,864 步。合计 80,027 步，不含测试。剂量入口为 experiments/mars_learnability_dose_v16.py，按 plan、400 至 447、audit 顺序运行。每个阶段独占写入，已有档案请只读复算。代码保留了初始先验与更新版，未改旧版本的默认策略。

## 只读重算

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
G=$PWD/results/mars-v16-20261223
L=$PWD/logs/mars-v16-20261223
sha256sum --quiet -c "$L/receipts.sha256"
export T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$T/mpy/bin/python" - "$G" "$L" <<'PY'
import sys,json
from pathlib import Path
from experiments.mars_learnability_audit_v16 import run
from experiments.mars_learnability_dose_v16 import audit
g,l=map(Path,sys.argv[1:])
for name,rebuilt in (("audit",run(g,l,"audit")),("dose-audit",audit(g,l))):
    assert json.loads(json.dumps(rebuilt,allow_nan=False))==json.loads((g/(name+".json")).read_bytes())
    print(name,"verified")
PY
```
