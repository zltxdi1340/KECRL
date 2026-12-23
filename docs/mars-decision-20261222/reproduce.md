# Mars v11 复核记录

2026-12-22 · [协议](protocol.md) · [主报告](report.md) · [追加诊断](prefix.md)

执行目录 /data/zl202621/KECRL，基线 d49d13d。用户工作区基线 e53247b。Mars d705e19f299a2303ff962121bf927949a58776c6，world_terr_npc_ach，CPU 单线程，Python 3.10.22、Torch 2.14.1+cu130、NumPy 2.2.6。保留 Gym 兼容性警告。未跑 GPU、全仓或正式训练，未使用封存评估数据。新增代码、测试和 Markdown 同步到用户工作区，结果与日志只在数据盘。

## 实现与身份

- [三选一决策](../../src/algorithms/skill_investment.py) 校验独立产物问题、历史记录、预算与资格身份。每个方案覆盖一个规格的所有未决检查。运行器负责从合格库取得 Module 标识。
- [定位策略](../../src/skills/mars_position_v11.py) 只读可见目标位置及轴向参照。每个 SPI 三行四动作用独立随机排序初始化。练习成功保留动作，失败移至队尾。资格和取证时表冻结。无优化器或梯度更新。
- [两阶段运行器](../../experiments/mars_decision_v11.py) 使用 v10 状态、局部图、路径规划和合约。初始成功参照种子 995000000。档案练习从 995010000 + 批号 × 10000 + 目标序号 × 1000 + 试次 × 60 开始。根内旧技能从 995100000 + 根号 × 1000 开始，历史配对和参照另加 100 和 200。未来分支从 995200000 + 根号 × 1000 + 目标序号 × 100 开始，取证另加 60。单次练习的前测、训练、资格分别从偏移 0、12、24 开始，策略随机种子等于该次练习的起始种子。所有序号从零起算。
- [审计器](../../experiments/mars_decision_audit_v11.py) 逐步重建动作排序、相对移动、等长历史、资格门、预测分数、选择和费用。用原局部图更新器重放有效新证据，另按独立二元父边熵检查下降量。事后[同难度检查](../../experiments/mars_decision_pool_v11.py) 只读锁定的选择文件，穷举动作顺序，按同批记录合并估计。[试练反馈检查](../../experiments/mars_decision_prefix_v11.py) 在已有轨迹上提取前缀，先存决定再单独评分。均不覆盖既有结果。
- 决策文件 SHA256 为 `3a307d475432b489b3bdba122bdfc137ccbbe0aee15dc5f89dcbd40f003ce702`。before.sha256 绑定执行前协议和运行依赖，choices.sha256 在未来分支启动前写入，execution.sha256 绑定实际分支。receipts.sha256 同时覆盖分析及报告。

## 步数与复跑

| 阶段 | 计算 | 环境步 |
|---|---|---:|
| 生成历史与选择 | 初始参照 1，48 条练习档案各 30，12 根旧技能各 21、历史各 108、参照各 6 | 3,061 |
| 未来分支 | 24 条新策略各 12 步零练习诊断、6 步练习、12 步资格，23 个合格新旧技能各查 6 对、每对 3 步 | 1,134 |
| 一次主运行 | 两阶段实测约 10.23 和 3.30 秒，另计分析与文件开销 | 4,195 |
| 同种子隔离复跑 | 不纳入研究样本 | 4,195 |

每个决策窗口重算时，复用共 444 步，发展共 1,656 步，其中 408 步练习、816 步资格、432 步配对。暂缓为零。历史、参照、诊断和未选分支不计入策略窗口。一次主运行共 540 次表格反馈，包含旧技能 108 次、档案 288 次、新技能 144 次。复跑目录为 results/mars-decision-replay-V48bA5wW，两阶段原始记录及分析结果逐字节一致。九项新测试、含 Mars、知识核心、知识统计和技能演化的扩展回归共 196 项通过。

## 只读复核

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export G="$PWD/results/mars-decision-20261222" L="$PWD/logs/mars-decision-20261222"
sha256sum --quiet -c logs/mars-schema-20261222/{before,receipts}.sha256 "$L"/{before,choices,execution,prefix-before,prefix-choices,receipts}.sha256
"$MP" -m experiments.mars_decision_audit_v11 "$G" "$G/analysis.json"
"$MP" -m experiments.mars_decision_pool_v11 "$G/choice/records.json" "$G/pooling.json"
"$MP" -m experiments.mars_decision_prefix_v11 "$G" "$G/prefix-choices.json"
"$MP" -m experiments.mars_decision_prefix_v11 "$G" "$G/prefix-analysis.json" "$G/prefix-choices.json" "$(cut -d' ' -f1 "$L/prefix-choices.sha256")"
"$MP" -m pytest -q tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

## 新目录重放

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-decision-replay-XXXXXXXX")"
"$MP" -m experiments.mars_decision_v11 "$N/choice"
cmp "$G/choice/records.json" "$N/choice/records.json"
"$MP" -m experiments.mars_decision_v11 "$N/execution" "$N/choice/records.json" "$(head -1 "$L/choices.sha256" | cut -d' ' -f1)"
cmp "$G/execution/records.json" "$N/execution/records.json"
"$MP" -m experiments.mars_decision_audit_v11 "$N" "$N/analysis.json"
cmp "$N/analysis.json" "$G/analysis.json"
```
