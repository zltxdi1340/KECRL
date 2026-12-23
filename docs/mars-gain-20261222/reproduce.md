# Mars v8 复核

日期为 2026 年 12 月 22 日。数据盘基线 d49d13d，用户工作区 e53247b。新增代码和报告同步，未改写旧快照或结果。使用 Python 3.10.22，NumPy 2.2.6，Torch 2.14.1+cu130，CPU 单线程。Mars 及其资源沿用 v6，旧 Gym 警告保留。测试仅跑 Mars、知识核心及统计，未运行全仓和 GPU。

[事前方案](protocol.md)和预测代码绑定在 before.sha256，预测文件在执行评分前用 predict.sha256 绑定。原生预测阶段 0.84 秒，评分 17.81 秒。历史给料两端各 1 步，32 对共 64 步。评分为 16 流 × 16 底图 × 5 个策略版本 × 2 个消融 × 2 端，共 5,120 局，含失败 19,352 步。复用同一底图中的两种消融做匹配，对每份历史只给尚未解决的一种消融评分。配对重复只能评估一次机会的期望。无新增学习、注册或正式评估。

## 使用接口

- src/algorithms/epistemic_gain.py 在同一问题与适用范围内计算二元观测的互信息、条件后验、有效到达率及信息增量。当前每个问题的假设顺序必须在先验和似然间保持一致。
- experiments/mars_gain_v8.py 对应四种 Mars 设施假设。observe 只接收已核对的 KnowledgeEvidence 作局部规划，不能替代 EvidenceAuthorityV2 或在知识库中确认机制。crossfit 读 v7 进度数据，predict_tests 对候选检查给出预测。四种假设不覆盖未知替代机制，矛盾应报错重新调查。
- experiments/mars_gain_choice_v8.py 的 decide 接受后验、候选对列表、剩余步数和三项权重。每个候选对由 v7 Option 和预测有效概率构成，后者覆盖 Option 的占位概率。接口按预算剔除不可行候选，选用原始总信息计算效用。extra_bits 相对于可行零练习方案中信息最大的一个，gain_vs_no_practice 相对于零练习方案中净效用最大的一个，均含暂停。调用方必须完整枚举已有能力，若遗漏直接取证选项会高估练习价值。此接口做了合成测试，未在真实自主流部署。
- 评分阶段只测与原策略保持不变相比的增量，原始快照不视为合格 Module。手写方案仅做外部对照。留组训练排除了目标流及伙伴的将来标签，但 v7 曲线已知，新的只是不重叠的场景种子。并非新训练根或跨族预测。

## 只读复算

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export G="$PWD/results/mars-gain-20261222" GL="$PWD/logs/mars-gain-20261222"
export P="$PWD/results/mars-growth-20261222/pilot"
export V6="$PWD/results/mars-recheck-20261222/dev" C6="$PWD/checkpoints/mars-recheck-20261222/dev"
sha256sum --quiet -c "$GL"/{before,predict,receipts}.sha256
"$MP" -m experiments.mars_gain_audit_v8 "$G/dev" "$P" "$G/summary.json"
"$MP" -m pytest -q tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py
```

## 可选原生重放至独立目录

沿用上面的变量。不要关闭断言。

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-gain-replay-XXXXXXXX")"
for mode in predict score; do
    "$MP" -m experiments.mars_gain_run_v8 "$mode" "$N/dev" "$P" "$V6" "$C6"
done
"$MP" -m experiments.mars_gain_audit_v8 "$N/dev" "$P" "$N/summary.json"
cmp "$N/summary.json" "$G/summary.json"
"$MP" -m experiments.mars_gain_plot_v8 "$N" "$N/forecast.png"
```
