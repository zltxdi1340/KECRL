# Mars 沙地实验复现记录

2026 年 12 月 21 日。开发方案见 plan.md，结果后诊断见 diagnostic.md。运行位置 /data/zl202621/KECRL，仓库基线 d49d13d。用户工作区 e53247b 同步新增脚本、测试和文档。沿用上一轮隔离环境及 experiments/mars_preflight_v1.py。未改动既有记录和上游世界。未使用历史封存数据。

## 环境、任务与审计

- Mars d705e19f299a2303ff962121bf927949a58776c6，Python 3.10.22，NumPy 2.2.6，Torch 2.14.1+cu130，单线程 CPU，禁用 CUDA。包清单见 logs/mars-warp-20261221/mars-packages.txt。Gym 的维护警告仍在。仅验证此次原生路径。
- 世界按 default、world_npc_ach、world_terr_npc_ach 编号 0 至 2，响应为空手与带木镐取得树苗的两位记录。未向选择器提供世界编号。流种子为 9100000 加根号。公开 63×63 首帧中央 7×7 格做纹理匹配，方向按自己已选动作推算。评分器使用真实位置验算。统一初始木材为 1。A、B 用同初态的隔离副本，未在同一块被破坏的沙地上重复操作。真值和木材余额对照为分别正对沙地的独立测量，脚本中 direct 使用其中木材为 0 的两条干预记录作为免导航对照，不读取真值。选择器依赖这三个已知响应类型，不能推断其他工具、任意世界或随机掉落。
- 训练在共同的第三世界副本完成，非部署流。A 和 B 都使用 18 维动作特征，包括动作类别、相对沙地与工坊位置的进度、朝向、是否需要制镐和设施邻接。共享打分结构为 18→24→1，Tanh。动作限四向移动、制木镐和操作。移动限制在可见草地。示教由公开广度优先搜索生成。两臂各自重建 Adam 优化器，从 A 的参数开始训练 B。未做最佳检查点选择。
- 动态规划每次从未试、有效有掉落、有效无掉落、执行失败中更新臂状态。停止损失是剩余条件概率 p 的方差 p(1−p)，后续案例保留资格。每例重新抽样规则，不能把前一例的世界答案带入下例。固定取证费用不含各策略相同的真值测量，报表再补齐。B 的资格概率、接触率与准备步取其余 7 根同角色数据。资格预期步数按两组几何最短路差调整。所有根资格全过，步数调整后 A 为 2、B 为 7。模型没有学到评估直角组合会失败。价格为 0.005 时每根每流最多一次 B 训练。长度 16 时只有首例就需要 B 的 3 根启动练习。所有策略独立回放，不累加为实际运行量。
- dev1/ 下有布局、身份、标定、资格、动作、库存、首帧摘要和真值记录。summary.json 含各价格、长度、策略的逐根结果与均值，traces.json 保存主价格下每次决策。handoff/ 保留结果后两种诊断的逐例动作、资格与回放。主开发共 20,080 步，其中标定 48、示教与资格 5,184、分支 12,800、真值 1,024、额外对照 1,024。共 2,560 次 Adam 更新。训练及执行内部耗时约 5.77、14.65 秒。另有技术试跑 21 步。回程诊断另跑两套，各 1,152 步资格和 3,584 步执行，共 9,472 步，未更新权重。成本比较沿用首次训练成本。脚本调试、安装与文档生成不计入。
- 定向测试 7 项通过，没有运行全库 pytest。preflight、选择器和本次代码均限实验目录。分析和运行使用断言，请勿开启 Python 优化模式。

## 只读核对

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" Z="$PWD/logs/mars-sand-20261221"
export C="$PWD/checkpoints/mars-sand-20261221" PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$Z/before-train.sha256" "$Z/before-eval.sha256" "$Z/diagnostic.sha256" "$Z/receipts.sha256"
"$MP" -m experiments.mars_sand_verify_v1 "$S"
"$MP" -m experiments.mars_sand_analysis_v1 "$S/dev1" | cmp - "$S/summary.json"
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars_choice_v1.py tests/test_mars_sand_v1.py
```

## 在新目录复现

```bash
set -e
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-sand-replay-XXXXXXXX")"
K="$(mktemp -d "$KECRL_CHECKPOINT_ROOT/mars-sand-replay-XXXXXXXX")"
"$MP" -m experiments.mars_sand_v1 "$N/dev1" "$K/dev1" train
"$MP" -m experiments.mars_sand_v1 "$N/dev1" "$K/dev1" evaluate
"$MP" -m experiments.mars_sand_analysis_v1 "$N/dev1" "$N/traces.json" > "$N/summary.json"
"$MP" -m experiments.mars_sand_handoff_v1 "$N/dev1" "$K/dev1" "$N/handoff"
"$MP" -m experiments.mars_sand_verify_v1 "$N"
"$MP" -m experiments.mars_sand_plot_v1 "$N" "$N/curve.png"
```
