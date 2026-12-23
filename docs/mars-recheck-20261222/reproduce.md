# Mars v6 复核与执行记录

2026 年 12 月 22 日。主机基线 d49d13d，用户工作区 e53247b。仅同步新增的实验代码、测试与本文档目录。可直接读[中文晨报](report.md)。工作区有其他未提交改动，未清理、提交、推送或改写历史结果。未接触原论文终局数据。未使用定时发送。

## 顺序和约束

1. 核对 v5 receipts、上游权重与官方环境。先记录[开发计划](plan.md)。[执行规则](rules.md)在资格后、选择流前记录。主实验设计只使用原生掉落，外部奖励关闭。练习和独立资格调用 v5 训练逻辑，练习局的有矿模式调整为每 8 局交替，降低方向混杂。Q 从零开始，每步内部信号为是否新增木材减 0.02，学习率 0.3，折扣 0.9，探索概率 0.35。只用第 64 局快照。每次练习流对应一个旧 A 权重，编号 5111 到 5126，随机种子与角色写入 dev/ids.json。未覆盖旧 Q 或注册 Module。
2. 核对每个角色和动作。主实验有 12,384 条不同分支记录，同一底图内共用掉落种子。有木条件无需补救，各路复用自身相应记录。在线选择只暴露已选反馈。两种发布分配与对应稳定条件使用相同底图，不能相加当作独立样本。主表按每个旧权重组内两条训练流和两种分配汇总，8 个组在同一世界并共享几何。对比只重置方案的每 72 局平均净增 1.97 次成功，逐组剔除范围 1.79 至 2.07。对比简单通行规则的平均差为 −0.06，范围 −0.07 至 0。范围是敏感性检查。
3. 读过主结果才设计[库存实验](resource.md)，随后才设计[非消耗前提实验](facility.md)。再追加[强在线对照](online.md)和[自备原料检查](paid.md)。这些结果属于探索性诊断。库存评分期间冻结选择，每条流各 96 例。给木记录和旧路历史是共享准备。设施实验把相邻工作台记为位 1，熔炉记为位 2。设施位置与目标由实验提供。假设只包含必要设施的合取关系。移动、制作和尝试均经原生动作执行，候选集合没有读取制作配方。两类设置下初始直接采集在天然矿进行，补救面对上格。直接观察缺木才补救比一律替换路线更强。
4. 成本按实际调用 env.step 的次数累加，不计初态、主机推理、场景准备与重置。主实验 46,726 步含练习 3,209、基础资格 3,840、取材资格 1,584 和配对分支 38,093。库存追加 20,271，设施 27,672，实付测试 401。表格内是单策略选中执行成本，主表全流步数覆盖两种分配共 6,912 个决策，准备另计。真实生成总数 95,070 不包括回放或测试。5 个阶段程序内部墙钟时间依次约 9.68、43.29、18.58、25.55、0.51 秒。Python 3.10.22，NumPy 2.2.6，Torch 2.14.1+cu130，CPU，单线程，Mars d705e19f299a2303ff962121bf927949a58776c6。保留旧 Gym 提示。
5. 已给料的在线重排步差在 online.json 的 permutations。实际补齐全部 64 份证据，预先验证的回退决策不随顺序改变。将给料步差分别减去 401−128 即可得到固定取材记录下自备原料的重排差，范围 −94 至 +22 步。未重抽资格、材料或世界。8 组是沿用训练流分组，追加实验未执行神经网络 A。结果不可解释为 8 个独立环境。
6. 先做合成、再做新流，新增 9 个测试。全套 Mars 32 项通过，未做全仓、GPU 或正式实验。执行前哈希清单分别为 train、flow、analysis、resource、facility、paid。完整回执包含新代码、测试、报告、原生记录和检查点。

## 从归档复算

以下命令只读取已存在的结果，核对哈希后从逐步记录复算主表、库存表和各阶段的设施分析。验证器另行检查所选分支、步数、角色与上限。

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" C="$PWD/checkpoints/mars-sand-20261221"
export U="$PWD/results/mars-recheck-20261222" UK="$PWD/checkpoints/mars-recheck-20261222"
export UL="$PWD/logs/mars-recheck-20261222"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$UL"/{train,flow,analysis,resource,facility,paid,receipts}.sha256
"$MP" -m experiments.mars_recheck_analysis_v6 "$U/dev" "$UK/dev" "$U/summary.json" "$U/traces.json"
"$MP" -m experiments.mars_recheck_stock_v6 "$U" "$U/stock.json"
"$MP" -m experiments.mars_recheck_infer_v6 "$U/facility" "$U/conditions.json"
"$MP" -m experiments.mars_recheck_online_v6 "$U/facility" "$U/online.json"
"$MP" -m experiments.mars_recheck_paid_v6 "$U" "$UK/dev" "$U/paid" verify
"$MP" -m experiments.mars_recheck_verify_v6 "$U"
"$MP" -m pytest -q tests/test_mars*.py
```

## 可选原生复现

继承以上变量。使用两个新目录保留原件。合成测试可单独调用 tests/test_mars_recheck_v6.py 与 tests/test_mars_recheck_extra_v6.py。禁止关断 Python 断言。

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-recheck-replay-XXXXXXXX")"
K="$(mktemp -d "$KECRL_CHECKPOINT_ROOT/mars-recheck-replay-XXXXXXXX")"
for phase in train flow; do
    "$MP" -m experiments.mars_recheck_v6 "$phase" "$N/dev" "$K/dev" "$C/dev1" "$S/dev1/train.json"
done
"$MP" -m experiments.mars_recheck_analysis_v6 "$N/dev" "$K/dev" "$N/summary.json" "$N/traces.json"
"$MP" -m experiments.mars_recheck_resource_v6 "$N/dev" "$K/dev" "$N/resource"
"$MP" -m experiments.mars_recheck_stock_v6 "$N" "$N/stock.json"
"$MP" -m experiments.mars_recheck_facility_v6 "$N" "$K/dev" "$N/facility"
"$MP" -m experiments.mars_recheck_infer_v6 "$N/facility" "$N/conditions.json"
"$MP" -m experiments.mars_recheck_online_v6 "$N/facility" "$N/online.json"
"$MP" -m experiments.mars_recheck_paid_v6 "$N" "$K/dev" "$N/paid"
"$MP" -m experiments.mars_recheck_verify_v6 "$N"
"$MP" -m experiments.mars_recheck_plot_v6 "$N" "$N/cost.png"
for f in summary.json traces.json stock.json conditions.json online.json paid/summary.json; do
    cmp "$U/$f" "$N/$f"
done
```
