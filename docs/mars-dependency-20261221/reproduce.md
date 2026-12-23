# 三路线实验复核

2026 年 12 月 21 日。主方案见 plan.md，结果后检查见 diagnostic.md。执行目录 /data/zl202621/KECRL，仓库基线 d49d13d。用户工作区 e53247b 仅同步新增文档、脚本和测试。未改动上游世界、旧权重、论文、既有正式记录或任何注册表。仅加载 Mars 沙地 v1 的 8 个开发 A 权重。Mars 为 d705e19f299a2303ff962121bf927949a58776c6，Python 3.10.22，NumPy 2.2.6，Torch 2.14.1+cu130，单线程 CPU。沿用原来的 Gym 环境及其维护警告。15 个定向测试通过，未运行全库或 GPU 测试。

## 数据和费用

- 规则分别为 default、world_npc_ach、world_terr_npc_ach，直接试沙时空手、持镐的树苗增量分别为 00、11、01。预测标签为持镐结果严格优于空手。先验为三者等权。标定时只学习有效接触率与实际动作成本，不学习矿物规则。执行失败不提供世界标签。A 有效阴性时持镐接触可消除 1/4 平均平方误差。A 未接触时三种规则都可能，持镐后剩余期望方差为 1/6，因此误差降幅为 2/9 减 1/6，即 1/18。B、C 的差异来自执行成功率及费用，不能主张 B 或 C 单独比 A 必然信息更高。
- 读原生首帧 9×9 可见格并按动作积分，工具由真实 make_wood_pickaxe 动作制作。B 的工坊往返前缀不走目标正面和侧面邻格，之后调用冻结 A。C 只能从侧面瞄准。C、P 通过相同的公开地图计算有无路径，无法完成即记零次动作、零条证据。允许的免费计算包括几何规划和表格查找，未将程序开发和计算资源折合为环境步。P 为相同工坊中点与先 A 后至多一条追加路线限制下的自由方向规划，不是全局最优策略。
- 案例清单位于 results/mars-dependency-20261221/dev/ids.json。每根随机种子 739100 加根号，沿用 3211–3218 八个根。新布置与过往任务共享距离、执行接口和规则，独立的是本轮角色、抽样与记录。每个角色内的旋转、反射、交换设施使用同一布局族。三族资格只验证无遮挡，三族标定暴露四种阻挡，四族评估每族两种摆放、每种三个世界与四种阻挡。原生重置种子在四种配对阻挡内相同。同一根内的 96 个案例不是独立种子。
- prepare-0 至 prepare-2 为资格和标定，test-0 至 test-2 为所有评估分支及评分。摘要 summary.json 包含各方法逐根结果和分组计数，traces.json 为主价格的决策轨迹。swap/ 为追加干预。接触概率按成功数加 1 除以有效尝试数加 2，无法发起的 C 不参与条件估计，但仍是可用率分母。动作值只用 A 的观测、公开可走性与标定经验。对组内同分优先 B。回放时不能用另一臂的未选择观察更新预测。
- 主运行 24,656 步，资格 4,928、标定 3,744、评估分支 14,448、独立评分 1,536。内部耗时准备约 8.03 秒、评估约 16.80 秒。另有无遮挡替换诊断 3,744 步。未做优化器更新。主运行与各策略的独立回放不能相加。每个方法的全成本计入实际使用的各路线本轮资格。pool、front、history 还计入每根 A/B/C 联合标定 322 步，未向它们分摊额外 P 对照。无偿先验包括冻结 A、手工规定的工坊到访过程和独立的程序规划器。
- 追加检查独立枚举可能响应、复算主策略选择和总成本、检查 B 前缀和 C 逐步一致性。路线图取 3211 根、编号 69（从 0 开始）的原生动作，对齐同一初始地图。图中虚线为最后一次操作，未在地图上画出原游戏库存。日志位于 logs/mars-dependency-20261221。

## 只读复核

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" C="$PWD/checkpoints/mars-sand-20261221"
export OUT="$PWD/results/mars-dependency-20261221" LOG="$PWD/logs/mars-dependency-20261221"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$LOG/prepare.sha256" "$LOG/test.sha256" "$LOG/swap.sha256" "$LOG/receipts.sha256"
"$MP" -m experiments.mars_dependency_analysis_v3 "$OUT/dev" | cmp - "$OUT/summary.json"
"$MP" -m experiments.mars_dependency_verify_v3 "$OUT"
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars*.py
```

## 新目录重跑

```bash
set -e
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-abc-replay-XXXXXXXX")"
"$MP" -m experiments.mars_dependency_v3 "$N/dev" "$C/dev1" "$S/dev1/train.json" prepare
"$MP" -m experiments.mars_dependency_v3 "$N/dev" "$C/dev1" "$S/dev1/train.json" test
"$MP" -m experiments.mars_dependency_analysis_v3 "$N/dev" "$N/traces.json" > "$N/summary.json"
"$MP" -m experiments.mars_dependency_swap_v3 "$N/dev" "$N/swap"
"$MP" -m experiments.mars_dependency_verify_v3 "$N"
"$MP" -m experiments.mars_dependency_plot_v3 "$N/dev" "$N/routes.png"
```
