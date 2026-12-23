# 隐藏技能依赖实验复核

2026 年 12 月 21 日。计划见 plan.md，事后检查见 checks.md。执行目录 /data/zl202621/KECRL，基线 d49d13d。用户工作区 e53247b 仅同步本轮新增源文件、文档与测试。不修改旧权重、旧实验、上游配置、论文或注册表。沿用 Mars d705e19f299a2303ff962121bf927949a58776c6、Python 3.10.22、NumPy 2.2.6、Torch 2.14.1+cu130，CPU 单线程，保留 Gym 警告。18 项 Mars 测试通过，未运行整个仓库的测试或 GPU 训练。

## 执行记录

- results/mars-hidden-20261221/dev/design.json 保存世界、朝向、种子和隐藏绑定。地图生成与盲化在 experiments/mars_hidden_v4.py 中。根 3211–3218，绑定种子 120047，布局种子 8290000 加 10 倍根号加角色序号。原控制器来源为 mars-sand-20261221，仅加载已校验的 A。路线采用 mars_dependency_v3.py 原有的共享正面与独立侧面程序。三个世界的预设库存响应分别为 00、11、01。每臂 9 步、独立副本，关掉外部奖励，前向推算位置。原生观测来自首帧 RGB 和库存，后续由执行器与评分器验证动作。
- 本轮使用了 v3 已知的 10 个几何族。3 族开放资格、4 族发现、3 族冻结迁移。发现期采用 v3 的 test 布局库，迁移期采用其 cal 库，按新种子重新生成与执行。不得表述为项目从未看过的世界。每个原始案例生成横向和纵向两份真实旋转场景。变化流在每个布局族、世界、遮挡组合内恰好有两轴各一次，顺序随机，方向可由公开首帧得到。情形一和二只呈现一个目标轴，情形三按条件切换，三者共享物理记录。
- 每轴每根 A、B、C 开放资格均为 24/24。物理环境步共 45,248，资格 7,040、发现分支 20,064、迁移分支 15,456、独立评分 2,688。每对旋转场景共用两次直接真值干预。程序内耗时约 6.78、23.40、17.72 秒。标定、资格与原始分支分别保存于 qual、learn、transfer 前缀的 JSON 中。动作表中 0 至 3 代表左、右、上、下，4 制木镐，5 操作。无路径消耗机会且计零实际动作，不能回退。原生执行和每策略回放成本分开统计。
- 学习器只读公开方向与 A 结果。联合表对各方向、接触与否、路线名独立计数，概率为 (有效数+1)/(尝试数+2)。观察不到所选路的技能内部实现。每次反馈只有是否成功干预及实际动作数，0 步也作为一次失败尝试。冻结前每 12 个案例记录一个快照。平局选择种子为 44000 加根号，迁移平局为 55000 加根号。选择器不接收根号。依赖排序只在事后由两种接触条件的概率差计算，未把正确路线作为监督。已知绑定对照能读内部标签，单列且不参与学习。
- 独立验证按已选记录重建统计量和选择，屏蔽其他反馈，核算各根三情形下主要对照的补证数、Brier 与步数。frozen.json 在迁移执行前生成并绑定。traces.json 记录迁移期方向、A 结果、所选名、有效性、步数。summary.json 中 previous 为未到位换 C，reverse 相反，only_B 和 only_C 为不看 A 成败只追加固定一路。overall 为使用到的分支资格加发现与迁移全程计费，common_overall 为全菜单资格统一计费，两者都按 168 例归一。定价 0.005。无解按 9 步计价时，给 operating 加上 0.005 乘 9 乘 unavailable 除以 72。diagnostic.json 为各根事后重排结果。日志和前后绑定在 logs/mars-hidden-20261221 下。

## 只读核对

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221" H="$PWD/results/mars-hidden-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export S="$PWD/results/mars-sand-20261221" C="$PWD/checkpoints/mars-sand-20261221"
export HL="$PWD/logs/mars-hidden-20261221"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
sha256sum --quiet -c "$HL"/{native,learn,frozen,before-transfer,post,receipts}.sha256
"$MP" -m experiments.mars_hidden_verify_v4 "$H"
"$MP" -m experiments.mars_hidden_analysis_v4 "$H/dev" "$H/frozen.json" | cmp - "$H/summary.json"
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars*.py
```

## 在新目录复现

```bash
set -e
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-hidden-replay-XXXXXXXX")"
for stage in qual learn; do
  "$MP" -m experiments.mars_hidden_v4 "$N/dev" "$C/dev1" "$S/dev1/train.json" "$stage"
done
"$MP" -m experiments.mars_hidden_learning_v4 "$N/dev" "$N/frozen.json"
"$MP" -m experiments.mars_hidden_v4 "$N/dev" "$C/dev1" "$S/dev1/train.json" transfer
"$MP" -m experiments.mars_hidden_analysis_v4 "$N/dev" "$N/frozen.json" "$N/traces.json" > "$N/summary.json"
"$MP" -m experiments.mars_hidden_verify_v4 "$N"
"$MP" -m experiments.mars_hidden_diagnostics_v4 "$N/dev" > "$N/diagnostic.json"
"$MP" -m experiments.mars_hidden_plot_v4 "$N" "$N/learning.png"
```
