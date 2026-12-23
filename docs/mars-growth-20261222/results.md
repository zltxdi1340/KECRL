# Mars v7｜练多久值得预测吗？

2026-12-22。依据[事前开发检查](pilot.md)复用 v6 的取材策略 R，固定同一个世界。CPU 评估 16 条已有训练流，各 4 个快照，每个快照用同流相同 16 个新案例。共 1,024 局，3,592 个原生环境步，零新增训练更新。成功表示 4 步内获得木材。没有给新控制器发放资格。仅同一个 SPI，8 个历史分组，不作正式推断。

|累计练习局数|平均历史训练步|获得木材|留一组均值预测 MAE|沿用零练习 MAE|
|---:|---:|---:|---:|---:|
|0|0|0/256|0|0|
|4|15.19|36/256|20.76 pp|14.06 pp|
|16|51.50|140/256|25.89 pp|54.69 pp|
|64|200.56|175/256|19.31 pp|68.36 pp|

从第 16 到 64 局，平均多花约 149 个历史训练步，取材率增加 13.67 个百分点。6 条流提高、8 条持平、2 条下降。第 16 局得分为零的三条流，最后分别取得 11、13、12 次成功。两条下降的流则从 7、9 次跌至 0。这个分解是事后描述，不能据此部署停止阈值。样本少，持平不能视作永久平台。未记录中途资格费用，不能推论节省总交互。

预测只用同技能其他组的训练进度，短预算时还输给全零预测。没有验证自动选择技能、能力曲线跨技能预测或知识的因果贡献。随附的单轮选择器显式接收预测值，检查三因素、预算、复用、暂停和再决策的逻辑，不读取真值配方。

## 复核

在 /data/zl202621/KECRL 执行，基线 d49d13d。环境沿用 v6。开发归档在 results/mars-growth-20261222/pilot。新文件已同步到用户工作区，原生记录仅保留于数据盘。5 项新测试及合计 37 项 Mars 测试通过，未跑全仓、GPU 或正式实验。

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export PYTHONPATH="$T/Mars:$T/warp:$PWD" CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c logs/mars-growth-20261222/{before,receipts}.sha256
"$T/mpy/bin/python" -m pytest -q tests/test_mars*.py
out="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-growth-replay-XXXXXXXX")"
"$T/mpy/bin/python" -m experiments.mars_growth_pilot_v7 results/mars-recheck-20261222/dev checkpoints/mars-recheck-20261222/dev "$out/pilot"
for f in records.json summary.json; do cmp "$out/pilot/$f" "results/mars-growth-20261222/pilot/$f"; done
```
