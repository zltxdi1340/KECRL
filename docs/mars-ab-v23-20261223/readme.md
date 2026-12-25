# Mars A/B v23 运行与复核

主项目运行目录为 `/data/zl202621/KECRL`。结果和日志保存在该目录，阅读副本同步到用户指定工作区。仅执行 CPU 表格学习与模拟器交互，Python 3.10.22、NumPy 2.2.6，Mars 版本 d705e19f299a2303ff962121bf927949a58776c6。运行入口 [scripts/mars_ab_v23.sh](../../scripts/mars_ab_v23.sh)。[开发协议](protocol.md) · [预检条件](pilot.md) · [附加诊断](diagnostics.md)。

## 查看进度

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
ID=mars-ab-v23-20261223
G=$PWD/results/$ID
L=$PWD/logs/$ID
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
tmux ls || true
tail -n 10 "$L"/driver-*/status.log
for mode in run repeat; do find "$G/batch" -name "$mode.json" | wc -l; done
for k in pilot before readout; do sha256sum -c "$L/$k.sha256" --quiet; done
```

每阶段共 400 份完成凭据，其中 368 个在线单元与 32 个评分面板。A、B 每个独立根分别有 6、17 个在线条件。每个单元使用独立临时名称，写完才发布完成凭据。单元中断会保留局部轨迹，继续时仅从该单元开头重算。不得把重复和不完整单元计为额外样本。

## 中断与验收

- 若 tmux 正常运行，请勿重复启动。若缺少完成凭据并且原进程已经退出，先检查失败记录，再在上述工作目录执行 `tmux new-session -d -s mars23 -c "$PWD" 'bash scripts/mars_ab_v23.sh'`。脚本通过文件锁防止双启动，核对代码及预检摘要，跳过已完成的单元。对已完成凭据的缺失或错配不得手工补写、删除、改摘要或跳过断言。
- 全部重放通过后，验收目录为 `results/mars-ab-v23-20261223/batch`，逐根文件为 audit-编号.json 和 diagnostic-编号.json，汇总为 summary.json 和 report.md。日志需有 VERIFIED、REPORT、EXIT 0，检查 driver 目录中 after.sha256。每个 run.json 包含相应轨迹解压后的摘要、步数和工作进程费用，独立进程重复验收对应 repeat.json。
- 若在线与重放数据均已通过但汇总失败，保留失败记录与原始版本，原因查清后只重算离线评分。不得重调效果阈值。报告另附所有受限结论，按实际成本记账。若本批已完成并已交付验收结果，不再启动其他批次。

## 只重算评分

以下使用相同的环境变量，在已有完整结果上确认逐根摘要与原轨迹一致。重复汇总要求与原结果相同。

```bash
seq 0 15 | xargs -n1 -P16 "$MP" -m experiments.audit_mars_ab_v23 "$G" batch
"$MP" -m experiments.audit_mars_ab_v23 "$G" batch summary
"$MP" -m experiments.readout_mars_ab_v23 "$G" batch
"$MP" -m pytest -q tests/test_mars_ab_v23.py tests/test_audit_mars_ab_v23.py
```

预检入口与主批共用实现，stage 为 smoke 或 pilot。独立初检 4 根中，B 主策略有公共库平均每生存活 246.05 步，无库 199.03 步；4 根自主行动占比分别为 84.68%、92.46%、78.25%、83.41%。两个候选族都有练习，8 个注册项均在后续成功调用。仅用于准入。首轮接口检查 9000 步，隔离开发预检 38462 步，均另有等量重放。

## 同图探针修正版 v23.1

2026-12-24 已完成 v23 和 v23.1，日志均 EXIT 0。两批无需再次启动。修正原因见 [probe.md](probe.md)，原结果与完整复跑结果分开存放。v23.1 复用原独立评估面板，未重新选择地图。原授予的夜间计划已执行完毕，自动巡检只需验证完整性。

```bash
sha256sum -c "$L/probe.sha256" --quiet
for file in "$L"/driver-*/after.sha256 "$L"/probe-*/*.sha256; do sha256sum -c "$file" --quiet; done
seq 0 15 | xargs -n1 -P16 "$MP" -m experiments.mars_probe_v231 "$G" batch score
"$MP" -m experiments.mars_probe_v231 "$G" batch report
"$MP" -m experiments.summary_mars_probe_v231 "$G" batch
"$MP" -m pytest -q tests/test_mars_probe_v231.py
```

事后机制诊断可用 `"$MP" -m experiments.check_mars_ab_v23 "$G"` 复核，耗时约 1 分钟；仅重建匿名编码，新增环境步为零。原始文字结果保留在 logs/mars-ab-v23-20261223/after-analysis.log。模拟器依赖可追溯至各批摘要。汇总 CSV 的空字段为不适用或没有早期项目；不要补零。A 的 visited、stocked 按每生均值，B 按每 4200 步累计。A 的 error_auc 是风险面板按生命进度积分，B 是机制面板按实付步积分，跨组不可相减。

对照名称及边界详见 protocol.md。所有批次使用保留身份的开发数据，不能把两轮分别当成独立样本。主批成功门未过，不追加正式训练。
