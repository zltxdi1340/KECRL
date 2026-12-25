# v26 复核入口

在 `/data/zl202621/KECRL` 运行。只读复核无需重跑环境。保留原始目录绑定，切换路径会影响核验。以下命令在总表、清单和回执落盘后可用。

```bash
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
"$MP" -m experiments.verify_mars_transfer_v26 check
"$MP" -m experiments.verify_mars_transfer_v26 donor
"$MP" -m experiments.report_mars_transfer_v26
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars_transfer_v26.py
```

## 读取数据

- `results/mars-transfer-v26-20261224/` 保存 `development.json`、`calibration.json`、`freeze.json`、`donor-gate.json`、`release.json`、`summary.json`、`inventory.json` 和 `receipt.json`。主清单绑定各阶段的轨迹、重复执行摘要和逐根审计。单独追加的 `unobserved.json` 在清单封存之后生成，分析入口和说明由 `unobserved-lock.json` 绑定。
- 日志目录为 `logs/mars-transfer-v26-20261224/`。其中 `launch.sh` 为当次正式流水线记录，依赖上面的运行环境。校准按 [独立协议](calibration.md) 先单独完成。采集以独占方式创建文件，原始证据目录不用于再次运行。
- `experiments/mars_transfer_v26.py` 按角色划分种子，`scripts/mars_transfer_v26.sh` 用 26 个 CPU 进程分发独立作业，先执行后复跑。`experiments/audit_mars_transfer_v26.py` 从事件重建证据、资格和实付动作并生成释放记录。`experiments/stats_mars_transfer_v26.py` 复算读数与统计判据，`experiments/unobserved_mars_transfer_v26.py` 只读既有轨迹和面板完成补充诊断。
- `target/0-S.json` 等单元元数据绑定供体、所接初始库和压缩前轨迹哈希。`target/0-S.gz` 按生命保存动作、候选、环境响应和证据。`target/audit-0.json` 记录各臂成本，`target/score-0.json` 记录各臂读数，`donor/0-cold.json` 保存完整可移交内容。对应的 `panel/0-panel.gz` 保存独立题目和观测。Crafter 使用 `craft/` 与 `cpanel/`。
- 环境适配器跳过无关图像渲染，保留夜间图像噪声所需的随机数消耗。两环境各做过 840 步加速与原渲染轨迹对照。正式复跑使用相同加速实现。审核不等同于外部团队独立复现。
