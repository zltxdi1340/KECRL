# ALFWorld v4 Stage 1 执行授权（2026-12-14）

授权在 NVMe 工作根执行冻结的 115 格 Stage 1。绑定按冻结顺序逐项复制 115 个运行键，覆盖默认顺序 40 格、逆序 40 格、检测器噪声 35 格。仅准入 Stage 1 的训练、知识获取和资格，`valid_unseen` 与 `final_test` 继续封存，Stage 2 另行授权。

| 核验项 | 路径 | SHA-256 |
| --- | --- | --- |
| v4 候选冻结 | `configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json` | `63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924` |
| 原生开发验收 | `results/alfworld-kecrl-v1/v4-cpu-development/gate.json` | `1803b672f58878882b15c445492bdf1046ac3ed731bdba3ed51ec6131a8334bd` |
| 五种子准备屏障 | `results/alfworld-kecrl-v1/v4-cpu-preparation-check/prepare-seal.json` | `4a965c6a628a295cf95b51dd6f31be4a6515bbf450dff509d458a27b0c7df929` |
| CPU PyTorch wheel | `cache/alfworld-v4-torch/torch-2.6.0+cpu-cp312-cp312-linux_x86_64.whl` | `59e78aa0c690f70734e42670036d6b541930b8eabbaa18d94e090abf14cc4d91` |
| Stage 1 授权 | `configs/alfworld_kecrl_v4_stage1_binding.json` | `7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f` |

独立复核冻结的全部 19 项依赖。95 项 ALFWorld 回归在 PyTorch 2.6.0+cpu 下通过。Stage 1 授权通过候选冻结 SHA 绑定五种子准备屏障，并沿用冻结的上游授权 SHA。正式运行另建准备总封存，逐个核对五份公共准备产物的冻结科学内容 SHA。原生验收范围与统计见 [正式执行申请](alfworld-v4-formal-execution-request-2026-12-14.md)。

Stage 1 使用 `CUDA_VISIBLE_DEVICES=""` 和 20 路确定性静态分片。每路单 worker、单线程，按冻结索引模 20 分配。沿用 Landlock 读取边界。单格总预算为 48,000 步（含预留 7,200 步终局复用）及 4,800 秒，两阶段全矩阵累计单格墙钟上限为 576,000 秒。启动顺序为五种子准备、20 路训练、全部成功后汇总封存。已封存格可验签续跑，只有启动标记的格由独立审计处理。

```bash
tmux -S /home/zl202621/kecrl_ssd/KECRL/tmp/alfworld-v4-stage1.tmux -f /dev/null new-session -d -s alfworld_v4_s1 -c /home/zl202621/kecrl_ssd/KECRL bash scripts/alfworld_v4_stage1_cpu20.sh
```

运行日志位于 `logs/alfworld-kecrl-v1/v4-cpu/`，总封存路径为 `checkpoints/alfworld-kecrl-v1/v4-cpu/stage1-seal.json`。
