唯一候选冻结 SHA-256：d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593

# ALFWorld v5 正式执行签发申请

本候选通过全部校准开发门。请求主对话在 CPU Stage 1 与独立 Stage 2 分别签发绑定。使用中央生成的只读规范 JSON 及其 SHA-256。签发前执行入口拒绝启动，Stage 1 期间无需任何终局清单。

- Stage 1 许可采用 schema alfworld-v5-central-permit-v1，phase=train，包含 freeze_sha256。
- Stage 2 许可采用同一 schema，phase=score，另绑定 stage1_seal_sha256、roster_path、roster_sha256。独立托管方提供 alfworld-v5-terminal-roster-v1 只读清单。它按 10 种子逐槽绑定各 5 局，包含游戏 SHA、楼层及局 ID。终局语料树存放在独立 v5 根目录的 sealed-scoring 子树。
- 输出目录为 logs/alfworld-kecrl-v5/formal-2026-12-17/d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593。每阶段 20 路静态分片，单进程单线程。Stage 1 聚合封存通过后，Stage 2 用同一只读权重与按局对齐的在线和终局快照评分。

## 启动模板

运行目录为 SSD 项目根。将许可路径和 SHA 从各自的中央签发文件填入环境变量。

```bash
freeze_sha='d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593'
bash scripts/alfworld_v5_formal_fanout.sh stage1 "$freeze_sha" "$train_permit" "$train_permit_sha"
bash scripts/alfworld_v5_formal_fanout.sh s1 "$freeze_sha" "$train_permit" "$train_permit_sha"
bash scripts/alfworld_v5_formal_fanout.sh stage2 "$freeze_sha" "$score_permit" "$score_permit_sha"
run_dir='logs/alfworld-kecrl-v5/formal-2026-12-17/d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593'
bash scripts/with_alfworld_v5_storage.sh -m experiments.alfworld_kecrl_v5_report \
  --index "$run_dir/stage2-seal.json" --s1 "$run_dir/s1/summary.json" --output "$run_dir/read-only-export"
```

20 路计算点估计为 Stage 1 2.76 小时、Stage 2 2.32 小时、S1 17.1 分钟，合计 5.36 小时。Stage 2 为历史耗时代理，封存和签发间隔另计。

## 本轮开发复验全表

| 臂 | 视图 | FP | 缺失 | 成功/24 | 开发复用步 | 总计费步 | 单格秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static | trivalent | 0% | 0% | 19 | 454 | 3921 | 287.73 |
| K-only | trivalent | 0% | 0% | 21 | 344 | 4477 | 442.85 |
| S-only | trivalent | 0% | 0% | 19 | 454 | 3921 | 271.31 |
| Full | trivalent | 0% | 0% | 21 | 344 | 4477 | 511.06 |
| Unverified-Rule-Update | trivalent | 0% | 0% | 21 | 344 | 3804 | 303.40 |
| STRIPS-RL | trivalent | 0% | 0% | 10 | 927 | 4718 | 364.23 |
| MTSGI | trivalent | 0% | 0% | 19 | 450 | 3950 | 309.48 |
| Causal HRL | trivalent | 0% | 0% | 21 | 339 | 4470 | 444.83 |
| ER-CRL | trivalent | 0% | 0% | 24 | 287 | 3898 | 156.37 |
| Modular-Router | trivalent | 0% | 0% | 23 | 403 | 4333 | 213.99 |
| Full | trivalent | 20% | 0% | 20 | 460 | 4806 | 462.55 |
| Full | trivalent | 0% | 10% | 21 | 378 | 4625 | 456.63 |
| Full | trivalent | 0% | 20% | 21 | 499 | 4842 | 469.67 |
| Full | closed_world | 20% | 0% | 20 | 460 | 4806 | 462.95 |
| Full | closed_world | 0% | 10% | 21 | 387 | 4651 | 456.54 |
| Full | closed_world | 0% | 20% | 21 | 495 | 4804 | 468.88 |
| Unverified-Rule-Update | trivalent | 20% | 0% | 22 | 393 | 4047 | 314.30 |
| Unverified-Rule-Update | trivalent | 0% | 20% | 17 | 677 | 4422 | 360.77 |
| MTSGI | trivalent | 20% | 0% | 20 | 495 | 4195 | 319.94 |
| MTSGI | trivalent | 0% | 20% | 17 | 677 | 4422 | 330.44 |
| Static | trivalent | 20% | 0% | 18 | 546 | 4218 | 239.61 |
| Static | trivalent | 0% | 20% | 19 | 606 | 4282 | 255.92 |
| Causal HRL | trivalent | 20% | 0% | 23 | 361 | 4678 | 459.44 |
| Causal HRL | trivalent | 0% | 20% | 20 | 646 | 5028 | 582.04 |

[唯一候选配置](../configs/alfworld_kecrl_v5_formal_freeze_2026-12-17.json) · [完整开发复验](alfworld-v5-dev-recheck2-2026-12-17.md)
