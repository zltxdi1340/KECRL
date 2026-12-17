# ALFWorld v5 Stage 2 评分授权

Stage 1 的 510 格与十种子 S1 已通过独立终审。[终审回执](alfworld-v5-stage1-and-s1-audit-2026-12-17.md)

| 绑定凭证 | SHA-256 |
| --- | --- |
| v5 科学冻结 | `d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593` |
| Stage 1 授权绑定 | `e25827ca9509455004e01fc0633fa44c915617d460f3d7b5cbf42cb32948a6ed` |
| Stage 1 全局封存 | `752932301b7f1cf907bfc282d59c7cf851f75d976ce68c3a2d64c055224d57f7` |
| 十种子 S1 摘要 | `9a5eb7e252380123663ea1995b04fd804bb2343fa2eb8460f51c4f516e64a2a3` |
| 十种子终局清单 | `0e64de219f765b608009f3be6a5a83c62b1afac1e5a7de13c9b4c1ea8dfd08c2` |
| Stage 2 许可 | `5a19c4b639979e9733696dc7f67a94adda4bdc651ed2c3704362ac91dbd20571` |

独立保管人从 SHA 匹配的官方 `json_2.1.2_tw-pddl.zip`，在 `valid_unseen` 的冻结楼层 10、219、308、424 选样。先按冻结的场景路径规则过滤与分片，再按每种子、任务族与分片的 `(SHA256(seed + ":" + game), game)` 排序取前 5 条。保管流程仅提取选中游戏。前五颗种子的场景顺序和文件 SHA 与既有托管清单一致。此次十种子共 600 条清单条目、132 个独立游戏文件，均与 Stage 1 所用楼层互斥。清单及游戏以 `0444` 保存于 SSD 的 `third_party/alfworld-v5-20261216/sealed-scoring/`。

冻结评分入口以 `roster_sha256` 锁定终局清单，清单绑定 Stage 1 许可、封存与 S1 摘要 SHA。启动脚本对六个 SHA 逐项检查，评分许可保持冻结入口要求的字段格式。[Stage 2 许可](../configs/alfworld_kecrl_v5_stage2_permit.json)

授权 510 格以 20 路单线程纯 CPU 静态分片评分。每格配对在线与最终快照各 60 局，终局复用上限 7,200 步。冻结入口实施每格评分 4,800 秒及两阶段合计格耗 576,000 秒限制。每格使用新的评分子进程，在 Landlock 内读取已封存权重、获准终局语料及剥离版 Fast Downward。映射随子进程退出释放。各格只启动一次，全部分片成功后聚合 Stage 2 封存。[启动脚本](../scripts/alfworld_v5_stage2_cpu20.sh)

```bash
tmux -S /home/zl202621/kecrl_ssd/KECRL/logs/alfworld-kecrl-v5/alfworld-v5-stage2.tmux -f /dev/null new-session -d -s alfworld_v5_s2 -c /home/zl202621/kecrl_ssd/KECRL bash scripts/alfworld_v5_stage2_cpu20.sh
```

启动日志位于 `logs/alfworld-kecrl-v5/stage2-cpu20-launch.log`。新检出运行前按冻结入口要求，将候选冻结与 Stage 2 许可设为 `0444`。
