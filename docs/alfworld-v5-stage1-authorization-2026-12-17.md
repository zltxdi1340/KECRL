# ALFWorld v5 Stage 1 授权（2026-12-17）

候选冻结 SHA-256 `d48c033a00b10b251ea7dd0d71513658a5750d2c49aa63fd1791bccb00c34593`。Stage 1 许可 SHA-256 `e25827ca9509455004e01fc0633fa44c915617d460f3d7b5cbf42cb32948a6ed`。[候选冻结](../configs/alfworld_kecrl_v5_formal_freeze_2026-12-17.json) · [Stage 1 许可](../configs/alfworld_kecrl_v5_stage1_binding.json)

- 106 项冻结依赖逐项匹配，23 项 v5 CPU 回归独立复跑通过。80 格合成 Stage 2 的摘要和 LaTeX 凭证匹配，包括 2×2 全成本、Forgetting、FWT 与 BWT。v4 冻结和两阶段封存 SHA-256 与历史记录一致。
- 十颗种子的示范训练楼层均为 27、205、302、401，与开发评测楼层 5、301、420、423 和资格楼层 22、24、25、216、218、303 两两互斥。开发复验的 24 条示范记录与声明清单逐条匹配，23 条完成，共 292 步。ER-CRL 与 Modular-Router 使用公开反馈、已执行命令、任务文本与三值谓词历史生成候选特征。Stage 2 入口另行验签并排除 Stage 1 全部已用楼层。
- Fast Downward 的私有副本为 1,401,720 字节。按单格子进程退出释放映射核算，Stage 1 的 20 路并发保守上界为 15.51 GB，S1 为 12.12 GB。两个阶段串行，准备阶段共有 74 个不同示范场景，每个准备子进程处理一场。运行时、临时文件及 socket 采用 SSD 实体路径。
- 本许可覆盖十种子 S1 与 510 格 Stage 1。先完成 S1 再启动 Stage 1，各使用 20 路纯 CPU、单线程和训练语料 Landlock 隔离。Stage 1 每格协议预算 48,000 步，保留终局 7,200 步，单格墙钟上限 4,800 秒，矩阵累计上限 576,000 秒。失败即停止，禁止自动重试。终局评分需单独许可。

新检出需先将本许可和候选冻结设为 0444，执行入口会核查权限及 SHA-256。

```bash
tmux -S /home/zl202621/kecrl_ssd/KECRL/logs/alfworld-kecrl-v5/alfworld-v5-stage1.tmux -f /dev/null new-session -d -s alfworld_v5_s1 -c /home/zl202621/kecrl_ssd/KECRL bash scripts/alfworld_v5_stage1_and_s1_cpu20.sh
```
