# ALFWorld v4 Stage 1 独立终审与 Stage 2 授权（2026-12-14）

Stage 1 独立终审通过。复核了 20 份分片回执、115/115 格只读封存及对应的启动标记和隔离计算产物，共 1,380 份槽位快照、1,495 份合格 Module 和 214,406 条原生事件。缺失与隔离格均为 0。五种子准备内容逐项匹配冻结 SHA，Stage 1 终局 reset 为 0。设备证据为 CPU 专用 PyTorch 2.6.0+cpu 运行入口、冻结设备约束和逐格身份；历史进程未采集文件描述符快照。 [机器审计回执](evidence/alfworld-v4-stage1-audit-2026-12-14.json)

| Stage 1 计数口径 | Probe | Training | Qualification | Reuse | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 实际交互（五种子共享准备各计一次） | 50,622 | 65,681 | 20,207 | 48,308 | 184,818 |
| 协议计费（准备成本对每格全额计入） | 50,622 | 179,399 | 106,007 | 48,308 | 384,336 |

Stage 1 最大单格计费 3,853 步，最大单格耗时 471.12 秒，累计 33,830.48 秒，20 路分片并发跨度 1,902.66 秒。逐格满足预留 7,200 步终局复用后的训练限额。

| 证据 | SHA-256 |
| --- | --- |
| v4 冻结 | `63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924` |
| Stage 1 授权绑定 | `7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f` |
| Stage 1 全局封存 | `a80a99aa7ec5d261e3630bb5d27f89905113062c7a7bf2694bb4ecaced6007dd` |
| Stage 1 独立审计 | `271583e026559953b9671e57099c03f0938b90046bb7d3c123cbe9db565b551d` |
| 终局清单 | `cdcc9cdf79bdfc2f9b99629f246f83d73af5ec3137ed391bf125af01b19148c4` |
| Stage 2 评分许可 | `e8572cb39af781a8f943077d8049b4393d7ce31a3c1c0fd3d364179514f72bb3` |

终审通过后，保管人在 `valid_unseen` 的冻结楼层 10、219、308、424 上按路径规则筛选。每个种子、任务族和分片按 `(SHA256(seed + ":" + game), game)` 排序，选前 5 条并哈希。清单含 300 个种子槽位条目和 123 个独立游戏文件。终局楼层与训练、开发评估、知识获取及资格楼层互斥。终局清单以 `0444` 封存于 SSD 的 `results/alfworld-kecrl-v1/v4-custody/final-manifest.json`。 [Stage 2 评分许可](../configs/alfworld_kecrl_v4_stage2_permit.json)

授权同一 115 格以 20 路静态分片执行纯 CPU 评分。每路单 worker、单线程、隐藏 CUDA。每格在线与最终快照各评估 60 局，终局 reuse 上限 7,200 步，两阶段共用单格 48,000 步与 4,800 秒、全矩阵累计 576,000 秒限额。评分子进程在 Landlock 下读取已封存的训练权重及授权终局语料，评分归档另存。单次启动，无自动重试。全部分片成功后汇总 `stage2-seal.json`。 [启动脚本](../scripts/alfworld_v4_stage2_cpu20.sh)

```bash
tmux -S /home/zl202621/kecrl_ssd/KECRL/tmp/alfworld-v4-stage2.tmux -f /dev/null new-session -d -s alfworld_v4_s2 -c /home/zl202621/kecrl_ssd/KECRL bash scripts/alfworld_v4_stage2_cpu20.sh
```

监督日志为 `logs/alfworld-kecrl-v1/v4-cpu/stage2-cpu20.log`，分片日志为同目录的 `score-N20-*.log`。
