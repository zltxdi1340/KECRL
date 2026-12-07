# Crafter 桥接 v1 零交互启动恢复

2026-12-06。首次 GPU0 快照为 15 MiB、0% 利用率、无活跃计算进程。独占记录起于北京时间 21:49:49。训练子进程创建 checkpoint 子目录时因父目录不存在退出，尚未执行 CUDA 初始化、原生环境构造、环境步或更新。无候选权重和资格结果。初次目录、日志和回执原位保留。 [原启动回执](../logs/crafter-knowledge-skill-bridge-v1/launch.json) [原失败日志](../logs/crafter-knowledge-skill-bridge-v1/train/worker.log)

恢复只调整编排。协调进程在桥接三个原前缀下各使用独立 `recovery01/` 子目录，并预建 checkpoint 父目录。子进程复用原封存 worker、数据清单、训练 seed、256 更新固定末点、资格标准和角色成本上限。沿用首次 48 小时窗口，首轮启动开销在原训练 600 秒限额中预留 2 秒。恢复前重新检查物理 GPU0 门禁，输出仍由本实验专用命名空间持久化。 [恢复绑定](../configs/crafter_knowledge_skill_bridge_v1_recovery01.json) [零交互预检](../logs/crafter-knowledge-skill-bridge-v1/recovery01-cpu-preflight.json)

恢复绑定 SHA256 为 `414075668f29015a16a5a3bf0aaa80d20bb96f3c5774bb3a8852997d0e14bea8`，绑定原启动、失败诊断、0 候选状态和恢复入口 SHA。 [原科学预检](crafter-knowledge-skill-bridge-v1-preflight-plan-2026-12-06.md)
