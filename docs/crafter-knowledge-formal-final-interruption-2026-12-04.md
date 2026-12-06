# Crafter 正式 v2 终局硬中断回执

2026-12-04。终局四路已按中央许可启动，分片为 8/8/7/7，四路均为 CPU 单线程。终局执行在北京时间 22:10:29 硬中断。四路各启动首根，剩余 26 根未启动，30 根均缺终止回执。当前阶段待中央处理硬中断。 [终局许可与预算](crafter-knowledge-formal-final-permits-2026-12-04.md) [启动回执](../logs/crafter-knowledge-formal-final-run-20261204-v2/launch-receipt.json)

监督脚本在读取 `public_observation` 记录时访问了这种记录没有的 `role` 字段，触发 `KeyError`。该异常触发监督脚本向四路 worker 发送 SIGTERM。四路进程已退出。中断发生在闭包外监督脚本，修复点是按 `event` 区分物理操作与公开观测记录，并让监控解析异常独立于预算超限处置。原脚本和运行证据已保留。 [监督脚本](../logs/crafter-knowledge-formal-final-run-20261204-v2/supervise_final.py) [进程监控日志](../logs/crafter-knowledge-formal-final-run-20261204-v2/progress.jsonl)

| 根流 | 分片 | step 尝试 | 已完成 step | 已完成显式 reset |
|---|---:|---:|---:|---:|
| 2026120301 | 0 | 57 | 56 | 7 |
| 2026120302 | 1 | 57 | 57 | 7 |
| 2026120303 | 2 | 57 | 56 | 7 |
| 2026120304 | 3 | 56 | 56 | 7 |
| 合计 | 4 路 | 227 | 225 | 28 |

物理账本还确认 28 次原生构造和 28 次受控重建。三类操作各有 28 次可核实的内部 World.reset。225 次已完成 step 各有 1 次可核实原生 step 和 World tick。2 次 step 尝试缺完成记录，实际是否执行不能从账本确认。四个首根现场共保全 240 个文件及其 SHA。 [中断证据与逐根清单](../results/crafter-knowledge-formal-v2-native-20261203/final-stage-interruption-v2.json)

中断证据 SHA256 为 `99eaeb40c7e6d108c3b233e527d0b30d737a388cd13525659422b542c0ffa607`。中央终局注册册 SHA256 为 `5d342aae0816915f04c9f54fed09b7ff5d30d32114c943055859736e115a7168`。已重新核对 30 根知识封存回执、索引和主终点输入字节，以及 119 项冻结闭包和三项中央补充文件。知识写回、参数更新与评分调用均为 0。

冻结 runner 的根流目录采用独占创建，现有四个部分目录保留原位。全局 `final-seal.json` 需先具备全部 30 根终止回执，当前 seal 缺失，评分仍封存。请中央按冻结规约处理本次硬中断。 [硬中断处理条款](crafter-knowledge-formal-execution-freeze-request-v2-2026-12-03.md)
