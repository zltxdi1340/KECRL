# v3 outer_200：真实训练技术中止与恢复提案（2026-11-27）

**已按用户授权在GPU0启动真实训练；监督器技术异常导致中止，训练与独立审计尚未完成。** 这是一次不完整执行，没有闭环结果或继续门判定。原输出、两个已写出的source检查点和所有绑定原样保留，没有自动重试。

启动前核对[有效训练绑定v2](../configs/libero-v3-outer200-train-binding_v2.json)的1,143项依赖，GPU0无计算进程、显存15 MiB、利用率0%，GPU UUID符合绑定；`/data`挂载且有足够空间。按原科学配置使用seed2026112701/02/03、固定v3共享3A/1,499,144参数、零XYZ268、source200、target500、原MSE、GPU0/FP32禁TF32及确定性单线程。执行命令与授权见[launch.json](../logs/libero-v3-outer200-training-preflight-20261127-v1/launch.json)及[preflight.json](../logs/libero-v3-outer200-training-preflight-20261127-v1/preflight.json)。

## 中止证据与范围

[监督器完整异常栈](../logs/libero-v3-outer200-training-preflight-20261127-v1/console.log)定位到历史`execute_libero_v3_source_abc.process_rss()`中的`Path('/proc').glob('[0-9]*/stat')`：glob在向循环交付路径之前调用`exists/stat`，进程53939恰好退出，抛出`ProcessLookupError`。异常发生在循环体内的`try`之外，因而没有被原有异常处理捕获。随后`launch`的异常清理路径终止了训练子进程51479；监督器51470记录[stopped_no_retry](../logs/libero-v3-outer200-training-20261127-v1/stopped.json)。只读检查时两者均已退出，GPU无该训练计算进程。

这是监督器读取进程元数据的竞态，不是观测到的模型数值异常。没有完成的主流程训练元数据、CPU审计或最终资源记录，不能据此宣称训练数值、检查点完整性或全部资源账本通过审计。

[最后持久化进度](../results/libero-v3-outer200-20261127-v1/train/progress.json)为第一折probe0、seed2026112702、B′的update127（从0计数），状态`update_completed`：

| 最后进度快照记录 | 完成数 |
|---|---:|
| source Adam | 528 / 2,400 |
| source数据梯度 / 恒等拉回 | 4,224 / 2,112 |
| 临时source SGD | 1,312 |
| source任务遥测 / 更新遥测 | 2,112 / 527 |
| source last200写出 / target last500写出 | 2 / 0 |
| target Adam / backward | 0 / 0 |
| 初态读取 / 物理步 / 封存角色读取 | 全部0 |

该快照在实际Adam完成后、当前更新遥测提交前写出，所以更新遥测527与Adam528相差1符合写入顺序；不能把它写成独立发现的训练计数错误。快照账本时间218.275秒，不是完整训练耗时或监督器最终峰值。未正常结束并独立审计，报告使用“最后持久化记录”，不把它当作所有未落盘操作的最终核算。

第一折其余四source任务的support/query缓存已构建8份；本折probe support尚未开放，probe query继续拒止。新检查点目录仅有probe0、seed2026112701的B′/C′两份last200（各62,790,864字节）。此次事后检查仅列目录与文件大小，**没有读取或哈希检查点二进制，也没有再次读取示教/公共权重**。完整训练history、batch plan、source引用与调用trace仍在已退出进程的内存中；既有检查点不等于完整独立审计证据。

## 版本化工程修复与验证

新增独立[监督器候选v2](../experiments/libero_process_watchdog_v2.py)，不改历史执行器、训练器、审计器、科学配置、SHA或绑定，也未将其偷偷接入现有真实执行。新模块本身不提供研究执行权限：未来采用它必须另绑入口与新输出路径。

- 使用`os.scandir`只枚举进程名称，所有可能随进程退出而失败的stat内容读取均进入异常处理，仅跳过ENOENT/ESRCH。
- `/proc`枚举失败、权限错误、I/O错误、格式损坏继续拒止，不能返回0掩盖内存看护失败；RSS/时间上限和单次启动规则保持。
- 清理时的进程消失竞态不覆盖原始中止原因；其他清理错误保留异常链。不加入重试、自动扩预算或宽松训练门。

[23项定向测试](../logs/libero-v3-outer200-training-stop-20261127-v1/watchdog-tests.log)通过，覆盖人造进程树、两类消失竞态、权限/I/O拒止、RSS/超时停止、清理竞态、子进程失败不重试、日志拒绝覆盖，以及一个不导入模型/环境的小型真实Python子进程。环境检查通过；该验证不消耗研究数据、模型前向、优化器更新或物理步，也不等同于恢复执行全链审计。没有重跑全量pytest或完整人造训练。

## 待批准的具体恢复方案

建议**完整重跑，原现场只读保留**。原因是现有2份检查点缺少原主进程未落盘的完整训练history与账本；直接复用会额外引入“如何独立证明部分训练谱系完整”的恢复规则。本提案不把它们当作合格完成模型，也不补造缺失元数据。

| 下一次新增执行范围 | 固定规格 / 上限 |
|---|---|
| seeds、模型、采样、优化器、loss | 全部保持本轮原定义，不按结果选seed或checkpoint |
| source更新 / 数据梯度 / 临时SGD / 恒等拉回 | 2,400 / 19,200 / 4,800 / 9,600 |
| target适应 | 18 × 500 = 9,000次 |
| 输出 | 新的`results/libero-v3-outer200-20261127-v2/`与同名checkpoints目录；禁止覆盖原v1 |
| 版本化绑定 | 拟建`configs/libero-v3-outer200-train-binding_v3.json`；必须覆盖修复后的新监督入口、路径变更和验证证据 |
| GPU与时间/内存门 | 原GPU0 UUID/空闲门；训练3,600秒、CPU审计1,800秒；RSS/CUDA各8 GiB等原上限保持 |
| 初态/物理步/评估/后续分区解封 | 全部0；训练完整通过新CPU审计后才能另建评估绑定 |

旧执行最后记录的528次source更新及其全部开销单列保留，**不从账本抹去或算成新运行的免费工作**。新增2,400+9,000属于恢复所需的额外计算授权，不是原预算内自动续跑。本提案尚未建立恢复绑定，也没有启动恢复训练。

需要另立恢复绑定的明确来源是[执行契约v2第19行](libero-v3-outer200-execution-contract-v2-2026-11-27.md)：“异常保留现场、不覆盖、不自动重试，恢复需另立版本化绑定。”当前训练现场也记录`no_automatic_retry=true`。完整重跑还将额外消耗source更新，超出原单次2,400次总预算，因此需要用户确认新增计算范围。随后先完成监督入口/路径的版本化、必要合成验证及绑定，再过GPU空闲门启动。原科学阈值和validation/held-out封存不变。

机器证据索引见[evidence JSON](evidence/libero-v3-outer200-training-stop-2026-11-27.json)。本轮没有成功率、候选去留、Knowledge更新、SPT接受或Module注册结论。
