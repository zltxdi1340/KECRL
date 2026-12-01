# v3 outer_200：执行准备与有效训练绑定v2（2026-11-27）

**执行层、完整持久化人造流程、新CPU审计和训练绑定已完成；真实训练尚未启动。** 当前有效文件是[train-binding_v2](../configs/libero-v3-outer200-train-binding_v2.json)，**1,143项依赖**完整继承原1,128项科学闭包，独立新进程预检通过。SHA为`46709b10efc343c1fdc2c2f9e3324a68322767b5c6699871b109e686b0440526`。v1绑定因纳入未封存日志而校验失败，保留原件且继续拒止，不能使用。

执行[科学方案](libero-v3-outer200-plan-2026-11-27.md)与[执行契约v2](libero-v3-outer200-execution-contract-v2-2026-11-27.md)：固定seed2026112701/02/03、v3共享3A/1408宽和1,499,144参数、零XYZ268、原MSE/学习率/采样、source B′/C′各200、目标500。没有训练研究模型、读取研究示教/权重/初态或其SHA，也没有环境交互和新成败结果。

新版入口为`libero_v3_outer200_execution_v2.py`、`run_libero_v3_outer200_v2.py`、`audit_libero_v3_outer200_v2.py`、`execute_libero_v3_outer200_v2.py`；旧source50文件和科学冻结原字节保留。入口、路径和验证证据版本化，11个训练/初始化/审计/实际调用监测核心AST与已完成人造主流程一致，未改算法数值、loss、模型或继续门。

| 完整人造主流程实际计数 | 数值 |
|---|---:|
| source Adam / 数据梯度 / 临时SGD / 恒等拉回 | 2,400 / 19,200 / 4,800 / 9,600 |
| target Adam / backward | 各9,000 |
| 既定训练前向 / 空间读出 | 28,200 / 56,400 |
| source last200 / target last500 | 12 / 18 |
| 冻结签名检查 | 24,052 |
| 任务遥测 / 更新遥测 | 9,600 / 2,400 |
| 额外完整梯度范数 / 支持裁剪调用 / 外层裁剪调用 | 19,200 / 4,800 / 2,400 |
| 初态读取 / 物理步 / 本折probe query前向 | 全部0 |

合成网络P=1387，不是研究Policy；fake HDF5/公共权重/检查点均由测试生成，二进制保存在受控日志目录，不能当作LIBERO结果。主流程PID7288、账本耗时1035.624秒，逐更新准入/完成和30个检查点的fsync均完成；最终11,400次更新、在途预留0。

两折均在其余四source的六个source200完成后，才开放本折probe support。query在自己的probe折始终拒止，另一折合法source query只作训练反馈。Guard在实际autograd/Adam/手动SGD/范数调用前计数，拒止VJP、超额调用、last50端点和封存分区；主流程采集同次loss/norm/scale并核对任务/更新记录，不能靠返回计数字段冒充实际工作。

新CPU审计PID12803（与主进程不同）完成**208,321项核对**，逐份读取30个人造模型，检查SHA、Adam步数、冻结骨干与zeroXYZ状态、18个目标初始化及其source last200/固定A来源；独立生成200/500步采样计划、复核40,200条调用追踪和全部遥测标量。审计只重算来源、计数和标量公式，不执行模型前向、autograd、优化器、HDF5、初态或环境，不声称重放训练数值梯度。360个布尔条目验证未达门即拒止解锁；没有运行360条模拟环境或真实闭环。

**293项定向与相关回归测试通过**：最终新版执行104项、科学协议与原算法189项；编译、环境和差异检查通过，未跑全量pytest。最终测试在已审计的完整人造产物上重新执行全部断言并重读模型；没有再次执行11,400次训练。额外三个用例明确拒止把当前目录中的控制台日志、progress.json或任意output.log纳入绑定。

准备中两处中止/修正均保留：

- 首个合成v1进程在6,150次更新后消失，未产生完成审计，原因未确认。原目录不覆盖、不复用部分模型；合成v2从头完成全部2,400+9,000更新和新CPU审计。
- 首个训练绑定v1收录了仍在写入的binding-console.log，stdout落盘后SHA变化，预检立即拒止。没有研究payload访问。原绑定、代码、授权、日志全部保留；新版入口和绑定v2只接受已封存证据白名单，排除控制台与进度输出，并在新CPU进程重新核验完整人造产物。当前预检通过不依赖失效v1准入。

有效绑定显式保留新旧数值核心代码SHA和完整人造主流程谱系，不把复制、旧部分模型或新审计误写为重新训练。本轮研究载荷读取与SHA、真实优化器更新、物理步全0；研究输出/检查点目录尚不存在。GPU对合成与审计隐藏，未检查空闲或占用GPU。合成验证证明计数、持久化、准入和审计路径；不能由P=1,387的时间直接保证真实P=1,499,144模型的耗时。研究配置的3,600秒及RSS/CUDA/缓存硬上限保持，未来真实启动由资源看护器执行，未放宽。

证据：[完整人造训练日志](../logs/libero-v3-outer200-execution-20261127-v2/human/train.log)、[新CPU审计](../logs/libero-v3-outer200-execution-20261127-v3/verified-human-audit.json)、[最终执行测试](../logs/libero-v3-outer200-execution-20261127-v3/tests-final-bound.log)、[回归](../logs/libero-v3-outer200-execution-20261127-v3/tests-related.log)、[AST核对](../logs/libero-v3-outer200-execution-20261127-v3/core-equivalence.json)、[绑定凭证](../logs/libero-v3-outer200-execution-20261127-v3/binding-prepared.json)、[机器索引](evidence/libero-v3-outer200-execution-preparation-2026-11-27.json)、[最终完整性](../logs/libero-v3-outer200-execution-20261127-v3/final-integrity.json)。

下一步须用户明确启动，先核对GPU0空闲/UUID，再调用`experiments.execute_libero_v3_outer200_v2 --run-stage --binding configs/libero-v3-outer200-train-binding_v2.json --log <新持久日志目录>`，完成真实训练及独立CPU审计后才能另建评估绑定。本次未授权或执行该真实阶段。原继续门不变，validation task2/6、held-out task5/8/9及资格分区继续封存；无SPT接受、Knowledge更新或Module注册。
