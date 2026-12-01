# v3 outer_200：360条source闭环评估绑定准备（2026-11-27）

**评估入口、独立CPU审计、完整人造流程与执行绑定已完成；真实评估未启动。** 有效文件：[eval-binding_v1](../configs/libero-v3-outer200-eval-binding_v1.json)，1,166项依赖，完整保留原1,155项训练闭包。绑定SHA：`d90b63ea5a5239139d39515fe97376035390f183dc24d6a8c99e59aa4d384ad7`，写完绑定控制台后由新CPU进程复验通过。

遵守[评估契约](libero-v3-outer200-evaluation-contract-2026-11-27.md)，仅读取[已审计训练](libero-v3-outer200-training-results-2026-11-27.md)的JSON和代码/配置。18个target last500的路径、SHA、身份、初值、冻结及批次签名从训练元数据引用；没有打开、哈希研究模型、HDF5、RGB或初态容器。真实模型前向、梯度、更新与物理步均0，研究评估输出目录尚不存在。

## 已绑定的下一阶段范围

| 字段 | 固定值 |
|---|---|
| 队列 | task0/1 × seed2026112701/02/03 × A/B′/C′ × source初态0..19，共360条 |
| 模型 | 本次重跑18个target last500；source200端点和216,451项训练审计仅作JSON谱系 |
| 策略 | 固定v3共享3A/1408宽、1,499,144参数、零XYZ268、冻结骨干 |
| 时间轴与物理上限 | 从策略0步开始、稳定化5、每条最多300个策略动作、总109,800步 |
| 设备/资源 | GPU0/cuda:0/EGL0、FP32禁TF32/AMP、确定性单线程；7,200秒、RSS/CUDA各8GiB |
| 原继续门 | B′分别对A/C′净增≥6/120，三seed均不退化且至少2/3严格胜出，单probe净增≥−3/60 |
| 新输出 | `results/libero-v3-outer200-eval-20261127-v1/` |
| 封存 | probe query、validation2/6、held-out5/8/9、qualification/reserved/final继续拒止 |

真实执行需下一条用户明确指令，届时重新检查GPU0 UUID、无活跃计算进程、显存≤512MiB和利用率≤5%。本次授权仅建立绑定，没有启动环境或GPU计算，也没有提前检查并承诺未来设备空闲。

## 实现与验证证据

新增独立`libero_v3_outer200_evaluation.py`、`run_libero_v3_outer200_eval.py`、`audit_libero_v3_outer200_eval.py`、`execute_libero_v3_outer200_eval.py`。复用原逐条归档/fsync/索引/305步预留、原生调用Guard和独立审计；执行核心、审计核心、预算/载荷类的AST保持与已验证旧实现相同，独立继续门算式不变，仅将队列和返回标签绑定到outer200。监督入口明确使用已修复/proc竞态的watchdog_v2，不再调用旧监督器。历史代码、科学冻结、模型及全部结果不变。

本轮持久化人造流程用7参数空白模型、2×2图像与模拟初态/适配器，由CPU主进程PID87477完成全部360条、109,800次模拟原生调用（108,000策略动作、1,800稳定化调用），保存360份NPZ并逐条fsync。新CPU审计PID87632对全部归档、18个人造模型、每帧摘要与账本完成8,481项核对；主判据和独立公式均拒止继续门，后续分区保持封存。真实研究载荷读取与SHA、真实训练/环境调用均0；这些模拟条目不是LIBERO成绩。

192项不同适用用例通过：75项全流/定向与监督器用例、116项适用科学协议回归，加1项训练完成阶段的一致性用例。最终9项元数据/白名单复验中8项是重复检查，不重复计入192。覆盖完整身份、旧seed/模型/其他初态拒止、原门精确边界（净+6和单probe−3）、1像素reset差即停、禁止覆盖、预算准入和审计篡改拒止。环境、编译及差异检查通过，未跑全量pytest。

科学回归初次运行有1项历史阶段条件失败：原科学冻结用例`test_only_declared_outer_budget_namespace_and_telemetry_change`最后要求训练输出目录不存在，但原中止目录和本次完成产物必须保留。旧用例、旧目录、原SHA均未修改；[初次失败日志](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/tests-related-initial.log)保留。其余116项通过；随后明确排除这一训练前阶段条件，116项适用回归通过，并新增当前训练完成阶段用例核对方法、配置、训练谱系及评估包络。不能把本次写成原117项全部重验通过。

绑定只纳入封存验证白名单，排除控制台与动态progress。原1,155项训练依赖与1,128项科学闭包保持，新增评估定义、lineage、契约、授权、执行文件与测试均入绑定；18模型与两个初态银行的声明SHA在未来合法准入后才核对。无成败统计、继续门判定、SPT接受、Knowledge更新或Module注册，历史三组seed结果不混入本轮。

证据：[新进程绑定复验](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/binding-prepared.json)、[人造独立审计](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/human/audit.json)、[全流75项](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/full-flow-tests.log)、[最终元数据复验](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/tests.log)、[适用科学回归](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/tests-related.log)、[AST核对](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/core-equivalence.json)、[机器证据](evidence/libero-v3-outer200-evaluation-preparation-2026-11-27.json)、[最终完整性](../logs/libero-v3-outer200-evaluation-preparation-20261127-v1/final-integrity.json)。

未来获授权后的入口：`python -m experiments.execute_libero_v3_outer200_eval --run-stage --binding configs/libero-v3-outer200-eval-binding_v1.json --log <新持久日志目录>`。监督驱动在真实360条后自动调用新CPU审计；无论过门与否，报告后停止，不自动扩预算或解封后续分区。
