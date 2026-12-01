# v3 A/B′/C′ 去上下文同构消融：执行准备与训练绑定（2026-11-23）

**执行层、完整人造流程与独立CPU审计完成；训练绑定已建立，真实研究训练尚未启动。** 原研究示教、骨干权重、检查点、初态内容及其SHA读取均为0，物理环境步为0。三臂的性能与继续门尚无新研究结果。

沿用[科学冻结](libero-v3-context-free-abc-scientific-freeze-2026-11-23.md)的1,050项依赖，新增执行层闭包共**1,059项**，另绑定8份当前阶段验证证据。原科学文件、历史上下文v1/v2代码、绑定及产物保留原字节。

## 落地内容

四个新入口：[访问与预算Guard](../experiments/libero_v3_context_free_abc_execution.py)、[训练核心](../experiments/run_libero_v3_context_free_abc.py)、[独立CPU审计](../experiments/audit_libero_v3_context_free_abc.py)、[准备/执行驱动器](../experiments/execute_libero_v3_context_free_abc.py)。详细规则见[执行契约](libero-v3-context-free-abc-execution-contract-2026-11-23.md)。

新运行计数器以恒等拉回替代旧生成器VJP。相同seed的三臂source初始schema及完整张量SHA一致；目标初始化必须等于对应source last50的完整Policy状态，A等于固定原始初值。每折所有六份source last50完成并持久化后，才准入probe support的哈希及打开；probe query始终拒止。各目标500次适应互不反写source模板。

每次Adam前后持久化准入/完成回执，最终检查点排他写入并fsync文件及目录，异常保留现场且拒绝自动续跑。独立审计只使用公共权重和本轮30份检查点；核对采样、因果切片、完整权重、冻结状态、Adam与实际调用谱系，不重做Policy前向或数值梯度。

## 验证与持久证据

[181项定向及相关回归证据](evidence/libero-v3-context-free-abc-execution-preparation-2026-11-23.json)：新增执行测试57项、去上下文科学回归72项、共享Guard回归52项。空白完整v3验证了真实1,499,144参数路由；完整主流程使用小型空白网络和人造HDF5，实际完成：

| 持久化人造主流程 | 核对结果 |
|---|---:|
| source Adam（B′300+C′300） | 600 |
| source数据梯度 / 临时SGD / 恒等拉回 | 4,800 / 1,200 / 2,400 |
| target Adam / backward | 9,000 / 9,000 |
| source / target最终检查点 | 12 / 18 |
| 独立核验的完整目标初始化 | 18 |
| 冻结状态签名检查 | 6,052 |
| 独立CPU审计断言 | 7,885项通过 |
| probe query前向 / 初态读取 / 物理步 | 0 / 0 / 0 |

持久主进程PID为226525，独立CPU审计PID为236773。核心账本耗时728.730秒；这是带逐更新fsync的人造验证成本，不能当作GPU真实训练耗时估计。360条人造布尔结果验证了未达继续门时的拒止，仅是身份/门控测试，未运行360条环境轨迹。汇总复测在另一CPU测试进程重审同一批30份产物，没有重复这批适应。

可复核的持久证据在[验证摘要](../logs/libero-v3-context-free-abc-execution-20261123-v1/verification.json)、[人造审计](../logs/libero-v3-context-free-abc-execution-20261123-v1/human/audit.json)、[最终129项复测日志](../logs/libero-v3-context-free-abc-execution-20261123-v1/tests-final-durable.log)及[52项共享Guard日志](../logs/libero-v3-context-free-abc-execution-20261123-v1/tests-shared-guards.log)。编译、环境检查通过；未跑全量pytest或GPU研究训练。

## 修正记录

初轮7项测试断言写错：6项把硬预算超限预期为ValueError，实际契约抛RuntimeError；1项误以为非progress证据可以覆盖。断言已修正并重验，未放宽Guard，初始失败日志保留。

首轮完整人造训练和审计通过后，其pytest临时目录在后续测试后消失，判断为临时目录保留清理；没有系统级删除事件审计。该批临时产物未用于绑定。随后在`logs/.../human/`完整重跑600+9,000更新及新CPU审计；[事件记录](../logs/libero-v3-context-free-abc-execution-20261123-v1/synthetic-storage-incident.json)和两轮日志保留。绑定入口现仅接受持久人造凭证，每次preflight还重验主结果/审计JSON的SHA；缺失即拒止。此事只涉及新造测试数据，原研究产物未受影响，也没有真实训练重试。

## 绑定与下一步

训练绑定：[libero-v3-context-free-abc-train-binding_v1.json](../configs/libero-v3-context-free-abc-train-binding_v1.json)。对应[机器执行契约](../configs/libero-v3-context-free-abc-execution-contract_v1.json)和[本阶段授权声明](../configs/libero-v3-context-free-abc-train-authorization_v1.json)明确限定本轮为准备；训练绑定SHA为`fd411997b5b2427cdb334b0eacca76b78aecb5e85bf08b87f18ed54f7ba0da66`。

本轮没有创建研究训练输出或研究检查点目录，也没有生成评估绑定。下一步收到真实训练启动指令后，先按绑定核验GPU0空闲、UUID、FP32/禁TF32、确定性及单线程，再运行两折source训练、18×500目标适应和独立CPU训练审计。360条闭环仍须后续另绑；validation/held-out/资格分区继续封存。

v3静态模板、500更新、稳定化5、七维masked MSE及原继续门全部保持，不更新活动SPT/Knowledge，不注册Module。本准备阶段不提供迁移成功或上下文机制优劣结论。
