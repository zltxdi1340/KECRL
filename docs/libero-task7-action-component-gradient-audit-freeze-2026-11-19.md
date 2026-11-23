# task7 分维误差与梯度审计：科学冻结记录（2026-11-19）

**已科学冻结，未绑定执行，未运行真实审计。** 先完成[六轮复盘](libero-task7-six-round-review-2026-11-19.md)，再冻结[范围、公式、预算、零值与决策规则](libero-task7-action-component-gradient-audit-plan-2026-11-19.md)。当前参考仍为 v3 共享3A 的11/22；它不是合格 Module 或端到端正式结果。

- 科学配置：[action-component-gradient-audit_v1](../configs/libero-task7-action-component-gradient-audit_v1.json)。SHA256：`f849d1e73983356742b097e7d4cf3f97a60c02a4ea4c1cc415e726861638b567`。
- 冻结绑定：[freeze-binding_v1](../configs/libero-task7-action-component-gradient-audit-freeze-binding_v1.json)。SHA256：`db50978a9a0ee527c641e4907d7647151ca27de27f091d3e947bdddb92842b09`。状态 `scientific_frozen_execution_not_bound`，1,042项代码/元数据依赖已逐项校验，继承v6与v3已审计执行父链。
- 实现：[纯张量诊断](../src/algorithms/libero_action_component_audit.py)、[元数据冻结协议](../experiments/libero_task7_action_component_audit_protocol.py)、[合成测试](../tests/test_libero_action_component_audit.py)。没有真实研究审计执行入口。

158项定向测试通过（新增74、v3模块24、v3协议55、BC基础5），3.16秒；环境检查通过。测试覆盖独立NumPy解析梯度与Torch功能式梯度对照、批求和与全范围分母、时间mask边界、零向量/覆盖不足、精确阈值、两个共享块与三seed判据，以及空白v3网络的参数形状、冻结骨干、状态不变与不创建optimizer。未跑全量pytest、GPU或真实环境。

首次人造测试为73通过/1失败：长度L=3、时间t=2的后半程样例预期误写为排除；依据固定`2*t>=L`改正测试预期后通过。保留初始日志，未修改原研究方案或产物。

未来主审计锁定三个v3 last500、原432窗口/4,188有效行；late_half按有效行原时间索引定义，共2,103行。平移/旋转/夹爪梯度统一用7N分母，readout/fusion两共享块分别测量。预算162次特征前向、972次功能式梯度查询、1,071,719,424返回坐标；optimizer/更新/物理步均0。启用init0、增加探针或改阈值需另行版本化。

**输入限制已写入配置。** v3仅记录内存特征缓存哈希，已查输出和缓存位置未发现持久化审计输入包。checkpoint本轮只查存在/大小，未重读或SHA。缺包必须拒绝执行，不准静默读HDF5。一次性重建只列为尚未授权的独立准备提案；需新准备绑定、独立回执及包SHA绑定后，才能开展主审计。这是原source域的新字节读取，不能称为零读取。

本轮研究载荷读取/SHA、真实模型前向/梯度、训练更新与物理步均0。合成梯度不属于研究结果。独立审计设计只从新输出用NumPy复算代数统计，不宣称独立重跑模型或梯度。出现一致信号仅支持另立唯一v7候选；固定source未检出异常不等于排除闭环分布偏移或优化历史问题，不自动选择权重或授权改loss/训练。

证据均在持久目录 [logs/libero-task7-action-component-freeze-20261119-v1](../logs/libero-task7-action-component-freeze-20261119-v1/)：`initial.json`、`environment.log`、`synthetic-initial.log/xml`、`synthetic-final.log/xml`、`parent-integrity.json`、`validation-summary.json`、`scientific-freeze-integrity.json`。日志不入Git，但已纳入冻结校验的validation引用；最终工作区保留检查记入同目录`final-integrity.json`。

下一阶段先解决输入准备并实现访问/字段/预算/回调guard、独立审计和完整合成流程，再新绑真实执行；本阶段不补跑、不改权重、不重建旧结果。Policy500、稳定化5、现七维MSE、LIBERO继续与正式域封存保持。
