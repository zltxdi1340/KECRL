# LIBERO v3 跨 SPI 适配与科学冻结记录

2026年11月23日。**Step1完成：v3的SPT/SPI和FOMAML适配、三臂共同500适应入口、source分区门及科学协议已冻结，113项合成与相关旧实现回归通过。状态为scientific_frozen_execution_not_bound；真实source训练和360条闭环尚未开始。**

[科学协议](libero-v3-source-abc-scientific-protocol-2026-11-23.md)、[科学配置](../configs/libero-v3-source-abc-science_v1.json)、[冻结绑定](../configs/libero-v3-source-abc-scientific-freeze_v1.json)及[机器证据](evidence/libero-v3-source-abc-scientific-freeze-2026-11-23.json)共同记录参数路由、数据角色、预算、门槛和验证来源。

固定v3网络结构、原七维MSE、500适应和稳定化5；Policy可训练参数1499144，上下文动作头生成器另19789，source可训练ω合计1518933。三臂完整初始状态和容量相同，A不接收source更新，B做上下文FOMAML，C做同数据普通pooled BC；B/C源反馈后的初始化允许不同，目标适应仍走同一入口与批次规则。

新实现为[SPT/SPI v3](../src/skills/libero_pick_place_spt_v3.py)及[FOMAML/适应 v3](../src/algorithms/libero_bc_fomaml_v3.py)。旧两文件、冻结v3策略及静态模板配置均保持原字节，旧调用默认值不变，新科学配置显式选择新适配器。数据梯度排除冻结骨干，原生成器pullback保留有效梯度；冻结状态违反、参数身份漂移或未使用梯度均拒止，不用allow_unused补零。

113项由68项新增测试与45项相关旧实现回归组成，全部使用空白网络/发明输入或元数据。三个完整空白v3各实际做500次人造Adam适应（合计1500），批次、loss曲线和终态相同；冻结卷积/BN/网格/归一化buffer、零XYZ列和Adam矩保持，Policy副本与参考无污染。像素路径的内外循环冻结状态、两个任务的解析一阶梯度及生成器Jacobian方向有限差分、C的直接可微目标、角色/索引/阈值边界与执行拒止均通过。未跑全量pytest；环境、语法和差异检查单独核对。合成更新不属于研究训练预算。

科学绑定覆盖1010项代码、配置与规范定义；另保留107项历史产物原pin为未重读谱系声明。旧执行绑定未删除依赖、未改SHA或关闭检查；新科学验证不调用会读旧数值输出的历史执行preflight，也不声称重验旧实验数据。真实输入容器/公共权重pin仅沿用元数据，当前没有读取或重新哈希HDF5、checkpoint、NPZ、初态及旧数值结果载荷。

后续计划锁定新seed2026112301/02/03，task0/1两个source留一探针，18个Policy×500=9000次目标适应、360条完整闭环/最多109800物理步；另计600次source生成器Adam、1200次临时SGD、4800次数据梯度和2400次VJP。B对A/C都须净增≥6/120，每seed不退化且至少2/3严格胜出，每probe汇总退化不超过3/60。该门只用于开发继续，不接受活动SPT、不形成Module。

当前source载荷也需新执行绑定。task2/6、task5/8/9、qualification/reserved/final继续拒止；即使将来source门通过，也要新冻结和绑定validation，之后才能另行考虑held-out。下一步是实现真实缓存/源训练/500适应/360闭环的执行入口、访问与预算guard及独立审计，完整人造流程通过后再绑定研究载荷。当前真实示教/权重/初态读取、研究前向/梯度/训练更新、环境物理步均0，Knowledge/SPT活动版本和Module注册无变化。
