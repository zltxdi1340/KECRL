# v3 A/B′/C′：去上下文同构消融科学冻结（2026-11-23）

**科学冻结及合成验证完成：三臂source生成器和target Policy均1,499,144个可训练参数，context参数和生成器VJP均0；140项定向与相关回归测试通过。研究数据/模型/初态及其SHA未打开，真实训练与物理步均0。** 本记录不构成消融结果。

## 固定定义与预算

完整[科学方案](libero-v3-context-free-abc-plan-2026-11-23.md)和[配置](../configs/libero-v3-context-free-abc-science_v1.json)定义：A固定v3初始化，B′纯共享FOMAML，C′纯共享联合BC；都使用同一v3/共享3A1408读出/268维内部零XYZ和500步目标Adam、原uniform masked七维MSE。SPI语义元数据保留，`G_omega(z)=omega`不读取context值。

600次source外循环是合计：2折×3seed×2学习臂×50，B′300、C′300；数据梯度4,800，临时SGD1,200，身份拉回向量2,400，额外VJP0；目标18×500=9,000。没有把C′单独扩成600，也没有沿用含19,789 context参数的旧预算。

source集合0/1/3/4/7；task0/1各留一，probe support须等该折六个B′/C′生成器全部完成50步后才准入，probe query整个训练和评估阶段都拒止。其他四个source可用meta_query作训练反馈，折间隔离。新3臂各重新适应并评估，不混用旧C的70/120。

未来2探针×3seed×3臂×20初态=360条完整闭环，稳定化5、策略动作≤300、总物理≤109,800。原继续门逐项保持：B′对本轮新A/C′均净增≥6/120、三seed汇总不退化且至少2/3严格胜出、各probe净增≥−3/60。通过也不自动解封validation/held-out/资格。

## 合成验证的实际证据

- 三个seed的真实空白v3：三臂参数名、shape、dtype一致，同seed完整初始权重/buffer字节一致，参数存储不共享；A的Policy初始化与旧A字节相同。未加载实际公共预训练权重或研究checkpoint。
- 生成器忽略被刻意设置为不可读取的context；不同合法SPI实例得到相同共享初始化，单实例适应不污染其他实例或source模板；封存任务在复制Policy前拒止。
- 人造标量任务解析核对B′的一阶query梯度，区分完整二阶MAML的因子；C′核对未适应support/query均值。真实空白v3的B′/C′各一次source更新验证可训练路由和冻结骨干隔离。
- 人造两折实际完成600次source Adam、4,800次数据梯度、1,200次临时SGD、2,400次身份拉回和9,000次target更新；A的source权重不变，probe query loader实际调用0，360条人造布尔结果拒止继续门。
- 缺失/重复/错误类型、原净增阈值边界、旧版回归和后续分区拒止均覆盖。72项新测试加68项旧相关回归，共140项通过；最终19.98秒。环境/语法/差异检查通过，未跑全量pytest。

人造更新与空白网络验证不记作真实LIBERO训练或研究结果。测试Guard拒止原始HDF5、NPZ、模型、初态、研究结果文件及其SHA，只读代码/配置/文档定义。

## 冻结与后续执行

[科学冻结绑定](../configs/libero-v3-context-free-abc-scientific-freeze_v1.json)锁定1,050项依赖，完整包含原1,042项定义闭包；旧代码、静态模板、科学/执行绑定和产物保持原字节。父绑定只作代码/配置谱系声明，未调用历史研究载荷preflight。

- science SHA：`a00e7ff4dbb11a6b3373cfcc1445198d3a7f65db027e8754338f2094f30f380a`。
- scientific freeze SHA：`6171e937961b4266c55b7e0acf6d767c6da9202d11a1276c8e2b95e744f6f3d6`。
- [机器证据摘要](evidence/libero-v3-context-free-abc-scientific-freeze-2026-11-23.json)、[完整验证清单](../logs/libero-v3-context-free-abc-freeze-20261123-v1/verification.json)、[人造双折计数](../logs/libero-v3-context-free-abc-freeze-20261123-v1/human-flow.json)。
- [常量SPT适配](../src/skills/libero_pick_place_spt_context_free_v3.py)、[直接一阶更新](../src/algorithms/libero_bc_fomaml_context_free_v3.py)、[协议与拒止门](../experiments/libero_v3_context_free_abc_protocol.py)、[测试](../tests/test_libero_v3_context_free_abc.py)。

下一阶段应适配实际访问/计算/预算Guard及新CPU独立审计，完成真实执行层的人造流程、代码绑定和设备准入后再训练。旧执行器按含G/VJP计账，不能直接用本科学配置启动。更新/episode的持久化账本、最终检查点排他写入、reset零误差和版本化恢复规则均已事前锁定，尚未冒充本阶段完成真实执行层验证。

候选基于已知source开发结果提出；不能预认已证实上下文过拟合或未见任务泛化。本轮未接受活动SPT、未更新Knowledge、未注册Module，理论主方法与现有v3模板保持。
