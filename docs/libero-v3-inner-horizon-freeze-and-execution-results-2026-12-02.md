# LIBERO K1/K5 白名单冻结与训练执行准备结果

科学冻结及训练绑定完成，尚未启动研究训练。新种子2026120101/02/03，四臂A/B1/Ours-K5/C′，方法、数据屏障和预算见[执行契约](libero-v3-inner-horizon-execution-contract-2026-12-02.md)。

- 科学依赖 **123项**，训练依赖 **142项**；两份显式文件白名单隔离并行新增文件。已列依赖变化仍拒止，不进行全仓自动补哈希。
- **145项定向与相关回归测试通过**，未运行全仓pytest。包括K1/K5解析计算、真实空白v3容量/初始化、HDF成员与t0拒止、9端点屏障、底层存储隔离、GPU忙/映射拒止、监督器和持久化全链。
- 新CPU进程完成 **764,830项核对**。人造流程实际执行3,600次source Adam、48,000次source梯度、28,800次临时SGD、14,400次恒等拉回、12,000次目标Adam；保存18/24份人造末端检查点，校验31,200个更新事件和3,600条遥测。
- 人造网络为 **1387个可训练参数**，不冒充1,499,144参数研究训练。480条结果仅为模拟布尔值，继续门拒止；真实物理步0。

## 修正与保留

第一次科学定稿被旧持久化助手“仅progress.json可替换”的限制拒止。旧助手原样保留，新增路径只允许把已记录SHA的未冻结定义原子定稿；原定义已另存`configs/libero-v3-inner-horizon-preparation-definition_v1.json`，SHA仍为`a8f084eb876778310c3b5f97af05d0dddbfcf4d21779c10c0e64e174f6e24aae`。12月1日准备证据记录原阶段，不回填其旧SHA。

第一次人造持久化测试沿用1,800秒夹具上限，观察到磁盘逐更新fsync成本后主动停止，保留所有计数、检查点及失败日志；没有声称完成，也未复用部分检查点。新目录完整验证采用本轮事前科学上限9,000秒。此修正只涉及人造测试夹具，不增加研究更新或物理预算。详见日志中的`synthetic-budget-adjustment.json`。

## 准入与下一阶段

研究HDF5、公共权重、真实缓存、初态、旧检查点或轨迹内容及SHA读取均0。CPU环境检查、编译和差异检查通过；本轮未进行真实GPU准入检查或训练。训练与缓存上限9,000秒，CPU审计另计最多1,800秒，不把空白纯头计时当整轮墙钟。

[科学封存](../configs/libero-v3-inner-horizon-scientific-freeze_v1.json)、[训练绑定](../configs/libero-v3-inner-horizon-train-binding_v1.json)已可只读核验。后续明确启动指令下，先检查绑定GPU0空闲与UUID，再执行一次真实训练并立即独立CPU审计；无自动重试。本阶段没有评估绑定。24个目标last500审计通过后，才准备四臂480条闭环的独立绑定，不沿用旧三臂360条配置。

固定v3/目标500/稳定化5/原7D MSE及原继续门保持。validation/held-out、qualification/reserved/final继续封存，不更新活动SPT、Knowledge或Module。

机器摘要见[准备证据](evidence/libero-v3-inner-horizon-execution-preparation-2026-12-02.json)。持久日志目录：`logs/libero-v3-inner-horizon-execution-20261202-v1/`。
