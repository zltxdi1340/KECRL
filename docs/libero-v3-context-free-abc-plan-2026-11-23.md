# v3 A/B′/C′：去上下文同构消融科学方案（2026-11-23）

本轮先完成科学冻结与零研究载荷合成验证。后续须另建兼容新参数路由的执行Guard、独立审计和绑定，方可训练与闭环；科学冻结文件本身不提供数据访问或运行入口。

## 科学问题与边界

沿[task1只读诊断](libero-v3-task1-initialization-diagnostic-results-2026-11-23.md)，检验固定v3后端上常量生成器`G_omega(z)=omega`是否比原上下文残差参数化更适合跨source实例初始化。该诊断只反对“退化seed整体support误差更高”的简单解释，没有证明上下文过拟合、随机OOD偏置或全部关键片段都已充分拟合。本消融不得预设这些机制已经成立。

[PROJECT_BIBLE](../PROJECT_BIBLE.md)第4.3节允许共享Policy初始化先验，第9.2节主方法仍是上下文FOMAML。本轮把常量生成器作为显式版本化消融，不改变Skill Family语义、静态v3模板或理论主方法，不接受活动SPT/Knowledge/Module。

## 三臂与逐字节配对

| 臂 | source阶段 | 目标SPI |
|---|---|---|
| A_original | 固定原v3初始化，0跨任务更新 | 500步Adam |
| B_fomaml_context_free（B′） | 同一纯共享Policy初始化；support一步SGD后query一阶梯度直接回到omega | 500步Adam |
| C_pooled_bc_context_free（C′） | 同一纯共享Policy初始化；未适应的support/query BC梯度均值 | 500步Adam |

三臂共享同一冻结ResNet18、共享3A/1408宽读出、268维内部零XYZ、frame MLP、七维动作头；source生成器和target Policy可训练参数均为**1,499,144**，不创建19,789参数的context层。SPI保留11维公开语义context元数据，生成器完全不读取它；task_id只作准入验证，不控制权重。

“逐字节同构”分两层：三臂参数名/shape/dtype与容量完全一致；同seed跨任务训练前的完整权重及冻结buffer字节相同，且A与旧版A的Policy初始化相同。B′/C′学习后权重数值允许不同，三个target适应初值不能错误地要求相等。独立SPI实例深拷贝参数，适应不得反向修改source初始化或其他SPI。

## 固定source与目标预算

task0/1两折，各折source为其余四个source任务（全集0/1/3/4/7）。seed仍为2026112301/02/03，同seed两学习臂source minibatch索引一致，三臂目标minibatch索引一致，使用旧确定性采样公式与升序task/support/query顺序。

**600次外循环是合计，不是C′单独600次。** 两折×三个seed×B′/C′×各50次=600，其中B′300、C′300。外层Adam 3e-4，B′support一步SGD 1e-3，源梯度剪裁范数1。C′仍对四个任务等权，每任务support/query各1/2；不改为跨所有有效帧重新加权的目标。

| 项目 | 计划预算 |
|---|---:|
| source优化器更新 | 600（300+300） |
| source数据梯度调用 | 4,800 |
| B′临时Policy SGD | 1,200 |
| 常量生成器一阶身份拉回向量 | 2,400；无额外autograd调用 |
| 生成器VJP | **0**（原版为2,400） |
| target Policy / 适应更新 | 18 / 9,000 |
| source last50 / target last500 | 12 / 18；不选checkpoint |
| probe query读/前向 | **0 / 0** |
| source角色缓存 | 18次上限，每角色≤1024窗口 |

数据梯度只路由到非骨干可训练参数，`create_graph=False`、`allow_unused=False`。B′使用适应后query梯度，不乘二阶Hessian因子；C′不做support SGD。所有外循环完成后，才开放该折probe support。probe query在整个训练和评估期间永久拒止，即使9个目标模型全部适应完成也不开放。另一折可将该任务作为其他source任务使用其query作为训练反馈，分折状态不可污染。

target继续严格500更新、Adam 3e-4、batch8/seq10/stride10、uniform masked七维MSE，`obs[t-1]→action[t]`且t≥1。仅读各自source meta_support demos0..29及非probe source meta_query demos30..49；所有私有状态、资格/保留/最终分区继续封存。

## 360条完整闭环与原继续门

2探针×3seed×3臂×20个source开发初态0..19，共360条，A同批重训/重评，不把旧A或旧C的结果作为新臂结果。每条从策略时间0开始，稳定化5步、最多300次动作，总物理步上限109,800；评估无HDF5读取/梯度/参数更新。双RGB与公开状态reset继续严格零误差。

两个探针与初态已被先前研究使用，候选是在已知结果后提出；该队列是source内部开发消融，不是未见任务的独立确认集。旧C的70/120仅是历史上下文版本结果，不是新门槛或C′成绩。

B′对本轮新A及新C′须分别净增≥6/120、三个seed汇总均不退化且至少2/3 seed严格胜出、每个probe净增≥−3/60。严格使用完整360身份和布尔成败，缺失/重复/非法谱系不能判门。即使过门也不自动解锁validation task2/6、held-out task5/8/9或资格分区。

## 执行层要求与当前验证

未来训练/评估保持GPU0、FP32、禁TF32、确定性/单线程和原空闲门。须新建执行绑定和真实source准入，不能直接调用旧19,789参数G/VJP路由Guard。主流程与新CPU进程审计分别核对目标18×500、source600/4800/1200、VJP0、冻结权重、同批初始化及分折访问账本。

复用已验证恢复机制的持久化原则：新输出/声明排他创建；source/target最终检查点及更新准入/完成账本明确落盘；episode先持久化305步预留上界，NPZ内容与目录fsync后再fsync索引和完成账本。预留不冒充实耗，异常保留现场且不自动重试，恢复必须另建版本化绑定。科学阶段不实现或假装已通过完整真实执行层。

本轮合成测试包括：真实空白v3三seed三臂同构与A字节复现，常量生成器不读取context，解析一阶元梯度与冻结隔离，完整人造两折600次source/9,000次target更新，360条人造布尔结果及继续门拒止，probe query全程零调用。所有研究HDF5/NPZ/checkpoint及其SHA和研究结果文件读取由测试Guard拒止；只读代码/配置/文档及父闭包声明。
