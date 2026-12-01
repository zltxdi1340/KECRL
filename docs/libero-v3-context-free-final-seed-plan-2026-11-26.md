# v3 A/B′/C′最后追加seed组：探索性v2协议（2026-11-26）

用户在看到[第二组未过门结果](libero-v3-context-free-replication-evaluation-results-2026-11-26.md)后明确要求“再补最后一组种子，新seed”，并要求继续。本指令授权本组独立冻结、训练、审计、评估及报告，覆盖旧v1“不得自动加组”的限制；旧协议、停止决定和两组结果原字节保留。本组是**已知失败后追加的探索性实验**，不是事前独立确认，也不把一次新过门改写为此前稳定复现。

## 新seed与固定科学配置

本组新seed事前固定为**2026112604、2026112605、2026112606**，按日期后续序号04/05/06确定，不预筛模型或成绩。只运行这一组；完成后不自动抽取第四组。研究结果只按本组完整360条报告，前两组按原身份并排保留，不混入主判据或挑选有利seed。

算法、数据、模型、优化器、采样公式、预算与原继续门沿[原科学方案](libero-v3-context-free-abc-plan-2026-11-23.md)、[固定配置复核](libero-v3-context-free-replication-plan-2026-11-26.md)保持：A固定初值；B′纯共享FOMAML；C′纯共享pooled BC。固定共享3A/1408宽v3、1,499,144可训练参数、268维内部零XYZ、冻结公共ResNet18、单帧单步七维动作、现uniform masked七维MSE、batch8/seq10/stride10；不改500更新、稳定化5步或引入私有坐标。去上下文仍是消融，不替换PROJECT_BIBLE第9.2节主方法。

source任务仍为0/1/3/4/7，probe为task0与task1。每折先用其余四任务的meta_support demos0..29与meta_query demos30..49完成六个B′/C′source各50次Adam，随后才开放probe support、完成九个目标Policy各500次Adam。probe query整折切片和前向拒止；另一折合法使用该任务query作source训练反馈不算本折独立评价。两折状态隔离，不能用旧模型或旧A/C′成绩代替本组对照。

| 本组计划预算 | 固定数/上限 |
|---|---:|
| source Adam更新 | 600，B′/C′各300 |
| source数据梯度 / 临时SGD / 恒等拉回 / VJP | 4,800 / 1,200 / 2,400 / 0 |
| target适应 / source last50 / target last500 | 18×500=9,000 / 12 / 18 |
| source角色缓存 / 每角色窗口 | ≤18 / ≤1,024 |
| HDF5 open / slice / source容器SHA | ≤36 / ≤92,160 / ≤10 |
| 公共权重SHA / load | 各≤1 |
| Policy训练前向 / probe query前向 | 13,800 / 0 |
| 完整闭环 | 2 probe×3 seed×3臂×20 source初态=360 |
| 策略动作 / 稳定化 / 原生环境步 | ≤108,000 / 1,800 / ≤109,800 |

其余逻辑坐标、缓存和资源上限逐字段继承，不以本表省略项放宽预算。source外层Adam 3e-4、B′内层SGD 1e-3，四任务等权，C′support/query等权；目标Adam 3e-4，固定betas/eps、无weight decay、剪裁范数1。无参数/起点扫描，不选择checkpoint。

初始化、source及target采样实际使用本组新seed；source RNG为`seed+probe*100000+1000003`，target为`seed+probe*10000+777`。同seed三臂跨source前完整权重一致，B′/C′source批次共享，三臂target批次共享，参数存储与SPI适应隔离。协议兼容槽位仅用于元数据规则，不用于模型或采样；旧模块全局变量不修改。

## v2绑定、访问与设备

本版本新增协议、训练与评估入口及各自执行绑定，不更改v1配置/SHA或移除依赖。科学阶段只读代码/配置/文档及谱系声明，禁止研究载荷及其SHA；训练绑定在合成证据通过后才建立。训练只准入原source公开五字段与冻结公共权重、新模型写入，初态、物理环境、validation task2/6、held-out task5/8/9和资格/保留/最终分区全程拒止。

GPU0/cuda:0、FP32、禁TF32/AMP、确定性算法及Torch/interop/BLAS/OMP单线程保持。启动时核对UUID、无活跃计算进程、显存≤512MiB、利用率≤5%；不满足则不启动，不抢占或自动换GPU。训练/缓存墙钟≤3,600秒，评估≤7,200秒，RSS和CUDA各≤8GiB、缓存≤7GiB；CPU独立审计隐藏CUDA。

新输出为`results/libero-v3-context-free-replication-20261126-v2/`、`checkpoints/libero-v3-context-free-replication-20261126-v2/`；评估另用`results/libero-v3-context-free-replication-eval-20261126-v2/`。文件排他创建，更新准入/完成账本、检查点与目录fsync、逐条归档及索引持久化保持；异常保留现场，不覆盖、不自动重试。技术中止不是科学失败，恢复须另建版本化绑定。

## 分阶段独立审计

先运行人造源/目标流程及新CPU审计，确认600 source/9,000 target更新、30份检查点、恒等初始化、冻结路由、同批次、预算与分区拒止；真实CLI无tiny/reuse开关。真实训练完成后立即用新CPU进程核对30份检查点的SHA、完整权重/冻结签名、Adam、采样、18份目标初始化和实际账本。A的6份初值对齐固定新seed初值，B′/C′12份对齐对应源last50；审计不读取HDF5/初态或执行Policy前向/梯度/更新/环境步，不声称重算了数值元梯度。

训练审计通过后才从新训练JSON引用18个last500并建立评估绑定，准备期间不打开模型或初态二进制。评估只允许这18个新目标、task0/1两个原source初态银行的0..19行及本次360份新NPZ，拒止HDF5、公共权重重读、source last50、旧模型/旧NPZ和其他分区。安全选择性读取器仅数值解码40行；容器全字节SHA不等于解码其余行。状态向量只用于授权reset，不作Policy私有输入。

评估GPU0/EGL0、环境seed20261022、每条5次零动作和最多300次Policy动作保持。每条reset前持久化305步预留，三臂同probe/seed/initial的双RGB及公开关节/夹爪摘要严格零差异；不符立即停，不放宽RGB门。归档含每帧公开四项观察、动作、奖励和终止标志，NPZ/目录fsync后才写索引与完成账本。没有额外render、参数更新或私有物体位置/接触查询，环境原生成功判据照常返回布尔。

独立CPU评估审计复核全部360份NPZ SHA/schema/逐帧摘要/终止、reset配对、完整身份/去重/顺序、预留实耗及18个模型签名，独立按本组新seed计算原门。不读取初态/HDF5，不做Policy前向、梯度、优化器或环境重放。

## 结果解释与最后停止规则

原数值门仅用于本组同口径比较：B′对本组新A/C′均净增≥6/120，三个seed均不退化且至少2/3严格胜出，各probe净增≥−3/60；完整360身份和独立审计前不判门，不按中间成败早停或补seed。

无论本组过门与否，报告将标记“已知结果后追加、探索性”；不隐去两组失败、不事后合并/剔除seed来获得确认性结论。审计和报告完成即停止，不再自动加组、调参、解封validation/held-out/资格，不接受活动SPT、更新Knowledge或注册Module。若继续研究，应由用户另立新问题；本授权不含未来无限追加。
