# v3 PickPlace source A/B/C：执行契约（2026-11-23）

本执行层实现[已冻结科学协议](libero-v3-source-abc-scientific-protocol-2026-11-23.md)，不改动原科学配置、1,010项科学依赖或历史产物。当前仅完成人造验证与训练执行绑定准备；不读取研究HDF5、公共权重、初态内容或其SHA，不启动真实训练/闭环。人造结果不能作为技能演化证据。

## 两阶段与读取顺序

训练入口为 `experiments.run_libero_v3_source_abc --stage train`。先验证科学与执行闭包，再检查GPU0 UUID、空闲条件、FP32、确定性算法、关闭TF32/AMP及单线程。仅此后允许一次公共ResNet18权重SHA/加载。每折独立构建缓存，不跨折复用数值输入。

probe0外循环仅task1/3/4/7，probe1仅task0/3/4/7。每折三个seed的全部B/C生成器完成50次更新前，目标probe的文件SHA、HDF5打开、切片及缓存均拒止。完成后才开放probe的meta_support demos0..29用于三臂各500步适应；该折全部9个适应完成后，才开放probe的meta_query demos30..49，做last500单次描述性读出，不更新、不选择检查点。另折中作为source的任务读取，不计作本折probe授权。

访问采用当前文件/当前角色/当前五字段/预定切片顺序白名单，只允许两路RGB、joint_states、gripper_states及actions。t≥1，输入是obs[t−1]、标签action[t]，seq10/stride10；HDF5属性、`ee_states`、原生物体坐标、`read_direct`和整数组旁路均拒止。HDF5成员及切片Guard与Python文件访问Guard共同工作；这是可审查的研究访问契约，不是操作系统安全沙箱。

## 实际调用计账

| 项目 | 全部两折上限/固定数 |
|---|---:|
| B/C外循环Adam | 600 |
| support/query数据梯度 | 4,800 |
| 生成器VJP | 2,400 |
| B临时Policy单步SGD | 1,200 |
| 目标适应Adam / backward | 各9,000 |
| 最终检查点 | source last50共12；target last500共18 |
| 缓存 | 20角色，每角色≤1,024窗口；HDF5打开≤40，切片≤102,400 |
| 闭环 | 360条；1,800稳定化零动作；≤108,000策略动作；≤109,800原生步 |

Guard在执行前入账，成功后完成计数。直接监测实际 `autograd.grad`、VJP输入身份、临时SGD参数写入、Adam参数身份及`.backward`，而非仅汇总循环声明。VJP严格一阶、无未用参数、临时参数与生成器路由分开。梯度坐标预算分别按Policy 1,499,144与生成器1,518,933计账。训练缓存只经冻结编码器，无RGB训练额外编码；三臂引用同一个probe缓存并独立重现完全相同的500个batch索引。

冻结骨干、BN与其他非训练缓冲量在缓存、每个source临时Policy、每次外循环前后及目标适应前后进行完整张量签名校验。内部零XYZ输入对应的融合层三列初值可非零，但训练后必须保持初值，Adam一二阶动量严格为零。适应不改变生成器或其他目标Policy的状态。

目标初始化统一在CPU计算 `G_ω(z_probe)`，然后将完整Policy复制至GPU0，才创建适应优化器并执行首次前向；source更新仍在GPU0。这样可由CPU审计精确复现生成器到目标的初始张量哈希，避免CPU/CUDA线性归约顺序的ULP差异被误判为篡改；不增加梯度、更新或训练前向。source未出现的上下文列及其Adam动量也必须严格保持零。

缓存总字节≤7GiB、RSS≤8GiB、CUDA allocated≤8GiB；训练与缓存≤3,600秒、闭环≤7,200秒。驱动器另监测进程树RSS与总墙钟。占用、协议错误、数值异常或超额立即停止，保留失败日志/账本；不自动重试，不将部分运行记作完整结果。

真实入口在首次载荷SHA/读取前，以独占创建方式保存阶段启动标记。即使之后在正式训练目录创建前中止，该绑定也不能再次启动；需保留现场并另行版本化恢复方案。仅空闲GPU检查之前的失败不消耗研究载荷预算。

## 独立审计与闭环绑定

训练独立审计是新CPU进程，0 HDF5/初态读取、0前向/梯度/更新；最多读取12+18个新检查点及一次已准入公共权重。独立重建source窗口与双重边界、五字段切片、批次索引和操作账本，重建各臂初始化，检查所有冻结张量、生成器到目标初始化、Adam步数/路由/动量。它不重跑真实梯度，数值元梯度正确性由已冻结适配层测试承担，不声称独立复现训练轨迹。

仅真实训练及其独立审计完成后，才能另建eval绑定，引用真实training/audit/completion及18个last500。评估只读取probe0/1的source_initial_0_19，各20行；原始容器SHA和头部检查是字节核验，其他行不做数值解码。没有教师前缀，稳定化5步后从策略时间0起，每条≤300步。相同probe/seed/initial的三臂reset双相机与公开状态严格零误差，分岔后的轨迹不要求彼此相同。

每条新归档含四公开观察、实际动作、奖励、terminated/truncated及最后端点；另有逐条JSONL与SHA。独立评估CPU进程不加载原初态、不运行环境/模型，重算360条归档摘要、端点、预算与配对继续门。B对A及C均须净增≥6/120、逐seed不退化且至少2/3 seed严格胜出、单probe退化≤3/60。即便通过，也只允许提出下一阶段协议；validation task2/6、held-out task5/8/9和qualification/reserved/final不会自动解封。

## 准备与后续命令

`execute_libero_v3_source_abc --prepare-binding --stage train --validation <本轮验证路径列表JSON>`仅哈希代码、定义与本轮合成/环境证据；source及公共权重SHA仅以原清单声明写入，不读取载荷。训练绑定不等同于本轮已经训练。

后续明确启动训练时，使用 `scripts/with_storage.sh <python> -m experiments.execute_libero_v3_source_abc --run-stage --stage train --validation <同一列表> --log <新的持久日志目录>`。训练独立完成后，先为eval另行准备绑定，再以相同驱动器显式启动eval。所有命令在 `/data/zl202621/KECRL` 运行。CPU独立审计由驱动器自动启动；无validation/held-out执行入口。
