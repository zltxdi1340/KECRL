# task7 随机平移鲁棒性 v7：计时与科学冻结记录（2026-11-19）

**已完成合成CPU/GPU0计时、模块/协议测试和科学冻结；训练设备选物理GPU0，训练墙钟上限600秒。研究训练与44条交接评估尚未执行。** [科学方案](libero-task7-random-shift-plan-v7-2026-11-19.md)锁定唯一变量、数据边界、预算、继续门及解释限制。

- [科学配置](../configs/libero-task7-random-shift_v7.json)，SHA256 `7bf3f27f8e1b57e7df9e3cf8013752bc6136f6b27b2b1a43f2f98bfa58cd9b23`。
- [科学绑定](../configs/libero-task7-random-shift-freeze-binding_v7.json)，SHA256 `3479dc35de5640b2aca962930e57718c24c858b044b315e2253977b7c389ad06`；状态`scientific_frozen_execution_not_bound`，1,070项代码/元数据依赖校验通过。
- [合成计时配置](../configs/libero-task7-random-shift-benchmark_v7.json)与[预先绑定](../configs/libero-task7-random-shift-benchmark-binding_v7.json)覆盖1063依赖，读取研究载荷和公共权重/SHA均禁止。原科学、执行链及历史产物保持原字节。

1. 实测，不使用研究数据

空白ResNet18（weights=None）、固定人造RGB，沿用原encode_frozen预处理。CPU/GPU0各20次×80图像行=1600，合计40次/3200行；前2次非零平移同输入重复校验，后18次控制/候选各9次计时，未增加暖机前向。两设备人造输入和空白参数哈希相同，各自重复输出逐位相同、参数/buffer不变、FP32/禁TF32/禁AMP/确定性/cuDNN标志及单线程均核对。跨设备输出不要求逐位一致。

| 设备 | 原图编码均值/80行 | 平移图编码均值/80行 | 候选变换均值/80行 | 20次编码累计（含warmup） |
|---|---:|---:|---:|---:|
| cpu | 931.858ms | 881.482ms | 18.105ms | 18.158916s |
| cuda:0 | 3.838ms | 3.831ms | 0.398ms | 0.227150s |

GPU0为 `NVIDIA GeForce RTX 4090`，UUID `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，计时前占用4MiB/利用率0%；未使用GPU1。GPU PyTorch峰值allocated 243.94MiB（不等于进程全部显存）。GPU候选含传输/变换/编码均值4.460ms/80行，worst-arm total p95为4.503ms；设备由预登记p95规则选出，未使用研究loss或成败。CPU两臂均值差异只作短测描述，不宣称平移提高编码速度。
按6000次/480000图像行，纯编码外推23.005s，含变换/传输外推25.835s。**这不是完整训练耗时**：不含共享3A/控制头前反向、Adam、source读取与checkpoint写出。原先CPU37/74分钟只是旧准备账本均摊代理，本轮用直接测量替代。
墙钟公式在计时前固定为`max(600,ceil((5*6000*max_arm_p95_total+180)/60)*60)`，本轮结果锁为600s。训练RSS4GiB、GPU allocated8GiB；超过停止，不因研究表现临时扩时、换设备或改batch。训练物理GPU0；闭环保留父协议GPU1 Policy/渲染设置，两臂每阶段同设备/精度，GPU训练不宣称复现历史CPU控制权重。

2. 已锁定的配对与解释

- 两臂同原3A、1499144可训练/12675656总参数、268维零XYZ，完整初始化及500批索引按seed共享，3seed×2臂×500更新。控制pad0原图在线编码；候选pad4复制边界/整数裁剪，标签与本体状态不变。
- 每窗口两相机各独立均匀采样(dy,dx)∈[-4,4]²，各自10帧共用同一偏移。augmentation专用CPU RNG，seed+9700001，不推进minibatch/global RNG；控制不消耗增强RNG。训练后评估两臂均原图、增强调用0。
- 相同task7 meta_support demos0..29、432因果窗口/4188有效行，uniform masked七维MSE、Adam3e-4、batch8/seq10/stride10及原clip1不变；冻结ResNet18和BN，禁TF32/AMP。训练6000次encoder前向/480000行，0固定feature cache/额外parity前向。
- 同22冻结交接状态44条，上限15980物理步，稳定化5/总时间轴≤300；相对**本轮新控制**净增≥4/22且各seed不退化。15/22仅是控制11时的例子，通过后才允许另绑120条完整source开发评估（36600步cap）。
- 科学问题限定为保持动作标签的视觉平移鲁棒性；不合成反向动作、不称DAgger，不把像素平移当作物体相对位移，也不声称已经证明OOD/缺失纠偏标签是根因。

3. 验证、证据与后续

49项定向测试通过（1.96秒），涵盖NumPy独立复制边界/整数裁剪、零偏移精确等价、相机独立与时间一致、int64极值/NaN/形状拒止、标签/随机数隔离、三seed完整空白初始化和参数量、预算、相对继续门及冻结变更拒止。环境检查通过。未跑全量pytest，也未测试完整GPU训练或真实闭环。
计时记录另有122项独立代数核对，0新前向；它校验记录、均值/p95、标志和设备选择，不独立重跑或复验编码输出。完整证据见[计时JSON](evidence/libero-task7-random-shift-benchmark-2026-11-19.json)、[CPU结果](../results/libero-task7-random-shift-benchmark-20261119-v7/cpu.json)、[GPU0结果](../results/libero-task7-random-shift-benchmark-20261119-v7/gpu0.json)及[持久日志](../logs/libero-task7-random-shift-freeze-20261119-v7/)。最初43/后续48项通过各暂跳过1个依赖尚未生成科学配置的测试；最终49全通过，无跳过、无研究失败重试。
新增实现为[变换模块](../src/algorithms/libero_random_shift_v7.py)、[元数据协议](../experiments/libero_task7_random_shift_protocol_v7.py)、[合成基准](../experiments/benchmark_libero_random_shift_v7.py)、[测试](../tests/test_libero_random_shift_v7.py)；未改历史Policy默认值。
研究source/公共权重/checkpoint/原始RGB/特征包读取与SHA均0；研究Policy前向/更新、环境/物理步、初态读取均0，只有已授权的空白CNN合成前向。下一步仍需新训练/评估入口、变换与RNG/访问/预算guard、独立审计、完整合成流程及各阶段执行绑定。当前科学冻结拒绝研究执行，不构成6模型训练、44或120条评估已运行/通过的证据。
Policy500、稳定化5、现loss、正式域封存保持；不更新Knowledge/SPT、不注册Module。
