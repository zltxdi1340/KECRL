# task7 v7 随机平移：真实配对执行契约（2026-11-20）

执行[11月19日冻结的科学方案](libero-task7-random-shift-freeze-v7-2026-11-19.md)，保留原科学配置/1070项依赖及全部旧产物。当前用户授权GPU0六模型各500更新、独立训练审计、GPU1同22状态44交接及独立审计，继续门通过后另绑120条；本契约不改变数据域、loss、pad、设备或继续门。

1. 两阶段绑定与读取

训练执行绑定先覆盖新runner、guard、独立审计、驱动器及合成证据；之后才允许原task7 meta_support demos0..29 HDF5和冻结公共ResNet18的SHA/加载。仅解析双RGB、joint、gripper、actions五字段，432因果窗口、观测t−1/动作t、4188有效行。原容器SHA用于来源一致性，HDF5值切片按每窗口五个精确范围逐项准入；字段、demo、t0动作、attributes、数组/direct-read绕过保持拒止。source/public容器SHA各1，公有权重load1、HDF5打开2/切片2160、dataset_items432。

训练不读取任何初态、归档评估轨迹、EEF/私有物体真值或封存角色，不建环境、不调用物理步。运行环境变量仅由驱动器在进程启动前设置为冻结值；训练进程完成库/设备初始化后，拒绝putenv/unsetenv并检查环境快照不变。

训练审计通过后才能生成handoff授权与绑定，绑定引用训练结果、审计和completion及本轮六个last500。只允许原22来源前缀、source开发初态0..18、指定新checkpoint，44条/15980物理步上限；GPU1/128×128双相机、稳定化5、总时间轴≤300，reset/前缀公开值与图像摘要逐位一致，当前两臂前缀也逐位一致。任何偏离中止并保存partial，不放宽门、不自动重试。

2. 在线路径与精确预算

两臂均调用原3A像素前向，train_forward3000，每次8×10行，两次frozen_encoder、两次spatial_readout；总encoder6000/图像行480000、空间热图122880000。禁止encoder/readout在未准入前向外运行或多跑；固定feature cache及额外parity前向为0。same seed两臂完整state_dict初始化与500步batch IDs哈希完全相同，主过程中逐对断言。

控制pad0、原图在线；候选每个窗口/相机独立抽(dy,dx)∈[-4,4]²，10帧共用。候选专用CPU Generator(seed+9700001)，1500次/48000整数坐标，offset_trace_hash1500次；记录每更新的[2,8,2]偏移和2×2×9边缘直方图。控制无增强RNG。图像变换函数不接收标签或本体状态，每步对actions/joint/gripper/mask在变换和前向前后做内存哈希一致性断言。评估增强调用/RNG为0，直接使用原图。

两臂均1499144可训练参数、相同共享3A和内部零XYZ；Adam3e-4及原七维masked MSE/clip1保持，每模型实际Adam step必须500，保存且仅保存last500（含只读审计所需Adam状态）。主训练GPU0/FP32、禁AMP/TF32、确定性算法/cuDNN、单线程、600秒墙钟；驱动器也有600秒超时与4GiB RSS监视，工作进程检查8GiB PyTorch allocated显存。超过立即停止，不临时换设备、减batch或扩预算。

3. 独立审计与合成证据

独立训练审计在新CPU进程运行，仅重读本轮6个checkpoint与公共权重（各自先SHA），不重读原HDF5/RGB、不建环境、不做真实模型前向或训练。按原CPU初始化工厂重建6份初始模型，核对参数shape/dtype/数目、整对初始化、冻结CNN/BN/所有非训练buffer、零XYZ列与Adam零矩、所有Adam step/moment、全部500批ID。偏移由独立torch.randint公式重放，不调用生产sample_offsets/transform_pair；逐步核对两视角偏移、直方图/哈希、标签哈希一致记录及精确调用账本。它不独立重演每步像素或真实梯度，可信度需与NumPy像素合成测试和绑定生产代码合用。

独立交接审计复用已验证的来源读取、NPZ/journal/摘要/动作/终止与权重核对算法；仅处理该轮输出与冻结来源，不新增模型前向或物理步。全部44条和失败保留，重新按本轮端点计算净增≥4/22且每seed不退化；通过才允许新full授权/binding，未通过停止且full_episodes=0。

端到端合成用小型空白模型实际跑6×500优化更新、真实窗口图像变换/偏移计账、44条模拟交接和15980步最大包络；独立子进程核对参数/Adam/偏移/轨迹，验证full拒止。mock source/初态/模拟器明确标记，不能冒充研究数据。另用两个完整空白3A在GPU0各跑1次人造前向/backward/Adam，检查GPU确定性操作可执行、冻结CNN及初始化相同；均不读取研究载荷。

首次合成在训练/44交接/独立审计已通过后，一个篡改测试尝试原位修改tuple而报TypeError；修正测试的tuple替换写法，初始日志保留。研究执行未受影响，不据合成失败改科学配置。

4. 设备资源与停止

GPU0训练前核对冻结UUID、无其他计算进程、显存≤512MiB/利用率≤5%。评估沿用[GPU1准入](../experiments/run_libero_source_internal_spt_spi_diagnostic_v2.py)：同样要求无计算进程、显存≤512MiB且利用率≤5%，CUDA_VISIBLE_DEVICES=1。当前检查GPU1存在其他用户暂停进程约2.8GiB，先完成独立GPU0工作，评估可在3600秒资源队列内等待；不会终止第三方进程或把0%利用率视作独占空闲。

等待不消耗物理步，也不改变研究预算。若资源一直不满足，保留已审计训练与待评估绑定，明确报告44条未执行；换评估设备必须由用户指定并另行版本化，不修改旧冻结SHA或静默复用GPU0。

当前属于source开发诊断，完整初态评估也不是正式held-out/final。Policy500、稳定化5、现loss、封存域及Knowledge/SPT/Module边界保持。
