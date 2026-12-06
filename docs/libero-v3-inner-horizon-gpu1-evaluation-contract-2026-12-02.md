# LIBERO K1 K5 四臂 GPU1 评估修订契约

本次授权执行480条真实source闭环及独立CPU审计。保留原[GPU0准备绑定](../configs/libero-v3-inner-horizon-eval-binding_v1.json)，另建`libero-v3-inner-horizon-gpu1-eval-binding_v2.json`。训练与科学定义、24份已审计last500、两份source初态银行声明和480个身份顺序保持原样；只变更配置版本、设备映射和独占输出目录。

物理GPU1 UUID为`GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`。`CUDA_VISIBLE_DEVICES=1`下逻辑`cuda:0`必须经NVML映射到物理1。本机EGL设备0的`EGL_DEVICE_UUID_EXT`直接查询同样返回此UUID，因此沿用用户指定的`MUJOCO_EGL_DEVICE_ID=0`；不把EGL序号默认视作物理编号。两种设备身份都在载荷读取和输出认领前验证。显存≤512MiB、利用率≤5%、无活跃计算进程才准入。

复用原四臂480条评估核心与独立CPU归档审计函数；新增适配层只处理版本化绑定与设备凭证。FP32、关闭TF32/AMP、确定性单线程；稳定化5步、每条最多300个策略动作、最多146400环境step、评估墙钟4800秒，CPU审计另计1800秒。每条归档和journal均fsync；reset四臂公开观察严格零差。任何异常保留现场、停止、无自动重试。

继续门保持Ours/K5相对A与C′均净增≥6/120，逐seed均不退化且至少两个seed严格胜出，每probe净差≥−3/60。K5对K1仅描述。全程0更新、0示教HDF5、0私有物体坐标；validation、held-out、qualification继续封存，无自动SPT/Knowledge更新或Module注册。预算、终点、门值、审计公式不随设备修订改变。

准备测试只使用人造设备凭证与既有完整人造480条包络的只读元数据，不打开真实权重/银行或启动环境。新增显式文件白名单包含原158项闭包及本修订所有代码、配置、测试与契约，并行未引用文件不影响绑定。真实结果另写dated报告，不把人造包络当作技能成功率。
