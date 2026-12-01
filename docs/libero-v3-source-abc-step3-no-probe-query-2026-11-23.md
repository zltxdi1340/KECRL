# v3 source A/B/C Step3：probe query全程封存修订（2026-11-23）

用户授权执行source训练与独立CPU审计，并要求本阶段probe query、所有初态、validation/held-out/资格分区全程零数值读取。原[Step2契约](libero-v3-source-abc-execution-contract-2026-11-23.md)会在每折9个500适应后读取probe query，故不能直接启动v1。原科学冻结、1,019项执行闭包和全部历史文件保持原字节，本v2仅收紧数据访问，不改变优化过程。

## 范围与固定项

每折其余四source任务（probe0：1/3/4/7；probe1：0/3/4/7）的support demos0..29和query demos30..49用于原B/C外循环。三个seed的六个B/C生成器全部完成各50更新后，才允许probe support文件SHA、打开、切片和编码。该折probe query始终拒止，不索引、切片、编码或前向，目标归档不含query指标。跨折task0/1可以在另一折作为source反馈；不复用缓存或生成器状态。

容器SHA仍是原HDF5整体字节来源核验，不把query行解码成数值；不能把字节校验声称为数值样本读取，也不隐去其覆盖整个容器的事实。仅允许原两相机、joint_states、gripper_states和actions五字段，因果obs[t−1]→action[t]，t≥1。

保持共享3A v3/1,499,144参数、零XYZ268维接口、上下文19,789参数、CPU Gω(z)初始化后复制到GPU0。seed2026112301/02/03、全部batch序列、两折、Adam3e-4、uniform masked七维MSE、source内步SGD1e-3、50外循环、目标500更新均保持。冻结ResNet18/BN/网格、未出现上下文列及其动量、零XYZ列/动量和适应副本隔离继续核对。

## 预算与执行

固定source外循环600、数据梯度4,800、生成器VJP2,400、临时Policy SGD1,200、目标18×500=9,000；12个source last50、18个target last500。移除probe query后为18个缓存、HDF5打开≤36、窗口≤18,432、切片≤92,160、缓存编码调用≤4,608、图像行≤368,640；Policy训练前向13,800、视觉读出27,600、probe query前向上限0。容器SHA最多10次、公共权重主进程SHA/加载各1次。

GPU0 UUID与空闲门、FP32/禁TF32/AMP/确定性/单线程、缓存7GiB/RSS8GiB/CUDA8GiB、训练墙钟3,600秒均沿用v1。真实入口在首次载荷读取前独占写入启动标记；中止保留账本，不自动重试。

新入口为`execute_libero_v3_source_abc_train_v2 --binding configs/libero-v3-source-abc-train-binding_v2.json --validation <本轮清单> --log <新的持久日志目录>`。先检验全部旧闭包及新v2绑定，随后GPU0训练，再自动启动独立CPU审计。没有训练后的probe query读出或环境启动。

独立审计不读取source HDF5/初态，不运行Policy前向、梯度或优化器；只读新30个检查点与一次准入公共权重。独立重建18个缓存的切片/索引、真实调用账本、每臂初始化、最后Adam步数、冻结及未见上下文列。元梯度数值正确性继承已冻结合成测试，不声称重跑真实训练梯度。

## 评估只准备绑定

仅当真实训练的独立audit/completion通过，才写`libero-v3-source-abc-eval-binding_v2.json`，引用实际18个last500及训练/审计凭证。该绑定准备不读取初态或启动环境。本轮闭环episode与物理步严格0；未来360条、稳定化5/总时间轴≤300、B分别对A/C净增≥6/120及原逐seed/单probe护栏保持，实际执行需下一阶段明确指令。

validation task2/6、held-out task5/8/9和qualification/reserved/final持续封存。source内部探针不称unseen任务；本轮不接受活动SPT、不更新Knowledge、不注册Module，不改变静态模板或继续针对task7调参。
