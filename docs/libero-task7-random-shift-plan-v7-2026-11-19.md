# task7 v7：保持标签的窗口/视角随机平移对照（2026-11-19）

本阶段执行空白网络合成计时并完成科学冻结；不读取或SHA研究HDF5、RGB、特征包、公共权重/checkpoint，不训练研究模型、不访问初态、不跑物理步。依据[六轮复盘](libero-task7-six-round-review-2026-11-19.md)和[分维审计](libero-task7-action-component-audit-results-2026-11-19.md)，关闭本轮loss加权推进分支，另立唯一的视觉平移鲁棒性候选；不修改旧科学配置、执行绑定或产物。

1. 假设与可识别边界

检验在相同source、网络、初始权重、500更新、批次索引与训练设备下，仅对候选训练图像进行固定范围随机平移，是否改善既有22个交接状态的闭环表现。该操作改变观测扰动覆盖，保持专家动作标签，不是DAgger、真实物体位置扰动或反向动作标签合成。全图平移不提供“碗偏心5cm时应该如何纠偏”的新专家样本；不声称其必然解决偏心。双相机偏移独立是本轮预登记的工程选择，不推断两个相机光轴严格正交。

离线方向余弦中位数高不意味着完美拟合；后半程相对RMSE仍约32%–36%，示教几何覆盖并未被核查。偏心状态的OOD解释仍是机制假设，不能把未观察到的source状态断言为不存在。

2. 唯一变量与共同条件

- 双臂均为原v3共享3A：1499144可训练参数、12675656总参数，冻结同一ResNet18与BN；两视角共享`512→256 Conv1x1→SpatialSoftmax(tau1)→512-1408-128`，268维融合后三维XYZ内部置零。
- 控制`identity_online_3a`使用原图、pad0；候选`window_shift4_online_3a`使用pad4复制边界、整数裁剪回128×128，无插值。图像先统一转换float32/[0,1]，再做可选平移，随后沿用原ImageNet通道归一化。不是在4×4卷积特征上挪格子。
- 每个训练窗口为10帧。同窗口agentview与eye_in_hand各独立抽样一个`(crop_dy,crop_dx)∈[-4,4]^2`，均匀有放回；该视角10帧共用该偏移，不跨视角共享。正号表示从padding图中更靠下/右裁剪，不是世界/机器人平移方向。
- 仅候选使用独立CPU Torch Generator，seed为policy seed+9700001；每更新一次抽`[2,8,2]`整数偏移。不得推进batch或全局RNG。控制不消耗augmentation RNG。记录偏移、每步偏移哈希及minibatch IDs；不以成败扫描幅度或增强概率。
- 两臂完整state_dict初始化相同，每seed500次Adam更新，共3000；同CPU初始化后迁移到同一选定设备。均匀minibatch仍用独立CPU Generator、`seed+7*10000+777`，batch8/seq10/stride10，同500批索引。Adam3e-4、betas(.9,.999)、eps1e-8、weight_decay0，clip_norm1，现uniform masked七维MSE不变。
- 仅task7 meta_support demos0..29、t≥1，原432因果窗口/4188有效行，动作t配观察t−1；padding不参加loss。只读取原双RGB/joint/gripper/actions；标签及本体状态不变，不读取EEF、私有碗盘几何、query/validation/held-out/qualification/reserved/final。
- 双臂都在线编码，不复用固定特征缓存；训练仅CNN no_grad，空间读出/融合/控制头正常求导。禁止AMP/TF32，确定性算法开启、cuDNN deterministic=True/benchmark=False，CPU/interop/BLAS线程各1。

3. 计时预算、设备与墙钟选择

计时配置为[benchmark_v7](../configs/libero-task7-random-shift-benchmark_v7.json)，代码/测试预先绑定。两个新工作进程分别用CPU单线程及物理GPU0；仅空白`resnet18(weights=None)`和人造像素，原预处理`encode_frozen`，无公共/研究权重读取、无Policy前向、无backward/optimizer/物理步。

每设备**20次**编码调用，每次80图像行，共1600；前两次使用相同非零平移输入检查输出逐位相同，作为预算内warmup；余18次按控制/候选交替各9次计时。两设备人造像素和空白权重哈希相同，跨设备输出不要求逐位相同。分别同步计时H2D、变换和编码，保存均值/p95、全部20条记录、状态前后不变及显存/RSS。无额外暖机前向。

计时前GPU0必须低于256MiB占用且利用率≤5%；每工作进程180秒、RSS4GiB、GPU allocated4GiB上限。不占用GPU1，不把两卡都称为空闲。本轮测试只校验这些输入与设备下的重复性，不能保证将来全部训练/物理过程都逐位一致。

选择规则在计时前固定：两个设备均通过20次/1600行、重复输出逐位一致、状态不变、FP32确定性检查后，选较小“两个臂total p95最大值”的设备；相等选CPU。只按计时选择设备，不使用研究训练loss或闭环结果。

正式编码成本外推为`3000*(control_mean_encoder+candidate_mean_encoder)`；含变换/传输同式使用total mean。墙钟上限固定为：

`max(600, ceil((5*6000*max_arm_p95_total + 180)/60)*60)` 秒。

此为保守执行停止上限，不是预计耗时：编码基准没有测量Policy读出/反向/Adam、source加载或checkpoint写入，使用5倍余量和180秒附加预算。选定后不得根据研究表现扩大墙钟；超时停止，不切设备/降精度/改batch。训练RSS4GiB、GPU allocated8GiB上限。实测与最终选择写入[计时证据](evidence/libero-task7-random-shift-benchmark-2026-11-19.json)及科学配置；合成吞吐不代表研究效果。

4. 完整研究预算及比较

未来训练固定6模型/3000策略前向、backward、optimizer与6个last500 checkpoint；6000次冻结编码/480000图像行。两臂空间读出共6000次/480000行/122880000热图，1966080000概率值、245760000坐标值，熵只描述。candidate1500次pair变换、3000视角变换、240000图像行；1500次augmentation RNG/48000整数坐标；控制1500次identity pair/240000行。source SHA1/公共权重SHA和load各1，HDF5打开2/切片2160/432数据项；不另建缓存模型，不额外做训练pixel/cache parity前向。

实际执行代码/guard/独立审计尚未完成；未来绑定前必须验证初始化、零偏移RGB等价、掩码、GPU/CPU运行时和完整合成流程。GPU训练控制不承诺与历史CPU训练的权重/loss逐位相同，只与本轮新控制配对。训练设备由合成计时锁定；闭环沿用父协议GPU1渲染与Policy设备/运行环境，两臂相同，FP32/禁TF32，避免随候选改变评估实现。

同原22冻结交接状态、3seed=12/8/2，44条，上限15980物理步，稳定化5，总时间轴≤300。评估两臂均无增强，augmentation RNG/calls为0。继续门为相对本轮新控制净增≥4/22且各seed不退化；15/22仅在控制11时的例子。跨门后才允许另绑120条完整source开发初态评估，cap36600物理步；不跨门停止，不改pad/温度/采样/loss。科学冻结不是训练或评估授权。

5. 科学冻结与后续

新增模块与协议保持opt-in，不改历史模型默认值。科学冻结绑定继承最近审计和v3的完整代码/元数据闭包，以及新计时绑定、结果、模块、协议、测试和本方案；不把任何研究载荷或其重新计算SHA放入科学阶段。后续须实现新入口、访问/阶段/前向与变换/RNG/梯度/预算guard、独立审计，经过完整合成验证并新绑，才可读取研究输入或运行6模型/44条。

本轮没有新的task7可用性/迁移结果。Policy500、稳定化5、现loss及正式域封存保持，不部署Policy、不更新Knowledge/SPT、不注册Module。
