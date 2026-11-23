# task7 零更新分维误差与共享层梯度审计：科学方案（2026-11-19）

**本阶段只做科学冻结与人造验证。** 不加载或计算研究 checkpoint、HDF5、RGB、特征包的 SHA，不运行研究前向/梯度、不训练、不建环境。后续必须先有执行 guard、独立审计、合成完整流程与新执行绑定。规范配置为 [action-component-gradient-audit_v1](../configs/libero-task7-action-component-gradient-audit_v1.json)；[六轮复盘](libero-task7-six-round-review-2026-11-19.md)说明为何先审计、后决定是否另立 v7。

1. 对象与输入准入

- 只审计 v3 的 spatial_coordinates_zero_xyz 三个 seed（20261106/07/08）各自 last500；不挑 seed，不加 init0，不选择 checkpoint。模型 1,499,144 个可训练参数，双视角共享 3A，268 维融合接口末三维内部置零。
- source 范围仍为 task7 meta_support demos0..29、t≥1；432 个原有 stride10 窗口、4,188 个有效行。无 meta_query、初态、query/validation/held-out/qualification/reserved/final 或私有物体真值。保留 Policy500、稳定化5 与训练 loss；本审计 optimizer 创建/step 均为 0。
- [元数据和存在性盘点](evidence/libero-task7-action-component-input-inventory-2026-11-19.json)发现：v3 training.json 只记录内存缓存哈希和大小，未保存可供复用的特征/动作/本体状态输入包；已查位置未发现该包。checkpoint 仅查存在和文件大小，SHA 字段来自旧审计 JSON，本阶段未重新读取或计算。
- 主审计只准读取绑定的 immutable source-packet.npz：双相机 float32 `[432,10,512,4,4]`、joint `[432,10,7]`、gripper `[432,10,2]`、action `[432,10,7]`、bool valid_mask `[432,10]`、int64 demo/start/original_action_length `[432]`，9 个成员，解压后 283,406,688 字节。原特征缓存哈希必须重现；动作/本体/时间元数据须有独立准备回执，不能由特征哈希替代。
- 缺包立即拒绝执行，禁止静默回读 HDF5。一次性重建提案另计 source SHA1、公有权重 SHA/加载各1、HDF5 打开2/切片2,160、432 数据项、8,376 有效 RGB 图像、8,640 编码行/108 次冻结 CNN 前向、写包1；policy 前向/梯度/更新/物理步均0。这是同一旧 source 域的新字节读取，**并非零数据读取，也未在本次获得执行授权**。未来准备和审计必须分别绑定；不修改旧缓存哈希或补造输入。

2. 时间分层与共同七维分母

设某窗口起点 s、局部索引 j∈0..9、示教原始动作长度 L。global mask 为有效行，late_half 为 `valid AND 2*(s+j)>=L`，分别 4,188 / 2,103 行。不是 v6 的窗口起点分类，也不宣称对应真实近盘阶段。padding、t=0 和超出示教末端的行均排除；保留原窗口顺序，不重采样。

分组 g 为平移 `[0:3]`、旋转 `[3:6]`、夹爪 `[6:7]`。对时间范围 S，N 为该范围全部有效行数：

`L_g,S = Σ_(i∈S) Σ_(d∈g) (prediction_i,d - target_i,d)² / (7*N_S)`。

三组贡献相加就是原 uniform masked 七维 MSE。梯度不能分别改用 3N/3N/N 分母。拟合报告额外提供每维 MSE，以及使用本组维数分母的组平均 MSE，但它们不替换梯度 loss。

3. 单次前向与功能式梯度

- canonical 54 批，每批8窗口×10行，每个 seed 每批只执行一次缓存特征前向。eval 模式，恢复原可训练参数掩码，不执行冻结 ResNet18，不额外调用 entropy_summary。
- 同一图按 global/late_half × 三组执行6次 `torch.autograd.grad`，最后一次才释放图，`create_graph=False`，不填充 `.grad`、不 clipping、不创建 optimizer、不变更权重/注册 buffer。前后全部 state_dict 张量哈希须一致。
- 两块共享层为 `visual_encoder.projection.*`（1,033,728坐标）和 `fusion.*`（68,864坐标），参数名/形状/顺序随配置冻结。下游 frame MLP/action head 仍参与链式求导，但不作为梯度返回块。每批 loss 直接用完整范围的 7N 分母；54批梯度**求和**得到范围平均 loss 梯度，不能平均批均值或把平均余弦当总梯度余弦。
- autograd float32，累加、点积和范数 float64。每块分别报告三组原始 L2/RMS 梯度、`norm_g / Σ norm_group`、三组两两余弦、T 与总梯度点积，以及54批分布。两块合并量从不重叠块的 Gram 之和导出。再报 `norm(Σbatch_gradient)/Σbatch_norm` 以识别批间抵消。
- 单组范数≤1e-12 时，其相关余弦为 undefined；总范数≤1e-12 时占比为 undefined，不能填0。占比是 raw-gradient 几何，**不是 Adam 实际更新份额**；端点梯度也不能重建前500步的优化历史。

4. 平移幅值、方向与零值

两层时间范围均输出七维 MSE、target mean/std/RMS、三组 loss 贡献及平移统计。原控制器平移 goal scale 为0.05m/unit、旋转为0.5rad/unit；这是目标指令尺度，不是实际碗/末端位移。

- target 平移范数≥0.01 的行作为主幅值统计，预先固定，报告入选行数/占比及近零排除覆盖。主 shrinkage 为 `sqrt(Σ||prediction||² / Σ||target||²)`；另报全部行 RMS 比、逐行比的p10/50/90和≤0.5比例。
- 平移方向需同时满足 prediction 范数≥1e-8。报告余弦中位数、负余弦比例和 prediction 近零比例；预测零向量方向为 undefined，不能当作方向正确或余弦0。
- 报入选行相对 RMSE：`sqrt(Σ||prediction-target||² / Σ||target||²)`。target 覆盖不足100行或10%时不据此作肯定决策；方向另需100行且覆盖至少50%入选行。原始绝对 MSE 小不等于相对误差小。

5. 预登记的描述性决策规则

主判据使用 late_half。以下阈值是研究候选筛查规则，不是显著性检验或根因证明；必须连同原始数值、覆盖与三个 seed 全部报告。

- 平移欠拟合信号：target 覆盖合格、相对RMSE≥0.5，且满足以下至少一项：RMS 比≤0.5；方向覆盖合格且方向余弦中位数<0.5。
- 每共享块梯度信号：有效平移梯度批次至少8批、至少占50%；其中至少50%批的平移 norm share<0.10，或某 T-R/T-G 余弦≤−0.20 的批次至少占其合格批次50%（该对子也需8批/50%覆盖）。平移梯度为零的批次不伪造低占比，缩放不能修复精确零梯度。
- 至少2/3 seed 同时有平移欠拟合与**两块**梯度信号，输出 `support_designing_one_weighted_candidate`，仅支持另行制定唯一加权候选，不自动选择 λ，不授权改 loss 或 v7 训练。
- 三个 seed 覆盖均足且无任何预登记异常，输出 `no_prespecified_anomaly_on_fixed_source_probes`。仅为固定 source 端点探针未检出，不能彻底排除分维失衡、闭环/OOD误差或历史梯度问题。
- 其余输出 `mixed_or_insufficient_evidence`，不扩大探针、不事后扫描阈值。权重、温度、采样、seed、checkpoint选择均不因本审计改变。

6. 预算、独立审计与停止规则

| 主探针预算（3 seeds 合计） | 上限/固定值 |
|---|---:|
| 研究 checkpoint SHA/加载；模型创建 | 各3 |
| 输入包 SHA/加载 | 各1 |
| state_dict 张量哈希检查 | 6 |
| 缓存特征策略前向 | 162 |
| 前向窗口时间行；有效预测行 | 12,960；12,564 |
| 空间读出；热图/熵值 | 324；6,635,520 |
| 空间概率值；期望坐标值 | 106,168,320；13,271,040 |
| 功能式梯度查询；返回坐标 | 972；1,071,719,424 |
| 聚合梯度保存坐标（float64） | 19,846,656（158,773,248字节） |
| 新诊断 NPZ | 3，合计解压≤192MiB、文件≤256MiB |
| JSON输出；进程常驻内存；墙钟 | ≤8MiB；≤4GiB；≤1,800秒 |
| optimizer/step、参数更新/grad写入、clip、HDF5/RGB、公有权重、冻结CNN、环境/物理步/封存域 | 全部0 |

每个 seed 归档 global/late × 三组 × 两块聚合梯度、有效预测/target/示教时间ID、各批两块3×3 Gram。保存范围和参数顺序固定；全部 seed 和 undefined 值保留，不只报“阳性”。

独立审计只 SHA/加载3份新诊断包，以 NumPy 重算分维误差、幅值/方向统计、聚合向量和各批 Gram 的范数/夹角/占比代数及决策。0旧 checkpoint/输入包读取、0模型前向/梯度。**它不独立重跑 forward/autograd，批 Gram 只作代数校验**；必须依靠主进程 forward/gradient调用计账、合成解析梯度核对与新执行依赖绑定，不能夸大独立性。

数值对照 loss atol1e-7/rtol1e-6，几何 atol1e-10/rtol1e-8；阈值判定零容差，边界结论分歧立即停止，不放宽门。元数据、包schema/哈希/掩码/非有限值、预算、权重或buffer变化、未授权读取/前向任一异常均 fail closed，保留失败现场、不覆盖旧产物。实际执行必须报告实际计数和耗时，而非只引用声明预算。

合成验证使用空白网络和人造窗口，可计算人造梯度；不接触研究载荷。科学冻结不等于执行绑定，没有新研究结果。本阶段不部署 Policy、不更新 SPT/Knowledge、不注册 Module，LIBERO 诊断不外推其他环境或完整 KECRL。
