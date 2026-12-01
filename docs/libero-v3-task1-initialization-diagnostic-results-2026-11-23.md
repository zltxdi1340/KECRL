# v3 task1：初始化偏置、500步曲线与最终support误差（2026-11-23）

**只读诊断完成，独立CPU核对通过；实测不支持“seed01/02因初始bias过大而500步未拟合好”的解释。** 这两个seed的B在整个task1 support上误差都低于A与C，闭环却更差；seed03的B误差高于A，闭环却更好。不能据此确认过拟合、视觉OOD或其他闭环失败机制。去上下文消融本轮未冻结、未训练。

## 初始化：没有观察到总bias膨胀

使用probe task1的6个source B/C last50及9个target last500。A按原seed重建初始化并复用已审计冻结张量；B/C直接按原CPU公式重建`W_initial=W_template+reshape(Gz)`、`b_initial=b_template+(Gz)_bias`。9个完整初始化哈希均与Step3匹配，无公共权重文件读取。

以下是生成后7维动作头参数bias的L2范数，不是同观察下的动作偏差，更不能解释为机器人空间位移。

| seed后缀 | A初始bias | B初始bias | C初始bias | B附加bias残差 | C附加bias残差 |
|---|---:|---:|---:|---:|---:|
| 01 | 0.105786 | 0.101764 | 0.104207 | 0.006030 | 0.006160 |
| 02 | 0.107260 | 0.107772 | 0.107123 | 0.005879 | 0.005092 |
| 03 | 0.114898 | 0.111030 | 0.109136 | 0.004281 | 0.005296 |

完整seed为2026112301/02/03。B在01/03的总bias范数比A小，在02仅略高。B的上下文权重残差Frobenius范数为0.20470/0.19150/0.20203，C为0.21301/0.20928/0.20627；头权重和共享表征仍可能影响动作，不能只凭bias范数排除所有初始化效应。原始7维bias、模板项、残差项、适应后bias及位移范数保存在主诊断JSON。

## 500步曲线与真正的last500全support误差

原500点曲线记录每次更新前的随机minibatch MSE；同seed三臂batch哈希一致。以末50步均值作描述：

| seed后缀 | A首50→末50 | B首50→末50 | C首50→末50 |
|---|---:|---:|---:|
| 01 | 0.13785→0.02958 | 0.07566→0.02952 | 0.08149→0.02723 |
| 02 | 0.12579→0.02474 | 0.07917→0.02377 | 0.07652→0.02403 |
| 03 | 0.13669→0.02689 | 0.07115→0.02514 | 0.07127→0.02472 |

这不是最终全support评分。为回答用户问题，另做一次严格哈希匹配的task1 demos0..29缓存重建，并对9个last500各扫完422个固定窗口、4,059个有效因果帧。MSE用所有有效帧的平方误差总和除以`7×4059`，不平均batch均值，不改训练loss或动作维度权重。

| seed后缀 | A最终support MSE | B最终support MSE | C最终support MSE | 既有闭环 A/B/C，各20条 |
|---|---:|---:|---:|---:|
| 01 | 0.031155 | **0.025025** | 0.026211 | 11 / 6 / 9 |
| 02 | 0.027030 | **0.023911** | 0.024153 | 8 / 2 / 4 |
| 03 | 0.022096 | 0.024963 | **0.021537** | 4 / 10 / 15 |

闭环成败仅读取[已审计360条结果](libero-v3-source-abc-eval-recovery-results-2026-11-23.md)，没有新增环境步。01/02的B同时低于A和C，却都丢失闭环成功；03的B高于A却闭环净增6。训练末段均值和最终整集误差也并非同一口径，不能互相替代。

因此目前没有“B在退化seed上的整体support拟合明显更差”的证据。有限的support误差不能解释完整闭环排序；这也不证明所有关键片段都拟合充分。query仍未读取，没有独立query误差或干预证据，**尚不能认定过拟合到了support局部样本**，也不能把初态偏移或视觉分布偏移当成已证实原因。

## 上下文与下一消融需要修正的前提

该折source任务为0/3/4/7，task1是探针。11维编码是谓词、几何、关系的三个类别one-hot拼接，不是task-id one-hot。task1的`next_to`关系列7与`center`列8未被该折source使用；6个B/C生成器的这两列**均精确为0**。`next_to`虽然是未见类别，却没有随机未训练权重直接注入额外bias；task1残差来自已训练的`on`与`table_region`列。不能把“未见类别”直接等同“随机OOD偏置过大”。

另一个结构事实是：**当前C也有同一套19,789参数的上下文残差生成器**。B和C的source生成器都为1,518,933个可训练参数，三臂适应后的Policy本来就都是1,499,144。只从B删掉G，不能宣称三臂源学习器已经逐参数同构。

若立项“纯共享初始化”对照，建议明确为A/B′/C′：B′和C′都用`G_omega(z)=omega`这一常量生成器形式，分别保持FOMAML与联合BC源目标；A保持固定初始化，三者目标适应仍500步、同v3与七维MSE。原B/C保留为历史上下文版本，不能悄悄把旧C的70/120当作新无context C′的结果。source/target预算、成对批次、全部360身份和继续门都需新冻结。

这样的消融可以检验生成器参数化是否有帮助；不能预先认定它消除了已证实的上下文过拟合。去掉残差模块还改变源参数容量和梯度路由，结论应限于模块级消融。[PROJECT_BIBLE第4.3节](../PROJECT_BIBLE.md)允许共享初始化先验，第9.2节现主方法仍是上下文FOMAML；本轮不改理论或自动接受无context候选。

## 执行、版本修正与证据

v1完成15份checkpoint读取、9个初始化哈希和一次support缓存后停止，Policy前向尚为0。原因是新诊断直接比较了原生访问记录的tuple和归档JSON的list，这是实现比较错误；v1未保存实际cache哈希，不把该中止写成特征数值漂移。

按[序列化修正v2](libero-v3-task1-initialization-diagnostic-revision-2026-11-23.md)另建代码/配置/绑定/输出，保留v1。v2只完整规范化JSON记录，不丢字段、不放宽数值门。实际缓存整体哈希、所有数组哈希和全部规范化字段均与Step3精确一致：`ebefb9d49af9f615de2d83283abe535fd7c8fefaa000a7c90b07cd274baab93d`。

v2绑定1,052项依赖，26项合成/回归测试通过，环境、语法、差异检查通过，未跑全量pytest。v2主进程9.67秒、独立CPU2.61秒；CPU对9份整集MSE和6份生成bias范数及账本完成63项核对，不重开HDF5或checkpoint、不建Policy、不前向。它验证读出算术及来源，不重新执行9个网络。

累计包含v1中止的开销：30次checkpoint加载/45次SHA、2次缓存构建、212次冻结编码/16,880图像行（含padding）、4次HDF5打开/4,220字段切片、477次Policy前向/954次读出。模型评分前后18次权重检查匹配，原检查点保持。**梯度、优化器更新、物理步、初态读取、query和封存分区读取全部0。** 整HDF5容器SHA只作字节来源校验，不解码query行。

- [机器摘要](evidence/libero-v3-task1-initialization-diagnostic-2026-11-23.json)、[9行对比CSV](../results/libero-v3-task1-initialization-diagnostic-20261123-v2/summary.csv)。
- [v2绑定](../configs/libero-v3-task1-initialization-binding_v2.json)、[完整诊断与500步分段曲线](../results/libero-v3-task1-initialization-diagnostic-20261123-v2/diagnostic.json)、[缓存逐项比较](../results/libero-v3-task1-initialization-diagnostic-20261123-v2/cache-comparison.json)。
- [独立CPU审计](../results/libero-v3-task1-initialization-diagnostic-20261123-v2/independent-audit.json)、[completion](../results/libero-v3-task1-initialization-diagnostic-20261123-v2/completion.json)、[进程与耗时](../logs/libero-v3-task1-initialization-diagnostic-20261123-v2/pipeline.json)。
- [v1中止凭证](../results/libero-v3-task1-initialization-diagnostic-20261123-v1/stopped.json)与其原绑定保持，用于核对修正历史和额外缓存开销。

本轮到诊断报告为止：去上下文消融尚未冻结或训练；validation/held-out/资格继续封存，未更新活动SPT、Knowledge或Module。
