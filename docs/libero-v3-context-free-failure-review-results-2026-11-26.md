# 去上下文 B′：28组退化条目只读对照结果（2026-11-26）

**全部28组、84份历史归档完成只读分析，独立CPU审计7,055项通过；没有新增训练、模型前向或物理步。** 20组关键帧可见碗与盘沿邻近但未成功，2组见到搬运后末段与盘子分开，6组无法可靠判断。这里是所选画面的阶段描述，没有识别接触、滑脱、精确偏心或失败根因。原360条结果及继续门未通过的结论保持。

## 配置、范围与证据

落实[本轮只读协议](libero-v3-context-free-failure-review-protocol-2026-11-26.md)，从[已审计360条结果](libero-v3-context-free-abc-evaluation-results-2026-11-24.md)及120行配对CSV重建全部“B′失败、A或C′至少一臂成功”的28个`(probe, seed, initial)`条目：task0为10组、task1为18组。每组均纳入A/B′/C′三份归档；其中A成功14次、C′成功18次，4组两者均成功，共32个成功基线比较、56个全体两两比较。

这是按成败选择的病例集合，**不能用于估计全部51条B′失败或总体的失败阶段比例**。其余23组三臂共同失败未纳入；也不是28个跨seed互不重复的物理初态。没有根据新图像筛选或删去条目。

先通过20项新增测试、14项相关回归、编译及环境检查，再建立[读取绑定](../configs/libero-v3-context-free-failure-review-binding_v1.json)：1,078项执行依赖，完整保留父评估1,070项闭包；绑定SHA为`c1d96a4cca0f03e3672b476e02f26a3d646abc7996b90ed3cf359dc567829ee7`。持久人造全28组流程通过7,279项新CPU核对。以上合成证据不计为研究结果，未跑全量pytest。

真实CPU主进程514997耗时9.911秒，独立审计进程515036耗时7.303秒，峰值进程树RSS分别413,372,416和427,089,920字节。人工审阅另计，不包含在这两个耗时中。完整入口：[主分析](../results/libero-v3-context-free-failure-review-20261126-v1/analysis.json)、[独立审计](../results/libero-v3-context-free-failure-review-20261126-v1/independent-audit.json)、[完成凭证](../results/libero-v3-context-free-failure-review-20261126-v1/completion.json)、[运行记录](../logs/libero-v3-context-free-failure-review-run-20261126-v1/pipeline.json)、[证据索引](evidence/libero-v3-context-free-failure-review-results-2026-11-26.json)。

## 数值对照：reset一致，动作从第一步分岔

84份归档reset帧均与原审计摘要一致，同组三臂公开关节、夹爪及双RGB初始观察一致。全部56个B′对A/C′比较，首个精确动作差异和首个公开关节/夹爪差异均出现在策略第1步。因此本批差异不能归为reset观察不一致；**第一步动作不同本身也不证明模型错误或失败根因**。

共同前缀严格截到较短轨迹结束，不重复或补造后续动作。在32个成功基线比较中，基线于68—230步完成，中位145步。B′与基线平移命令平均绝对差中位0.16057、范围0.07000—0.26120；旋转命令差中位0.01804。这些是控制器原始命令数值，不能换算为碗盘厘米误差，也不宜跨命令维度直接比较物理影响。

夹爪命令时序呈多种情形：

- 相对32个成功基线，B′首次正号命令较早21次、较晚6次、相同5次；均在共同前缀内出现。此处“正/负”只是第7维命令符号。
- 28条B′中21条在首次正号后又出现负号，7条没有。截到成功基线终止步时，32个比较中16个已经出现该反转。不能把反转直接记为松手、掉落或失败原因；完整300步统计不能与已结束基线的时长混比。
- 28条B′末50步平移命令绝对幅度均非零，中位0.08859；公开关节逐步L2运动RMS中位0.005778、范围0.001893—0.031892。它们说明控制命令和关节仍变化，不能说明碗是否移动、是否朝目标纠偏，或“静止卡死”是否成立。

原继续门失败的seed02对C′净−2，由task0的−4和task1的+2构成。task0四条C′独胜条目并不具备统一的夹爪符号时序：

| task0 / seed2026112302初态 | C′成功步 | B′/C′首次正号步 | B′首次正后负步 | 共同前缀符号不同时步数 | B′关键帧描述 |
|---|---:|---:|---:|---:|---|
| 02 | 81 | 38 / 37 | 68 | 8 | 碗盘邻近可见，后段碗出画 |
| 07 | 205 | 35 / 39 | 50 | 67 | 遮挡/边缘出画，无法可靠判断 |
| 10 | 85 | 34 / 37 | 68 | 4 | 碗盘邻近可见，未成功 |
| 11 | 75 | 35 / 35 | 无 | 0 | 碗盘邻近可见，未成功 |

尤其初态11的共同前75步夹爪符号完全相同，C′成功而B′最终未成功；这不支持把全部退化归结为统一的开合符号时机错误。夹爪命令幅值、连续动作、物理状态及其因果作用仍不能由本分析拆分识别。

## 画面审阅：阶段描述与未知项

固定取0、75、150、225、300步及成功基线终止步，每轨迹每相机最多7个已有帧。成功基线后续格子只重复其已有终帧并标END，不代表它继续运行。逐组原像素拼接图见主分析中的`board`链接；人工主要查看B′关键帧及相关完整对照图，A/C′成败以原生归档为准。

人工标签按冻结口径互斥记录：

| 所选B′关键帧的可见阶段 | task0 | task1 | 合计 |
|---|---:|---:|---:|
| 碗与盘沿邻近可见，原生未成功 | 9 | 11 | **20** |
| 见到搬运，末段与盘子分开 | 0 | 2 | **2** |
| 所选帧未显示拿起 | 0 | 0 | **0** |
| 遮挡、裁切或帧间缺口，无法判断 | 1 | 5 | **6** |

“邻近”只指所选图像中碗和盘沿相邻/同框，不是厘米尺度或末帧接触条件；部分轨迹随后明显改变姿态或出画。0条“未显示拿起”**不等于证明全部抓起成功**，不确定条目保留在6条中。两条搬运后分开的来源均为task1/seed01（初态01、10）；不把它们改写为已证实的掉落或滑脱。

完整28组清单如下。A/C后的数字为其原生成功步；所有列出的B′均在300步未成功。“正后负”是B′整条轨迹的首次命令符号事件，非物理松脱标签。

seed简写01/02/03分别为2026112301/2026112302/2026112303。条目链接打开该组原像素对照图。

| task / seed / 初态 | 成功基线及步数 | B′首次正号 | B′正后负 | B′所选画面描述 |
|---|---|---:|---:|---|
| [0 / 01 / 15](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112301-15.png) | C′76 | 32 | 34 | 碗盘邻近，未成功 |
| [0 / 02 / 02](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112302-02.png) | C′81 | 38 | 68 | 碗盘邻近，未成功 |
| [0 / 02 / 07](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112302-07.png) | C′205 | 35 | 50 | 无法判断 |
| [0 / 02 / 10](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112302-10.png) | C′85 | 34 | 68 | 碗盘邻近，未成功 |
| [0 / 02 / 11](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112302-11.png) | C′75 | 35 | 无 | 碗盘邻近，未成功 |
| [0 / 03 / 00](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112303-00.png) | A118、C′169 | 34 | 50 | 碗盘邻近，未成功 |
| [0 / 03 / 09](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112303-09.png) | C′126 | 34 | 51 | 碗盘邻近，未成功 |
| [0 / 03 / 11](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112303-11.png) | C′91 | 33 | 48 | 碗盘邻近，未成功 |
| [0 / 03 / 15](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112303-15.png) | A68 | 34 | 52 | 碗盘邻近，未成功 |
| [0 / 03 / 18](../results/libero-v3-context-free-failure-review-20261126-v1/boards/0-2026112303-18.png) | A122 | 35 | 51 | 碗盘邻近，未成功 |
| [1 / 01 / 00](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112301-00.png) | A230 | 59 | 无 | 碗盘邻近，未成功 |
| [1 / 01 / 01](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112301-01.png) | A110 | 57 | 58 | 搬运后末段与盘分开 |
| [1 / 01 / 10](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112301-10.png) | A195 | 59 | 60 | 搬运后末段与盘分开 |
| [1 / 01 / 12](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112301-12.png) | A106、C′151 | 65 | 无 | 碗盘邻近，未成功 |
| [1 / 01 / 15](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112301-15.png) | A124、C′139 | 58 | 59 | 碗盘邻近，未成功 |
| [1 / 02 / 00](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-00.png) | A152 | 54 | 218 | 无法判断 |
| [1 / 02 / 05](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-05.png) | A167 | 52 | 189 | 无法判断 |
| [1 / 02 / 07](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-07.png) | A153 | 57 | 290 | 无法判断 |
| [1 / 02 / 11](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-11.png) | C′222 | 54 | 无 | 碗盘邻近，未成功 |
| [1 / 02 / 17](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-17.png) | A187 | 54 | 93 | 碗盘邻近，未成功 |
| [1 / 02 / 19](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112302-19.png) | A165、C′189 | 55 | 无 | 碗盘邻近，未成功 |
| [1 / 03 / 00](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-00.png) | C′127 | 53 | 214 | 碗盘邻近，未成功 |
| [1 / 03 / 02](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-02.png) | C′181 | 54 | 无 | 无法判断 |
| [1 / 03 / 06](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-06.png) | C′162 | 53 | 91 | 碗盘邻近，未成功 |
| [1 / 03 / 07](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-07.png) | C′159 | 56 | 223 | 碗盘邻近，未成功 |
| [1 / 03 / 09](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-09.png) | C′151 | 54 | 273 | 碗盘邻近，未成功 |
| [1 / 03 / 11](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-11.png) | A132 | 52 | 无 | 无法判断 |
| [1 / 03 / 14](../results/libero-v3-context-free-failure-review-20261126-v1/boards/1-2026112303-14.png) | C′132 | 56 | 275 | 碗盘邻近，未成功 |

[逐条人工观察及不确定性](../results/libero-v3-context-free-failure-review-20261126-v1/visual-review.json)与[数值汇总](../results/libero-v3-context-free-failure-review-20261126-v1/review-summary.json)另存，未改写原主分析。查看用B′条带只是从已审计拼接PNG无缩放裁出，没有增加原始归档帧读取。**人工语义标签不属于独立数值审计的正确性保证**；机器审计只验证数据、公式、身份和像素来源。

## 访问账本与独立性边界

主分析与独立CPU审计每进程各完成：84次归档SHA/解析、672个header、504个数值成员、383,606个数值/布尔标量；858个选中单相机RGB帧，即429个双相机观察快照。两进程共168次归档SHA、1,716个单相机帧。RGB每进程顺序解压扫描1,989,083,136字节；非选中帧只按字节跳过，不转换为像素数组。容器SHA读取完整压缩文件，不能声称只读了选中帧对应的磁盘字节。

独立进程使用Python标量公式复算NumPy统计、重新读取相同84份归档并核对关键帧，复核1,026个拼接图块与原像素逐位相等；显示终帧重复使图块数大于858个唯一相机帧。两进程共用受控归档读取器，不声称独立实现了NPZ解析器或重建了物理真值。

模型构造/前向、梯度、优化器更新、原生环境步、HDF5、检查点、初态银行及私有坐标读取均为0。validation task2/6、held-out task5/8/9及资格分区继续封存；未读取新任务，也未执行环境重放。

## 决策与下一步

本轮没有支持修改实现、损失、采样或夹爪规则的统一故障证据，也没有用二维画面确认“近盘水平偏心”是这28组的共同根因。B′总体69/120领先A的37/120和C′的55/120，逐seed护栏失败仍然有效；这更适合先检验固定方法的跨seed稳定性，不能靠针对本批失败条目微调来改写原门。

**建议下一项只预注册一次固定配置的新seed source复核**：保持A/B′/C′、v3共享3A、500更新、稳定化5、现七维MSE、两折probe query封存及原继续门；事前锁定新seed、总预算、单次执行和独立审计，完整运行，禁止按中间结果补seed。既有source任务/初态的复核仍是开发证据，不能当作未见任务确认或自动取得后续分区授权。

本轮到报告即停止，**尚未冻结或启动该新seed复核**。不解封validation/held-out，不接受活动演化SPT、不推导Knowledge机制、不注册Module；历史文件、原SHA和未过门结果保留。[最终完整性核对](../logs/libero-v3-context-free-failure-review-20261126-v1/final-integrity.json)单独存档。
