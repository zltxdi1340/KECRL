# v3 source A/B/C：Step3真实训练与独立审计（2026-11-23）

**真实训练完成，独立CPU审计15,275项核对通过；12个source last50及18个目标last500已保存。360条闭环评估绑定已生成，本轮未启动任何episode，尚无A/B/C迁移成功率或继续门结论。**

## 实际采用的版本与数据边界

本轮指令要求每折probe query全程封存；原v1会在适应后读取它，因此没有直接执行旧v1。先验证并保留原1,010项科学闭包与1,019项Step2执行闭包，再按[访问收紧v2协议](libero-v3-source-abc-step3-no-probe-query-2026-11-23.md)完成合成验证与新绑定，随后只启动一次真实训练。移除probe query描述性读出不改变任何训练批次、模型、loss或更新预算。

| 留一折 | source外循环任务 | B/C source生成器 | 外循环更新 | 目标Policy / 适应更新 | probe support窗口 |
|---|---|---:|---:|---:|---:|
| probe task0 | 1/3/4/7 | 6 | 300 | 9 / 4,500 | 304 |
| probe task1 | 0/3/4/7 | 6 | 300 | 9 / 4,500 | 422 |

每折source六个B/C生成器完成各50更新后，才打开其probe support。该折probe query不索引、不切片、不编码、不前向，目标记录中无query指标。task0/1在另一折作为source时，其meta_query仍是获准的外循环训练反馈；不能将“每折probe query封存”误写成“task0/1 query在所有折均未读”。容器SHA覆盖整个HDF5字节，属于溯源核验；probe query行没有数值解码。

所有训练只使用source的五个公共字段；支持demos0..29，外循环query demos30..49，因果obs[t−1]→action[t]且t≥1。未读取初态银行、HDF5私有状态或validation task2/6、held-out task5/8/9及资格分区。

## 固定配置与实际计账

共享3A v3静态模板，Policy可训练1,499,144参数；上下文生成器额外19,789，总生成器1,518,933。新seed2026112301/02/03、零XYZ268接口、冻结公共ResNet18/BN、500次目标Adam3e-4更新及uniform masked七维MSE保持。source B用一步SGD1e-3后的query一阶梯度，C用未适应support/query均值；source Adam每生成器50更新。所有目标初始化均在CPU计算Gω(z)，复制到GPU后才训练。

| 项目 | 本轮实际 |
|---|---:|
| source外循环Adam / 数据梯度 / 生成器VJP | 600 / 4,800 / 2,400 |
| B临时Policy SGD | 1,200 |
| 目标Adam / backward / 缓存特征训练前向 | 9,000 / 9,000 / 13,800 |
| 视觉读出 / 冻结编码器调用 / 图像行（含padding） | 27,600 / 1,504 / 119,280 |
| 缓存角色 / 窗口 / HDF5打开 / 五字段切片 | 18 / 5,964 / 36 / 29,820 |
| source容器SHA / 主进程公共权重SHA及加载 | 10 / 各1 |
| 冻结签名检查 | 6,052 |
| source last50 / target last500 | 12 / 18 |
| 每折probe query前向 / 初态解码 / episode / 物理步 | 0 / 0 / 0 / 0 |

两臂B/C在每个fold/seed使用相同source batch哈希，目标A/B/C使用相同500步batch哈希。18个目标的冻结签名一致：`f6d36cce7c886c095459a9fa47a2a6d38de6b670e0cf07c39834e9b0c56d1570`。独立审计逐张量核对原公共骨干、BN及其他冻结buffer，并验证CPU Gω(z)到目标初始哈希、未出现上下文列/动量为零、零XYZ融合列保持初值且动量为零、每个目标Adam步数500。适应副本未改写SPT生成器。

## 硬件、耗时与验证

启动前GPU0为RTX4090，UUID `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，显存1MiB、利用率0%、无计算进程；真实入口再次检查后启动。FP32、确定性算法、禁TF32/AMP、Torch/BLAS单线程及原内存/时间上限均保持，无抢占或换卡。

训练核心计账339.28秒，主进程墙钟341.26秒；新CPU审计7.33秒。主进程树RSS峰值3.83GiB、审计1.03GiB，均低于8GiB；两折缓存分别1,971,966,060与1,940,477,580字节。主进程PID758480、审计PID760568，均正常退出。CUDA allocated上限8GiB由运行Guard逐次检查；没有把nvidia-smi采样值当作精确GPU峰值。

绑定前135项定向与相关回归通过（22项v2执行测试、113项既有相关测试），另做12项最终边界检查；完整人造训练实际跑满600/9,000更新并在新CPU进程审计7,145项通过。环境与语法检查通过，未跑全量pytest。未来eval包装入口复用已验证的v1 360流程并纳入本轮闭包，已编译，本轮未执行。

真实独立审计不重开source HDF5或初态，0 Policy前向/梯度/优化器更新；读取新30个检查点及一次准入公共权重，复算切片/批次/调用账本、初始化与最终Adam/冻结张量。15,275项核对不是重新执行真实元梯度；其数学正确性继承已冻结适配层测试。

## 绑定、证据与下一阶段

训练和评估绑定各1,031项代码/定义依赖，原v1保持：

- [真实训练绑定v2](../configs/libero-v3-source-abc-train-binding_v2.json)，SHA `a0edb8ec09ff4aa9425025358df3981857dc7fd50778a2a63e62d65ccc2f8ba9`。
- [下一阶段评估绑定v2](../configs/libero-v3-source-abc-eval-binding_v2.json)，SHA `9ab4679da6099c5cd1a95590e224301934cde42ccf2a3102628eee27c870e897`。在独立审计通过之后生成，引用实际18个last500和本轮training/audit/completion。
- [机器证据摘要](evidence/libero-v3-source-abc-step3-training-2026-11-23.json)、[完整驱动记录](../logs/libero-v3-source-abc-step3-20261123-v2/run/pipeline.json)。
- [真实训练](../results/libero-v3-source-abc-no-probe-query-20261123-v2/train/training.json)、[独立审计](../results/libero-v3-source-abc-no-probe-query-20261123-v2/train/independent-audit.json)、[completion](../results/libero-v3-source-abc-no-probe-query-20261123-v2/train/completion.json)。
- [18个目标检查点与初始化/批次清单](../results/libero-v3-source-abc-no-probe-query-20261123-v2/train/target-last500-manifest.csv)、[验证摘要](../logs/libero-v3-source-abc-step3-20261123-v2/verification.json)。原始检查点、账本与日志按存储规则留在持久目录，不纳入Git。

下一步是明确启动已绑定的source task0/1完整闭环360条：3 seed×3臂×20开发初态×2任务，稳定化5步、策略时间0开始、每条≤300步；总物理上限109,800。B对A及C均须净增≥6/120、逐seed不退化且至少2/3 seed严格胜出、单probe退化≤3/60；评估完成并独立审计后才判定。此时尚无任何成功率或“B优于A/C”的证据。

本轮完成到评估绑定准备即止。validation/held-out/资格分区不自动解封，活动SPT未接受、Knowledge未更新、Module未注册；不将source训练审计通过称为完整KECRL或Skill Evolution验证。
