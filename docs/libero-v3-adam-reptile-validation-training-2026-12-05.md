# LIBERO Adam-Reptile validation 训练与独立审计

五个源任务和两个验证支持集已按冻结流程处理。物理 GPU0 / EGL 1 的训练阶段耗时 691.32 秒，独立 CPU 审计耗时 10.86 秒。9 份源 last200、24 份验证 last500 和 C′/W 的 420 个前缀签名全部通过，共 29,610 项核对。两个验证任务从相同的 CPU 版本共享先验各自适应。 [冻结方案](libero-v3-adam-reptile-validation-plan-2026-12-05.md) [独立训练审计](../results/libero-v3-adam-reptile-validation-20261205-v1/train/independent-audit.json)

| 训练账目 | 实测 |
| --- | ---: |
| 源外更新 | 1,800 |
| 临时 Adam | 78,000 |
| 源数据梯度 | 88,200 |
| 目标更新 | 12,000 |
| 物理环境步 | 0 |
| 初态读取 | 0 |

源端点依次经过 fsync 和 SHA 核对。全部九份完成后才读取 task2/task6 获准的示教成员和时间切片。两个验证 HDF5 容器整文件哈希为零，验证 query、资格与 held-out 保持封存。

| 源遥测中位数 | R | W |
| --- | ---: | ---: |
| 20 步净位移 | 1.3945 | 1.2635 |
| 20 步累计路程 | 2.7260 | 2.6226 |
| 五任务合力保留比 | 0.4267 | 0.4381 |
| 实际外更新范数 | 0.1478 | 0.1397 |

遥测来自既有前向和更新。首末步损失分别取不同批次的更新前读数。 [遥测归档](../results/libero-v3-adam-reptile-validation-20261205-v1/train/telemetry-summary.json)

签发前验证覆盖 15 项定向测试、21,525 项人造训练核对、11,329 项人造评估核对和 146,400 个模拟物理步。合成训练发现微型模型深拷贝时读出计数器失去共享，修复测试夹具后通过。合成评估中的初态 ZIP 成员名也已修正并重验。真实训练只执行一次。 [科学冻结](../configs/libero-v3-adam-reptile-validation-freeze_v1.json) [训练绑定](../configs/libero-v3-adam-reptile-validation-train-binding_v1.json)

评估绑定已签发。首次评估空闲预检在 GPU0 发现另一计算进程，发生于创建评估启动标记之前。该次预检的真实初态读取、物理步和评估轨迹数均为零。该记录不提供闭环效应或继续门结果。 [评估绑定](../configs/libero-v3-adam-reptile-validation-eval-binding_v1.json) [预检日志](../logs/libero-v3-adam-reptile-validation-20261205-v1/real-pipeline.log)
