# LIBERO v3 C′-Matched 等源数据梯度算力结果（2026-12-06 启动，12-07 完成）

300 条完整闭环均通过独立 CPU 审计。对齐 60,000 次源数据梯度后，C′-Matched 在 validation 达到 **94/120**，在 held-out 达到 **89/180**。R 分别为 96/120 和 73/180。两区合计 C′-Matched 为 **183/300**，R 为 **169/300**，原 C′ 为 **134/300**。原 validation 继续门仍为未通过。 [协议](libero-v3-cprime-matched-protocol-2026-12-06.md) [评估完成回执](../results/libero-v3-cprime-matched-20261206-v1-eval/eval/completion.json) [配对统计总表](libero-v3-final-statistical-summary-2026-12-06.md)

| 分区 | 原 C′ | C′-Matched | R | R−C′-Matched | 分层 95% CI（百分点） | 精确 McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 71/120 | 94/120 | 96/120 | +2/120 | −7.50 至 +10.00 | 0.8714 |
| held-out | 63/180 | 89/180 | 73/180 | −16/180 | −17.78 至 −0.56 | 0.09291 |
| 两区合计 | 134/300 | 183/300 | 169/300 | −14/300 | −11.00 至 +1.67 | 0.2313 |

C′-Matched 相对原 C′ 在两区共净增 49/300（+16.33 个百分点），分层 95% CI 为 +10.33 至 +22.33 个百分点，精确 McNemar p = 1.386e−5。其中 validation 净增 23/120，held-out 净增 26/180。延长联合预训练在本矩阵中消除了 R 对原 C′ 的总体领先。held-out 上 C′-Matched 的点估计更高，分层区间排除零，未分层区间（−18.33 至 +0.56 个百分点，差值按 R 减 C′-Matched）跨零，精确 McNemar 也未低于 0.05。该比较为事后对照，算力口径是源数据梯度次数。

| 任务 | 原 C′ | C′-Matched | R | R−C′-Matched |
| --- | ---: | ---: | ---: | ---: |
| task2 | 36/60 | 43/60 | 55/60 | +12 |
| task5 | 14/60 | 27/60 | 22/60 | −5 |
| task6 | 35/60 | 51/60 | 41/60 | −10 |
| task8 | 33/60 | 23/60 | 32/60 | +9 |
| task9 | 16/60 | 39/60 | 19/60 | −20 |

差异具有明显任务分化。C′-Matched 在 held-out 的净优势主要来自 task9，task8 仍落后于两个基线。合计 300 个配对中，R 对 C′-Matched 胜 52、负 66、共同成功 117、共同失败 65。逐种子结果、共同成功的步数及两套区间见总表。 [机器摘要](../results/libero-v3-final-statistics-20261206/summary.json)

## 执行核验

- 显式白名单锁定 224 个依赖。12 项定向测试通过。新 CPU 进程分别通过 26,045 项人造训练审计和 4,900 项人造评估审计。满额模拟包含 6,000 次源外更新、60,000 次源数据梯度、7,500 次目标适应、3 个第 200 步权重签名匹配及 300 条闭环共 91,500 模拟物理步。人造流程使用零研究载荷和零真实环境步。 [人造审计](../logs/libero-v3-cprime-matched-20261206-v1/synthetic.json)
- 单次真实训练完成 6,000 次源外更新、60,000 次源数据梯度和 7,500 次目标更新，共封存 3 份 last2000 与 15 份 last500。三颗种子第 200 步权重张量 SHA 均与原 C′ 匹配。GPU0 主进程耗时 1,107.76 秒，独立 CPU 进程耗时 6.92 秒，通过 30,923 项核对。训练初态读取和物理步均为零。 [训练执行回执](../logs/libero-v3-cprime-matched-20261206-v1/train-real/pipeline.json) [训练审计](../results/libero-v3-cprime-matched-20261206-v1/train/independent-audit.json)
- task9 的偏移来自原恢复审计。用户另行授权 task5、task8 的一次性资格编码扫描，作为评估前置准备。两库分别扫描 17,351 与 17,441 个资格编码字节以定位获准范围，资格行数值解码、哈希、缓冲留存和公开观测生成均为零。预检仅为 20–39 行生成逐行哈希，整容器 SHA 和 reserved 行读取为零。两项边界测试通过。正式评估使用冻结的偏移直接读取 20–39 行。 [单独准备绑定](../configs/libero-v3-cprime-matched-offset-scan-binding_v1.json) [偏移与扫描凭证](../logs/libero-v3-cprime-matched-20261206-v1/offset-preparation-v1/task5-task8-offsets.json)
- GPU0 / EGL 1 完成 validation 120 条与 held-out 180 条。新增 59,660 个物理步，其中 1,500 步为稳定化。评估零 HDF5、零参数更新、零额外渲染。独立 CPU 审计通过 4,900 项核对，所有 300 条 reset 摘要与原档案一致。评估和审计墙钟分别为 2,100.69 秒和 28.61 秒。 [评估绑定](../configs/libero-v3-cprime-matched-eval-binding_v1.json) [评估审计](../results/libero-v3-cprime-matched-20261206-v1-eval/eval/independent-audit.json) [执行回执](../logs/libero-v3-cprime-matched-20261206-v1/eval-real/pipeline.json)
