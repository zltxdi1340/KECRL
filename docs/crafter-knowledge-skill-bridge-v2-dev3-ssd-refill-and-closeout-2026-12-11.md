# Crafter development-v3 · SSD 补木校准与正式收口

已在 SSD 补写[原生 witness_v2 结果](crafter-knowledge-skill-bridge-v2-dev3-native-witness-v2-results-2026-12-11.md)，报告 SHA256 `aab381d1bfab9ddb93e77f48ae1e503c31169c6392e8d50d855f482b94f1250f`。原 16 单元、384 局、独立审计和中断账保持原字节。原生 A/B/C/D 为 0/52/91/69；C−B 为 +39，D−C 为 −22，开发门未通过。

## SSD 纯 CPU 校准结果

在相同 1,888 项开发布局身份、原任务时钟和原物理步上限下，四个候选分别完成 16 单元、384 局、进程独立资格和进程独立审计。均在隐藏 CUDA 的确定性 FP32 单线程 CPU 上执行。只读使用四根经原 seal、回执、索引及 primary 验签的开发投影。未用第 5–12 根知识原文或任何正式终局数据调参。三项定向回归通过。

| 候选 | 改动 | 冷启 / 先验 / 迁移 Adam 学习率 | 虚拟试验 | CPU 更新 | 虚拟步 | 汇总墙钟秒 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [v1](../experiments/crafter_knowledge_skill_bridge_v2_dev3_refill_v1.py) | 公开邻格及一步接近树的描述 | 0.018 / 0.018 / 0.010 | 5,280 | 4,288 | 31,783 | 71.03 |
| [v2](../experiments/crafter_knowledge_skill_bridge_v2_dev3_refill_v2.py) | 将新特征缩到远树与可见的续行格 | 0.018 / 0.018 / 0.010 | 5,280 | 4,288 | 31,687 | 69.65 |
| [v3](../experiments/crafter_knowledge_skill_bridge_v2_dev3_refill_v3.py) | 窄特征不变，降低通用冷启和迁移学习率，更新配额不变 | 0.014 / 0.018 / 0.006 | 5,280 | 4,288 | 31,735 | 68.42 |
| [v4](../experiments/crafter_knowledge_skill_bridge_v2_dev3_refill_v4.py) | 仅在公开库存缺木、已采石且有木镐的远树情境启用新特征；只在支持期加同标签公开库存变体 | 0.018 / 0.018 / 0.010 | 5,280 | 4,288 | 31,745 | 68.62 |
| 合计 | 四轮各 384 局组合；另有资格、保持、支持 | — | **21,120** | **17,152** | **126,950** | **277.72** |

首轮首次启动在重复设置 Torch 线程时被拒，发生在训练之前，0 试验、0 更新、0 步。更正入口后保留首次输入记录，重新启动。上述成本是合成试验和 CPU 更新；**新增原生构造、原生环境步、GPU 更新均为 0**。原生 dev3 仍是 5,283 次试验 / 4,288 次更新 / 31,356 步（含中断）；dev2 和 recovery01 保持冻结上界 5,680 / 4,672 / 35,738。原生 dev3 剩余 1,117 次试验，无法为又一整轮 5,280 次试验的清单预留；不得以新目录重置原生累计账。

四轮独立审计一致，以下为**每轮**胜数：

| 臂 | 阈值见证 /48 | 跨材质 /48 | 总胜 /96 | 根序胜数（每根 /24） |
| --- | ---: | ---: | ---: | --- |
| A | 0 | 0 | 0 | 0, 0, 0, 0 |
| B | 38 | 14 | 52 | 15, 13, 12, 12 |
| C | 46 | 45 | 91 | 24, 21, 23, 23 |
| D | 46 | 45 | 91 | 24, 21, 23, 23 |

C−B 逐根为 `[9, 8, 11, 11]`，净增 +39/96，4 根非负、4 根严格胜出。D−C 为 `[0, 0, 0, 0]`，净增 0/96，4 根非负、0 根严格胜出。四轮各有 72/72 根臂槽通过，每槽 48/48、四预置朝向、零硬违例；D 跨 SPI 执行 96/96 次 `wood_open → wood_refill`，每根 24 次，96 次都成功，合计 432 虚拟步；动作权重与原注册 Module 一致，调用梯度更新为 0。第三根 D 在 v1/v2 合成回执中对齐原生索引 36、44：公开接手树分别在 `(0,-3)`、`(0,3)`，采石都用 4 步，补木都用 3 步。原生同两组冻结轨迹先横移，采集前耗尽剩余 8 步。这只证明新候选在对应合成接手成功；历史合成本来也能通过，未证明新候选已修复原生 Policy，亦未做原生重训来区分训练或执行差异。

**没有候选通过开发门。** C 超窗口 5 胜，D 距窗口下限 1 胜，D−C 缺 8 胜和两根严格胜出。C/D 每轮 96 对终局的完整动作序列均逐局相同，仅重新定价公共时钟不能区分它们。原生结果亦不能只靠修复第三根 D 过门：即使该根从 0 变为 24，其余不变，D−C 也仅 +2。下一步如获批准，应先独立冻结能让先验迁移或零更新扩域带来可观测动作差异的未见开发场景，并预先验证两种机制路径均在物理预算内；不要继续用同轨迹调门或改变分母。

| 合成轮 | 独立审计 SHA256 | 单元封存 SHA256 |
| --- | --- | --- |
| [v1](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-ssd-refill-v1/independent-audit.json) | `ecbdbf77c1b772b2903585b8f410f28c2dda89f027af5763a52d5720c99882b5` | `e51314c6c712862a0bad9dcd669da35d893bf818aea5afc5bc691940bd609fbd` |
| [v2](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-ssd-refill-v2/independent-audit.json) | `c6ab6b39d5d29715ab0191e43b53eec6e9ad14de9e8aa770a209458db6094472` | `864ee68498110aff3b550267682632d45e6f2f1521762f557449280758ae4065` |
| [v3](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-ssd-refill-v3/independent-audit.json) | `ca5665666d52308d74849cb53e2e2ca3532866be1653866754bab9f856d22b55` | `2cb7b847e09f61ed467332579e23c1085fed96505c9bb0e7e77bb5f056f63056` |
| [v4](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-ssd-refill-v4/independent-audit.json) | `4ca4b7c3182bd1f569b4e4fdf64af9e00572ef0a44c2462f0e2ff99169257e36` | `31b0e3155f4c80694bc075066bcc365789cc9eac536ef7326941fa3050dd037f` |

[三项定向回归 JUnit](../logs/crafter-knowledge-skill-bridge-v2/development-v3-cpu-ssd-refill-regression-final.xml) SHA256：`97a4504084c34c5b0a71ba1f38b03c7eb0d426db3e4e8f9e324e3cd0e9e15112`。各轮的 `*-inputs-v2.json`、后续候选的 `*-variant.json` 和目录内的 `candidate.json`、`completion.json`、`units.json` 一并保留。

## 知识恢复与 12/13 准入状态

已读[中央 SSD 重建许可](crafter-knowledge-ssd-reconstruction-authorization-2026-12-11.md)及[机器配置](../configs/crafter_knowledge_formal_ssd_reconstruction_permit_v1.json)（SHA256 `91351d831c3d179f77a29f6ebdc1fe340776c4f1b9cc7fbfc60cda3ea2efd2ea`）。这是条件许可，`ready_for_execution=false`。旧 30 根知识 seal 在 SSD 上原样验签为 `c906c72b90f1847d431021c404dc892618861ae3043d5afb01c6f012d7b86003`。前四根的 receipt/index/primary 均验签；12 根预期 primary SHA 来自桥接科学框架，与机器许可逐根一致，原 receipt/index SHA 来自归档索引。第 5–12 根 primary 在许可指定的 SSD 历史位置缺失，未重建。

| 阻塞输入 | 原 SHA256 |
| --- | --- |
| 原生清单承诺 `manifests/commitments.json` | `2ccac34db264d281012b2f25b80c8a60ed1a41cf0d338598c7a3c38d4c44f9a9` |
| 原源码闭包 `source-closure.json` | `ec9364f3321cde84f2c09b8f3e2d15b8688fc39e682c95d426c5c6df346fdbdb` |

两份冻结开发排除集（v7 `execution-preflight-v7.json`、原子预检 `preflight.json`）也不在 SSD 原引用位置，不能直接按冻结生成器复原上述输入。冻结整包入口还会生成 30 根、含终局的全角色清单，超出此次只重建 8 根知识的权限。原 seal 引用 30 根含实测墙钟的回执；重跑不应替换旧 seal 或伪造旧回执。恢复办法是由可信 SSD 副本补齐原始承诺、闭包及其依赖，优先直接恢复原 primary 链；确需运行时才准备版本化 SSD 入口，对第 5–12 根逐根从批准的三个知识角色重建，每根至多一次并逐字节验签 primary。原 seal 与 12 份 primary 同时通过独立核验后仍需新桥接绑定。

本轮未启动知识恢复或正式运行，未查询或占用 GPU0/GPU1，未接触正式终局或中央托管目录，未访问旧盘，未改共享核心和已封箱产物，未执行 Git 写操作。**12/13 的当前收口是开发门失败与恢复输入缺件，不是正式实验完成。** 在两个门都通过、中央另签之前，正式 12 根继续封存。
