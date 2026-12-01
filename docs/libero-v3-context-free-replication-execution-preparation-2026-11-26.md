# v3新seed source复核：执行准备与训练绑定（2026-11-26）

**新seed执行层、持久全链人造训练及独立CPU审计通过，训练执行绑定已建立；尚未启动真实训练，没有新成功率结果。** 本轮研究数据/权重/轨迹/初态内容及SHA读取、真实更新和物理步均0，研究输出与检查点目录尚未创建。

## 已落地内容

落实[科学冻结](libero-v3-context-free-replication-scientific-freeze-2026-11-26.md)与[执行契约](libero-v3-context-free-replication-execution-contract-2026-11-26.md)，新增四个版本化入口：[访问与计数](../experiments/libero_v3_context_free_replication_execution.py)、[训练](../experiments/run_libero_v3_context_free_replication.py)、[独立CPU审计](../experiments/audit_libero_v3_context_free_replication.py)、[绑定与监督驱动](../experiments/execute_libero_v3_context_free_replication.py)。

实际模型构造、采样、事件和检查点文件名均使用2026112601/02/03，旧seed、额外seed和错误类型在计算/读写前拒止；旧模块全局SEEDS未改。复用原学习算法、缓存、Adam/梯度监测、冻结隔离、排他写入及fsync核心。训练主体、初值核对及两个审计核心函数的AST与原版相同，变动集中在版本/路径、显式新seed准入和绑定谱系，详见[源码核对](../logs/libero-v3-context-free-replication-execution-20261126-v1/compute-core-equivalence.json)。

固定v3共享3A/1408宽、1,499,144可训练参数、内部零XYZ、500次目标适应和原七维MSE不变。两折严格先完成其余四任务的全部六个source last50，再准入probe support；probe query整折切片/前向为0，初态与环境不进入训练。GPU0的空闲门、FP32/禁TF32/单线程、600次source合计与9,000次目标适应预算保持。真实训练仍须后续显式启动。

## 持久合成流程与测试

本轮**228项测试通过**：70项执行层测试及158项科学/相关回归；编译和环境检查通过，未跑全量pytest。CPU验证进程隐藏CUDA，未检查或占用GPU0。测试Guard拒止原研究载荷及其SHA和下载；所有人造HDF5、公共权重和检查点均保存在本轮logs的人造目录。

持久主合成流程使用1,387可训练参数的小型空白网络，实际完成：

| 合成流程实际工作 | 数量 |
|---|---:|
| source Adam / 数据梯度 | 600 / 4,800 |
| 临时SGD / 恒等拉回 / 生成器VJP | 1,200 / 2,400 / 0 |
| 目标策略 / 每策略更新 / 合计更新 | 18 / 500 / 9,000 |
| source last50 / target last500 | 12 / 18 |
| 持久完成记录 / 未完成预留 | 9,600 / 0 |
| 新CPU审计核对 / 恒等初始化核对 | 7,885 / 18 |
| 人造布尔评估身份 / 继续门 | 360 / 未通过，后续分区保持拒止 |

这些是人造数据上的实际学习与检查点审计；其他单元回归另有独立人造/空白网络调用，不计作研究更新，也不计入这张主流程账本。70项执行层测试另覆盖真实空白v3的可训练路由及冻结不变量。

主合成进程PID536771，账本计时808.438秒；逐次更新前后fsync账本使小网络测试仍需落盘时间。新CPU审计PID542580，独立读取30个人造检查点、复算新seed采样索引、身份、初值与源last50对齐、冻结签名、Adam及预算账本；不重新执行数值元梯度。70项测试共815.41秒，158项相关回归6.79秒。

原始证据：[完整验证摘要](../logs/libero-v3-context-free-replication-execution-20261126-v1/verification.json)、[人造训练](../logs/libero-v3-context-free-replication-execution-20261126-v1/human/output/train/training.json)、[独立审计](../logs/libero-v3-context-free-replication-execution-20261126-v1/human/audit.json)、[持久进度](../logs/libero-v3-context-free-replication-execution-20261126-v1/human/output/train/progress.json)。360条是完整人造布尔条目的身份/门控验证，**不是360条物理闭环，也不表示已验证未来真实评估入口**。人造结果不是新seed研究成绩。

## 训练执行绑定

[train-binding_v1](../configs/libero-v3-context-free-replication-train-binding_v1.json)锁定1,086项执行依赖，完整保留原1,077项科学闭包；科学配置SHA`8534b4bb9ac9206943851d4e9aee2c4b4c2cc0c689a8366ea4f8ed0fe5694714`及科学冻结SHA`922cfdcef0cd88e8b0c04192b50a1914a6d48d2135c5f1a88edef5a40c213824`保持。

训练绑定SHA为`456d72f8eee0a0a76bafcbd3809c6059e37a7824e1e814628fe705ca593ded35`。绑定包含本版本代码/测试/契约、[授权范围](../configs/libero-v3-context-free-replication-train-authorization_v1.json)、8份验证文件及持久人造证据引用；不依赖pytest会清除的临时产物。不重新哈希或打开原研究输入，仅从已冻结manifest引用其既有声明。

本轮没有技术中止或自动重试，原配置、历史代码、绑定和结果保留。A/B′/C′旧37/69/55及seed02退化、旧继续门失败不改写；不混入旧成绩、不补seed、不解封validation/held-out/资格，不接受活动SPT、更新Knowledge或注册Module。

## 下一阶段

先检查GPU0空闲及绑定完整性，再显式启动真实训练与新CPU审计。本轮**未执行**以下命令：

```bash
scripts/with_storage.sh /home/zl202621/.conda/envs/libero-kecrl/bin/python \
  -m experiments.execute_libero_v3_context_free_replication --run-stage \
  --binding configs/libero-v3-context-free-replication-train-binding_v1.json \
  --log logs/libero-v3-context-free-replication-training-20261126-v1
```

训练审计通过后另建评估入口/绑定，才可运行360条完整闭环；仍按原继续门判定新队列并停止。准备证据见[机器索引](evidence/libero-v3-context-free-replication-execution-preparation-2026-11-26.json)，[最终文件与依赖完整性](../logs/libero-v3-context-free-replication-execution-20261126-v1/final-integrity.json)另存。
