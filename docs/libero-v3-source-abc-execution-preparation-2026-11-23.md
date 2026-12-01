# v3 PickPlace source A/B/C：Step2执行准备（2026-11-23）

**Step2完成：四个执行入口、访问/实际调用预算Guard、独立CPU审计及完整人造流程已验证，训练执行绑定已准备。187项定向与相关回归通过。真实source训练、初态解码与360条LIBERO闭环尚未启动；没有新迁移性能结果。**

实施[原科学冻结](libero-v3-source-abc-scientific-freeze-2026-11-23.md)与[执行契约](libero-v3-source-abc-execution-contract-2026-11-23.md)。原1,010项科学依赖、静态模板与既有科研产物保持原字节；训练闭包增加至1,019项代码/定义依赖，并绑定4份本轮验证证据。107项历史产物pin继续仅保留声明，不重开其载荷。source数据、公共权重及未来初态只采用原清单pin声明，首次真实受控读取时才核验容器SHA。

## 落地文件与隔离

- `libero_v3_source_abc_execution.py`：文件/成员/切片白名单，折内6个source50与9个target500屏障，实际梯度/VJP/SGD/Adam及坐标计数、冻结签名、资源预算与一次启动标记。
- `run_libero_v3_source_abc.py`：受控缓存、600次source更新、18×500适应及独立阶段的360条完整闭环入口。没有短预算或人造模型研究CLI选项。
- `audit_libero_v3_source_abc.py`：新CPU进程重建切片/批次/调用账本、检查初始化与最终Adam/冻结张量；另重算360条公开轨迹与配对门。0环境步、0模型前向、0梯度/更新，不声称独立重跑真实梯度。
- `execute_libero_v3_source_abc.py`：仅准备绑定或显式启动一个阶段，父进程另做墙钟/RSS监测；无自动重试或validation/held-out解封。

每折probe文件SHA及数值输入均延后至该折全部6个B/C生成器完成50更新；probe query在该折9个目标模型各500步后才开放。source支持/查询互斥，t=0动作、私有坐标、HDF5属性和旁路读取拒止。目标初始化在CPU计算Gω(z)，完整复制到GPU后才开始适应，供CPU审计精确复现初始哈希。未出现的上下文列及其Adam动量必须保持零；三臂目标batch序列完全相同，目标适应不得改写SPT。

训练绑定为 [libero-v3-source-abc-train-binding_v1.json](../configs/libero-v3-source-abc-train-binding_v1.json)，SHA `cd50b2aee28d7355c8b6d42b5379267a233295dce9a463376b8ea6ca7aa97a32`。它记录Step2绑定准备授权，不表示真实阶段已执行。评估绑定未生成：必须先有真实training/独立audit/completion，再引用实际18个last500另建eval绑定。

## 最终完整人造流程

采用小型空白网络、人造五任务HDF5及模拟环境，保持两折/三seed/三臂和完整调用次数。以下是**最终一次工程验证**的计数，不是研究训练或MuJoCo步数。

| 项目 | 实际值 |
|---|---:|
| source生成器 / 缓存编码模型 | 18 / 2 |
| source外循环Adam | 600 |
| source数据梯度 / 生成器VJP | 4,800 / 2,400 |
| B临时Policy SGD | 1,200 |
| target Adam / backward | 9,000 / 9,000 |
| source last50 / target last500 | 12 / 18 |
| 缓存角色 / 窗口 / HDF5切片 | 20 / 670 / 3,350 |
| HDF5打开 / source SHA / 公共权重SHA与加载 | 40 / 10 / 各1 |
| 冻结签名检查 | 6,052 |
| 模拟完整闭环 / reset | 360 / 360 |
| 模拟策略动作 / 稳定化零动作 / 原生调用 | 108,000 / 1,800 / 109,800 |
| 独立训练 / 闭环审计核对 | 7,224 / 8,217 |

训练、训练审计、闭环、闭环审计是4个不同CPU进程。模拟环境全部timeout，独立继续门如期拒止；validation/held-out及资格分区继续拒绝读取。测试还覆盖私有字段、t0、额外/错误原生动作、超额调用、直接梯度旁路、切片/批次/调用记录篡改、冻结张量/Adam/零XYZ篡改，以及缺少真实训练凭证时eval绑定拒止。

187项含74项本轮执行测试、68项Step1测试和45项相关原实现/读出回归。还用完整空白v3网络验证了实际B/C路由，并重跑Step1的三臂各500步空白适应。未跑全量pytest，未做真实GPU训练或LIBERO episode。环境检查通过：Python3.10.22、Torch2.4.1+cu124、可见2块GPU；这不等于GPU0当前空闲证明，真实入口会重新检查UUID和空闲门。

工程过渡产物v1/v2及日志均保留。核对中修正了字符串排序将query置于support之前的问题，并加独立采样重算/索引测试；新增启动标记测试发现父目录未创建，修正后187项全部通过。上述修正发生在研究载荷访问前，不修改原科学文件或历史实验结果。

## 证据与后续入口

- [机器摘要](evidence/libero-v3-source-abc-execution-preparation-2026-11-23.json)。
- [验证摘要](../logs/libero-v3-source-abc-execution-20261123-v1/verification.json)、[187项测试日志](../logs/libero-v3-source-abc-execution-20261123-v1/tests-bound.log)、[JUnit](../logs/libero-v3-source-abc-execution-20261123-v1/tests-bound.xml)、[环境](../logs/libero-v3-source-abc-execution-20261123-v1/environment.log)。
- [完整人造completion](../results/libero-v3-source-abc-human-20261123-v3/human-completion.json)、[独立训练审计](../results/libero-v3-source-abc-human-20261123-v3/train-audit.json)、[独立闭环审计](../results/libero-v3-source-abc-human-20261123-v3/eval-audit.json)。原始人造输入、检查点与360条归档在同一持久目录，按存储规则不入Git。

后续明确启动Step3时，使用执行契约中的 `--run-stage --stage train`，验证清单为 `logs/libero-v3-source-abc-execution-20261123-v1/validation-paths.json`，另选新的持久日志目录。真实训练与独立审计通过后，才准备并显式启动eval阶段；source探针通过也不自动授权后续分区。

Policy500、稳定化5、现七维masked MSE与LIBERO主线保持。当前SPT只是候选初始化生成器；本轮不接受活动SPT、不更新Knowledge、不注册Module。
