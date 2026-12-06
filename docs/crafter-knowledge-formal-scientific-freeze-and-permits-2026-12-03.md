# Crafter 正式科学冻结与分阶段许可

本次复核[完整冻结申请](crafter-knowledge-formal-execution-freeze-request-v2-2026-12-03.md)，沿用N30、四臂、8/8/7/7分片、固定知识主终点和预注册统计。原119项源码、配置、原生发行物与申请的12项凭证逐项SHA匹配，原中央裁决及历史文件不改动。真实角色定义须先经独立托管预检，才签发新的完整科学冻结及执行绑定。

## 许可范围与本轮操作

1. **清单准备permit**仅授权可信托管器生成30根×四角色的原生场景定义并检查实际布局/初态指纹；不会构造Crafter.Env或执行环境step。包括final_downstream定义的托管生成，不等同于允许Agent或worker读取该角色。
2. 托管器完成120份角色文件、3,570个场景定义后，新CPU进程核对全部SHA、旋转/镜像规范化几何、development排除、初态和四臂分布。完整科学冻结额外绑定本次中央阶段审计补充源码、测试和本契约，保留原119项闭包。
3. 独立预检通过后签发4份knowledge permit，只含initialization/acquisition/confirmation和本分片根流。固定原生运行时为`/home/zl202621/.conda/envs/kecrl/bin/python3.10`，CPU单线程，GPU不可见；不要使用LIBERO环境的NumPy/解释器替换已绑定运行时。
4. **本轮不启动正式worker**。permit与启动指令分别留证，不能把文件存在解释成自动启动。final和score permit本轮均不签发。

新完整冻结为`configs/crafter_knowledge_formal_science_freeze_v2.json`，执行绑定为`configs/crafter_knowledge_formal_execution_binding_v2.json`。旧`decision_freeze_v2`中的false保持其历史阶段含义，新授权由独立文件表达。阶段注册册为`configs/crafter_knowledge_formal_stage_registry_v2.json`，记录本次签发时的SHA及四份knowledge许可；后续阶段另外留证，不修改这份初始注册册。

## 补齐知识阶段独立审计

原独立评分CLI只接受知识和终局两份seal，因此只能在终局后完成完整审计。为满足“知识封存审计通过后才开终局”，新增中央只读入口，复用已绑定的知识核心恢复、回执、公共观察及成本重放函数。它只读三个知识角色和对应阶段输出，文件访问guard拒绝final_downstream定义与终局输出，拒绝原生构造、执行动作和新探针。

阶段审计要求全部30根状态sealed、四分片8/8/7/7、K0副本与规划视图逐字节一致、实际原子认证谱系可重放、账本完整且不超限。只输出完整性、哈希和费用，不计算主终点内容分数、组间效应或p值，不按知识收益决定是否签发终局。合法未决仍按原协议保留，不作为完整性故障。

知识阶段上限为每根3,796 step、全局113,880 step，显式reset每根299、全局8,970；终局另留每根780、全局23,400 step，两阶段合计137,280。每根知识及终局的活动壁钟合计不超过1,200秒。内部World.reset、构造和受控重建分别计账。

知识阶段结束后先生成全局knowledge seal，再运行新的独立CPU阶段审计。缺根流、技术故障、索引改变、角色越界或超额均拒绝本次终局许可，保留原现场，不能补seed或自动重跑。中央核对该原生审计及外部预期SHA后，才能针对同一knowledge seal另签4份final permit。当前没有生成这些许可，也没有提前生成score permit。

## 统计与预算保持

主对比仍是验证演化减经验更新的根流正确槽覆盖差，分母3，N=30、双侧alpha=0.05、最小相关差异0.20。固定配对t检验df29、95%区间、零方差及技术缺失处理、三个确认性次要比较和Holm/主检验门控，均按已提交分析规约。显著性与效应方向分别报告，零方差的p与区间为null，不切换检验。N30不声称在SD=1、差异0.20下具备80%功效。

普通臂固定清单429 step，验证臂2,509，公共K0的780只记一次。各根/角色/臂的硬计数相加限定全局，不将未用预算转为结果导向补采；0 Policy参数更新、0模型/API预算。知识阶段worker墙钟上限按最大8根设9,600秒，独立阶段审计1,800秒，终局审计评分另受原分析规约1,800秒约束。正式启动前仍检查资源、运行时及全部已绑定SHA。

原189项合成回归、137,280步满额证据和新进程终局审计作为原阶段证据保留。本次新增阶段审计必须以已有30根合成归档在新进程复算通过，且严格不读终局；这些不作为原生实验结果。

结果目录预留`results/crafter-knowledge-formal-v2-native-20261203/`，其中`manifests/`为托管定义，`run/`尚待正式启动创建。全部许可、SHA和签发结果见[签发证据](evidence/crafter-knowledge-formal-scientific-freeze-and-permits-2026-12-03.json)。
