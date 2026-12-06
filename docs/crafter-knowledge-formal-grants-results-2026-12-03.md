# Crafter 完整科学冻结与知识阶段许可签发结果

**已签发完整科学冻结、正式执行绑定和四份knowledge permit；正式worker尚未启动。** N30、8/8/7/7、137,280 step及原主终点保持。final_downstream执行和score permit仍未签发，不能仅凭knowledge seal自动开启终局。

## 已签发文件

| 文件 | 用途 |
|---|---|
| [science_freeze_v2](../configs/crafter_knowledge_formal_science_freeze_v2.json) | 完整设计、统计、原119项闭包、中央补充3项源码/测试/契约和清单承诺 |
| [execution_binding_v2](../configs/crafter_knowledge_formal_execution_binding_v2.json) | 原生v2、精确角色清单和分析规约的执行绑定 |
| [stage_registry_v2](../configs/crafter_knowledge_formal_stage_registry_v2.json) | 本次签发的独立SHA、四个knowledge许可、后续许可未签发状态 |
| [manifest_preparation_permit_v2](../configs/crafter_knowledge_formal_manifest_preparation_permit_v2.json) | 可信托管器四角色场景定义的生成与几何预检 |

执行绑定SHA为`643c544b3fa27e4d6dc0fbeac89992f168d34e9e1e86b3b08d2ea8db942742ae`。四份`crafter_knowledge_formal_knowledge_permit_shard{0,1,2,3}_v2.json`及其SHA均在注册册中，分别只允许本分片initialization/acquisition/confirmation。旧中央参数冻结中的false保留为历史阶段记录，不覆盖旧字节；当前许可以新绑定和独立注册册为准。

## 复核与托管结果

原申请12项凭证和119项源/配置/原生发行物SHA全部匹配；原189项回归XML为零失败、零错误、零跳过，两个已归档合成审计除耗时外逐字段一致。原137,280 step满额证据及超额拒止记录保留。

托管器在独立准备permit下生成30根×四角色共120份原生角色文件、3,570个场景定义，存于`results/crafter-knowledge-formal-v2-native-20261203/manifests/`。全新CPU进程复算各文件SHA、角色/根流身份、旋转镜像规范化几何、初态指纹、development排除和四臂配对分布，全部通过。清单承诺SHA为`2ccac34db264d281012b2f25b80c8a60ed1a41cf0d338598c7a3c38d4c44f9a9`。

托管预检包括final角色定义，范围仅限可信托管侧，不授权Agent或普通worker提前读取final_downstream。这里验证的是预提交场景定义的几何，不是已采集的原生实验结果。全程未构造Crafter.Env，原生step、Policy更新和模型/API调用均0。

## 知识阶段审计补充

原评分CLI需知识与终局双seal，因此增加独立的知识阶段只读审计。它在新CPU进程重放原30根合成知识归档，不读final_downstream或终局输出、不计算知识正确性组间效应或p值。补充18项测试通过，含原生构造拒止、分片许可、终局提前读取拒止和无效seal拒止。

初始补充测试发现Python 3.10的Path.open绕过单纯io.open拦截；已改为直接覆盖Path.open后重验18项全部通过，初始失败日志保留在`logs/crafter-knowledge-formal-central-freeze-20261203-v2/tests.log`。所有真实场景定义生成和许可签发均发生在修复验证之后，原119项文件未修改。

知识阶段费用上限113,880 step，终局另留23,400，合计137,280。知识阶段审计必须确认全部30根完整sealed、索引与真实物理账本一致、K0副本及核心认证谱系可恢复；科学未决保留原分母，不以收益高低作为放行条件。任何技术故障或缺失都保留现场并阻止本次终局许可。

## 交接顺序

1. Crafter执行专线按注册册和`logs/crafter-knowledge-formal-central-freeze-20261203-v2/knowledge-worker-commands.json`领取四份knowledge许可。该JSON已生成准确参数和外部预期SHA，**命令本轮未执行**。使用绑定的`/home/zl202621/.conda/envs/kecrl/bin/python3.10`、GPU不可见、每worker一线程，不替换为LIBERO环境。
2. 知识阶段四分片运行结束后生成全局knowledge seal，保留30根终止记录；新CPU进程运行`experiments.crafter_knowledge_formal_central_authorization_v2 --stage knowledge-audit --output <新审计文件>`，仅审计前三角色，墙钟上限1,800秒。
3. 中央复核同一原生knowledge seal和独立阶段审计SHA，再另行签发final permit。当前final许可列表为空；评分许可同样为空，须待终局封存后另外签发。

完整阶段契约见[科学冻结与分阶段许可](crafter-knowledge-formal-scientific-freeze-and-permits-2026-12-03.md)。机器证据及全部独立SHA见[签发记录](evidence/crafter-knowledge-formal-scientific-freeze-and-permits-2026-12-03.json)。本轮没有正式知识或下游效应结果，没有修改原统计方法、继续加样本或自动启动实验。
