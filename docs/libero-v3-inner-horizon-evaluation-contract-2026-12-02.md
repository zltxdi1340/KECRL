# LIBERO K1/K5 四臂480条闭环：评估执行契约

本阶段仅实现评估、纯人造验证与绑定，不启动真实闭环。承接[已完成训练](libero-v3-inner-horizon-training-results-2026-12-02.md)，保留原科学冻结、训练代码、42份检查点、历史协议与SHA。后续未明确启动前，不打开或哈希真实权重、初态、HDF5或原始轨迹。

## 固定矩阵与执行预算

task0/task1两探针 × 2026120101/02/03三seed × A/B1/Ours-K5/C′四臂 × source_initial_0_19二十初态，共480条。每条从第0步初态开始，稳定化5步、策略动作最多300步，最多146,400个环境step；Policy/双相机编码及读出各至多144,000/288,000/288,000次。480次reset与归档、24个已审计last500模型，24次检查点SHA和load；完整权重及冻结状态各48次签名检查（每模型前后各一次）。

全程0训练更新、0反向、0示教HDF5读取、0私有物体坐标。输入沿用固定v3、1,499,144可训练参数、268维内部零XYZ接口；不选择检查点、不改原7D MSE。仅两份source初态银行0..19可数值解码，共40行；保留原初态编号，不配对示教序号。

真实运行使用GPU0既定UUID、FP32、确定性单线程，TF32/AMP关闭。墙钟上限事前设为4,800秒，独立CPU审计另计最多1,800秒。复用竞态安全监督器`libero_process_watchdog_v2.py`，任何异常停止，不自动换卡、重试或覆写。

## 零载荷准备与来源绑定

准备阶段允许读取代码、配置、已完成训练的审计/完成/过程与训练证据JSON。训练JSON作为**受审计SHA认证的元数据**，由[字段投影器](../experiments/libero_inner_horizon_metadata_v1.py)只解释24份target的身份、updates、checkpoint路径/SHA、initial_hash、frozen、batch_hash。loss、source梯度遥测及batch索引仅跳过结构，不数值解码或分析；JSON元数据的整体SHA核对不作为权重载荷读取。

24个SHA必须同时匹配认证的训练元数据与已归档训练证据；不只依赖一份可误抄的路径清单。两份银行路径/SHA/大小从既有split定义复制，准备时不读取容器、重算其SHA或检查数值状态。真正执行时再通过载荷门验证24份权重SHA与500端点，以及银行的容器SHA和选择性读取保证；从不执行pickle/torch方式的整个初态反序列化。

冻结使用`configs/libero-v3-inner-horizon-eval-file-whitelist_v1.json`中的显式文件清单并核验本地import闭包，不扫描仓库目录或Git全量文件。完整保留训练142项依赖；并行新增未引用文件不改变本轮绑定，已列文件改变则拒止。少量训练来源JSON及本阶段人造验证证据使用独立、固定路径的元数据白名单，不混入代码闭包或引用任意历史结果。

## 逐条持久化与严格reset

每条reset前先预留305步；native.step只接受五个零动作稳定化或已准入的单步Policy动作，禁止额外动作及显式render。跨四臂以同probe/seed/initial的公开双相机RGB和关节/夹爪摘要严格零差比较；任何差异都在候选首动作前停止。无渲染有限容差例外。

每条完成后按顺序fsync归档及目录、append并fsync`episodes.jsonl`、更新完成账本与`progress.json`。归档有301帧以内的四项公开观察、300步以内动作/奖励/终止标志，拒绝额外成员与重复成员；不记录私有物体坐标。仅原生success或第300步timeout是完整终点。中断保持所有现场，恢复须新版本绑定，不自动重跑或混合旧三臂归档。

## 独立CPU审计与继续门

新CPU进程不读HDF5或初态银行、不运行Policy前向/梯度/更新，逐条复算480份归档SHA、全部公开帧摘要、严格reset对齐及终止/步数。另只读24份目标检查点，复核身份、初始来源/冻结哈希、完整参数签名，核对480条持久日志与实际操作账本。

主程序与审计器分别实现门值计算。Ours/K5同时相对本轮A、C′满足总体净增≥6/120，三seed均不退化且至少2个严格胜出，每probe净差≥−3/60。输出全部配对赢/输/共同成功/共同失败和逐seed/probe净差。K5−K1另行完整报告，**不参与继续门、不选择候选或检查点**。即使通过，也不自动解封validation(task2/6)、held-out(task5/8/9)、qualification/reserved/final，不更新活动SPT/Knowledge或注册Module。

评估入口：[范围与绑定](../experiments/libero_v3_inner_horizon_evaluation.py)、[主评估](../experiments/run_libero_v3_inner_horizon_eval.py)、[独立审计](../experiments/audit_libero_v3_inner_horizon_eval.py)、[监督入口](../experiments/execute_libero_v3_inner_horizon_eval.py)。[人造测试](../tests/test_libero_v3_inner_horizon_evaluation.py)使用7参数空白头、2×2图像与mock环境，并用实际选择性读取器处理自造50×92容器；真实物理步0。它验证最大包络与工程门，不代表真实技能成功率或真实GPU吞吐。
