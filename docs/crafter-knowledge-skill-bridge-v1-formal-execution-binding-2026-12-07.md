# Crafter 桥接四臂正式执行绑定

2026-12-07。依据 a5427eb 的中央科学冻结及单次条件授权，已签发版本化执行绑定。SHA256 为 `e4a6642d2ba78665a45cac3a9e17ceb46504455b08e1cb4ba7e4b8d30e8ca953`。绑定覆盖实际代码、公开 RGB 投影及动作、教师、优化器和固定末点、准入证据、运行时以及独立审核入口。 [中央冻结与授权](crafter-knowledge-skill-bridge-v1-formal-freeze-2026-12-07.md) [机器执行绑定](../configs/crafter_knowledge_skill_bridge_v1_formal_execution_v1.json)

## 知识、布局与执行机制

只读历史输入 37 项，包含 knowledge seal 和 12 根各自的 receipt、index、primary。B 的木镐启动库存为木材 2，C/D 为 1，三臂石镐条目逐根一致。C/D 的木镐与木剑修正确认条目已从封存终局视图核验。正式规划投影只含木镐和石镐，遵循中央投影 SHA。调用前在实际公开库存与可见工作台上判定条件，独立原生硬契约在出动作之前再次检查。A 使用同架构的公开观测和目标条件网络直接执行。

四类角色定义共有 4,704 个旋转镜像规范化唯一布局，种子和场景身份均互斥，根内四臂按同一场景配对。终局每根 12 个木材阈值见证和 12 个跨材质布局，标准链由采木、制木镐、采石和制石镐构成。终局固定 24 步，公开初态校验按实际渲染 SHA 完成。 [开发](../configs/crafter_knowledge_skill_bridge_v1_formal_development_layouts_v1.json) · [资格](../configs/crafter_knowledge_skill_bridge_v1_formal_qualification_layouts_v1.json) · [组合](../configs/crafter_knowledge_skill_bridge_v1_formal_composition_layouts_v1.json) · [保持](../configs/crafter_knowledge_skill_bridge_v1_formal_retention_layouts_v1.json)

B/C 同一根的同一 SPI 采用相同固定初值，独立适应 48 次更新。D 合并已完成的木材与近距石料开发支持，K=0、64 次联合 BC，先验只供后续兼容需求。D 的木材补料请求可按公开契约命中原木材 Module，原 SHA 与零梯度计费随请求导出。各臂共用每根上限 5,088 步、384 次更新、400 次试验和 900 秒。构造、reset、重建分列。资格每候选在独立进程用 48 个未见布局、12 步、零更新及 Wilson 下界 0.80 硬门。回执落盘经独占链接与 fsync，已替换预检失败的末端计数器写法。 [正式入口](../experiments/crafter_knowledge_skill_bridge_v1_formal_runner.py) [独立只读审计与预注册评分](../experiments/crafter_knowledge_skill_bridge_v1_formal_audit.py)

## 绑定前验收

- 两个独立 CPU pytest 进程合计 23 项通过。新测试走过四臂同一生产调度与调用回执，另对 48 个根臂账本模拟达到 244,224 物理步、18,432 次更新及 19,200 次试验的完整包络，并验证超限拒止。CPU 合成新增原生构造、原生步和 CUDA 上下文均为 0。初次合跑遇到旧 PyTorch 测试重复设置线程池，失败 XML 保留，按进程边界拆分验证。 [合成验收绑定](../logs/crafter-knowledge-skill-bridge-v1/formal-cpu-acceptance-v1.json)
- 分离的原生 CPU 开发根 2026120991 未读正式角色定义。8 对 B/C 参考路线均成功，B 每对比 C 多 2 步。木材、石料冷启动及迁移在开发资格检查中各为 48/48。重用木材 Module 在另一个请求下 8/8 成功且 0 更新。开发总计 882 步、256 次更新、7.66 秒，归档 SHA 为 `cfd850c2e1605f1deaa708639b2cdab14a67531c03fd31e930ac5164c3bfa51d`。 [原生开发记录](../logs/crafter-knowledge-skill-bridge-v1/formal-calibration-v1/completion.json)

## 启动与归档

实际执行要求指定 UUID 的物理 GPU0 空闲，显存 ≤512 MiB、利用率 ≤5%、无活跃计算进程。运行时 FP32，关闭 TF32，确定性单线程。执行目录为三个桥接前缀下的 `formal-v1/`。通过门禁后由入口独占创建启动回执，再访问正式场景载荷。只允许一次正式启动，无自动重试。

启动使用绑定解释器与 `scripts/with_storage.sh`，设备为 `CUDA_VISIBLE_DEVICES=GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，并设置 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`PYTHONDONTWRITEBYTECODE=1`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。执行子命令为 `python -m experiments.crafter_knowledge_skill_bridge_v1_formal_runner execute <绑定 SHA>`。

完整封存后以隐藏 CUDA 的新 CPU 进程运行 `python -m experiments.crafter_knowledge_skill_bridge_v1_formal_audit <绑定 SHA> <终局 seal SHA>`，上限 1,800 秒。统计采用 12 个配对根，固定随机种子 20261207、10,000 次 PCG64 根级 bootstrap 与线性百分位区间，报告 C−B 和 D−C。无合格策略和预算耗尽保留原分母，技术中断阻断完整确认报告。
