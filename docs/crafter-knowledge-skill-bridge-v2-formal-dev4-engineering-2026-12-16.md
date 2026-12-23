# Crafter 桥接 v2 · dev4 正式 12 根工程交接

本轮交付清单、CPU 执行／恢复器、独立重放及预注册统计。**未签发执行绑定，不开启正式实验。** 实验行为直接调用通过开发门的 dev4 训练、首帧、神经动作、Skill Library 和审计内核；只在新进程的执行作用域中替换允许的根集合，不改历史源码。D 仅在补木槽试用已冻结的旧模块，独立资格不通过才从本槽支持集训练 48 次并重做资格；两次的物理成本分别结账。B/C/D 均为 0.018 学习率、48 次全批量 Adam 冷启，不使用采石先验。沿用 dev4 公开树前支持标签与 witness_v2 任务时钟。

## 中央建单

[非终局清单](../results/crafter-knowledge-skill-bridge-v2/formal-dev4-nonterminal-v1/nonterminal-manifest.json) SHA256 `fd49d4e88b484022c623eb7104336f291098705bd66a6b2ccaa0f4fdf627920d`。协议 12 根均有三个角色，合计 5,376 条：support 1,248（A 384；六槽 864），independent_qualification 4,032（六槽及 A 整链每根各 48），retention 96。保留 A 的库存×旋转×朝向交叉、六槽的扭转×旋转×朝向覆盖、采石后公开续采见证、以及静态首帧。几何与开发四根、非终局其他角色在 seed、scene_id、规范化布局族、首帧四个口径互斥。

中央已授权的上层读取托管终局；以下合并函数无托管文件读取路径，只消费已加载对象：

```python
from experiments.crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1 import (
    generate_nonterminal, merge_for_central,
)

merged = merge_for_central(
    nonterminal,
    composition_rows,          # 288 条 dev4 row 字典，保持每根场景次序 0..23
    composition_first_rgb,     # scene_id -> RGB SHA256
    expected_composition_identity_sha256=approved_identity_sha,
)
```

`approved_identity_sha` 是中央持有的有序匿名身份清单的 canonical JSON SHA（`[{seed_sha256, scene_sha256, family, first_rgb_sha256}, ...]`，字段计算见 `composition_identity`）。必须由独立验签输入提供，不能用刚合并的结果自签。合并函数核验固定配对分母、每层的四朝向、全部 5,664 个场景身份及静态首帧，拒绝任何交叉碰撞；它不写输出。中央把经核验的合并字节、经复核的原 seal 和 12 份 primary 的只读副本放入 SSD 授权暂存区 `results/crafter-knowledge-skill-bridge-v2/formal-dev4-central-inputs-v1/`，避免执行器直连托管目录。暂存文件由中央用 `{path, sha256}`（项目相对路径）引用。

```python
from experiments.crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1 import binding_candidate

proposal = binding_candidate(
    merged_pin=merged_pin,
    composition_identity_sha256=approved_identity_sha,
    knowledge_seal_pin=knowledge_seal_pin,
    primary_pins=primary_pins,   # 键为 12 个桥接根的十进制字符串
    max_workers=4,
    max_attempts_per_unit=2,
    caps=central_cumulative_caps,
)
```

候选函数只读源码与协议元数据，返回 `execution_allowed=false`。中央审查后才能将状态签为 `central_signed_formal_execution`、执行标志置真，并发布执行绑定外部 SHA。输入同时锚定 retained 历史 seal、12 个 primary 精确 SHA、各根两个已选投影 SHA、全角色合并承诺、dev4 源码闭包、分析配置与设备预算。A 不接入知识，B 与 C/D 按科学框架映射原视图；C/D 同一投影。仅看本候选不会打开原生入口。没有在本轮创建正式执行绑定文件。

## 签发后运行约定

预留 48 单元合计 16,416 次试验（环境构造、显式 reset、重建也各预留 16,416）、12,672 次梯度更新、222,336 环境步。D 单元含最多双份补木资格，每额外尝试 48 局、576 步；每单元最多 288 次更新。中央签发累计硬上限时须容纳重启已花成本和未执行单元的最坏预留；分析框架上界仍是 244,224 步、18,432 次更新以及 19,200 次试验。本次生成器及演练不消费原生预算。单元墙钟不高于 900 秒，独立审计不高于 1,800 秒，CPU 进程单线程。

正式入口预期固定中央文件名 `configs/crafter_knowledge_skill_bridge_v2_formal_dev4_cpu_execution_binding_v1.json`。签发后才调用下列命令；续跑用同一 SHA，可以调整并行根数但不能超已签上限。

```bash
scripts/crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh env \
  PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/zl202621/.conda/envs/kecrl/bin/python3.10 \
  -m experiments.crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v1 execute \
  /home/zl202621/kecrl_ssd/KECRL/configs/crafter_knowledge_skill_bridge_v2_formal_dev4_cpu_execution_binding_v1.json \
  CENTRAL_BINDING_SHA256 --workers 4
```

监督器先读取中央绑定并核外部 SHA；在授权、代码、设备预算全部一致后才读取正式暂存副本。每次只并行不同根，同根按签发顺序执行。独立资格进程继承单元文件锁与签发身份；重启不能归档仍活动的 worker。完整单元以不可覆盖的原子回执封存；恢复逐一重验已有回执、权重、两类资格账本和物理计数，只补未完成单元。无完整回执的尝试按已开始操作计保守成本，破损尾部按该单元封顶；累计预留超过许可即停。若技术缺失，不发布正式统计；任务失败保留原分母。

第 48 单元封存后，独立 CPU 进程复算公开首帧、动作、库存谓词、资格、注册和物理计费。配置锁定 A/B/C/D 各层 144 局、每臂 288 局；重采样和符号检验单位为 12 个配对根。两项预注册差 C−B、D−C 报告差值、固定种子 20,000 次按根配对 percentile bootstrap 95% 区间、剔除平局的双侧精确符号检验及 Holm 校正。另报实际冻结调用、梯度节省、训练／资格／终局总物理步、保持前后及遗忘次数；零样本缺失不得用补录或分母调整代替。审计回执不构造环境、不训练。

## 存储说明

迁移后的仓库 `tmp`、`cache` 为旧盘链接。首轮直接调用历史 wrapper 时，这个事实由 pytest 临时目录暴露；该轮临时路径误落旧存储，保留失败回执并停止旧合成尝试，**不作为验收**。未访问旧盘实验、旧正式托管或正式组合文件。新增 SSD wrapper 在原 `scripts/with_storage.sh` 的存储初始化中把缓存和临时路径转入 SSD 证据子目录，保留原脚本及链接。正式入口会强制校验这一包装层，保护进程也拒绝旧路径与托管路径。最终回归和合成验收均使用新且独立的 SSD 命名空间。

## 纯 CPU 验收与归档

最终 17 项回归全部通过，包含 48 单元监督器夹具（封存 4 个后模拟中断，续跑只完成余下 44 个，第三次调用不重复运行或审计）。清单通过 SSD 包装层独立重建，结果与归档逐字节一致。完整合成使用 `79000001–79000012`，不是正式根或托管布局。48 单元、1,152 局均经另进程 CPU 重放，挂载的知识只来自四个开发投影；0 次原生环境构造、0 原生步、0 GPU。执行耗时 552.23 秒，15,840 虚拟试验、94,414 虚拟步、12,096 CPU 更新。该矩阵中实际执行 288 次零更新复用（288 次成功），适配回退 0 次。其胜率与统计仅检验实现，不移入正式主表。

独立回退故障夹具不进入 48 单元矩阵。仅在首次补木扩域资格中让虚拟树不产出：0/48、576 虚拟步，未注册；后续从支持集训练 48 次，独立再资格 48/48、352 虚拟步，方才注册。完整六槽加额外一次探针共 336 局资格，已从两份记录独立重放和计费。两种资格路径均未修改被冻结的旧模块。

| 凭证 | SHA256 |
| --- | --- |
| [17 项 CPU 回归 JUnit](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-cpu-regression-v4.xml) | `adaf572ced769470960222f6415dfb172674cd2ea62eb3d8230cdc396cc07f22` |
| [48 单元合成 seal](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-cpu-synthetic-v2/seal.json) | `adcb33d104e11a76b2404144f1c797eff7b3e2795af137bd86c5fa94eba3c6a7` |
| [合成独立审计及统计](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-cpu-synthetic-v2/independent-audit.json) | `0f81bb0ab29fe0878192b0a3a6d90e6bb08a18afb6bb86dccbf9e5438c7bc4c1` |
| [合成完成回执](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-cpu-synthetic-v2/completion.json) | `ec515fd3c41dd443f051e01fbc46f8dfb214e98a981f6e2fcc967ef7d6d3efe9` |
| [回退故障夹具独立审计](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-cpu-fallback-fixture-v1/independent-audit.json) | `6d64fc2d36a65bdc27400f23ee7a77f476d11153f3eb4a50d87b14a73bcee680` |

[新增文件、全部 SHA 与冻结源码闭包](evidence/crafter-knowledge-skill-bridge-v2-formal-dev4-engineering-index-2026-12-16.json)。

| 新增实现、配置与测试 | SHA256 |
| --- | --- |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1.json](../configs/crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1.json) | `2a630a767ec0ffbe6f690aa69f99dc18fee98e2cec92b3a86bad3d6605b70447` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_analysis_v1.py) | `ba35f29c4597b897d8eb4fdb0faf02cedcf3816e5a19e25413a099889b0ee767` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_audit_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_audit_v1.py) | `ce9273f0a50b4f5f92ceced28025db93188585688729efb85522fe721db08e4e` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_contract_v1.py) | `d2b679e7414e25304d2bcd19383a1d5d512f64bad2736bb413d36b8ca6b29d4c` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_fallback_fixture_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_fallback_fixture_v1.py) | `87b11a58efca1dc951ff1235c1b1f93eeb6ab7b9279ee5e869352bb0320304a3` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1.py) | `a3f40d483a063cc71a1a71187936ee08153803fbc19761cc7814197994de1b85` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_runner_v1.py) | `33b61c64c4fd388e40ea19b92cedf8a208dba7261aa41921fc46b129a9d4c223` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_synthetic_v1.py](../experiments/crafter_knowledge_skill_bridge_v2_formal_dev4_synthetic_v1.py) | `10b999b45ca0cd4fcd6fbff50884c48da33f5aace7d2c338618c75026224d313` |
| [crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh](../scripts/crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh) | `33d399b914e7a5be2092f88d5e00be3e3c8a4228d0b24a34e4fa66973cb877f5` |
| [test_crafter_knowledge_skill_bridge_v2_formal_dev4_v1.py](../tests/test_crafter_knowledge_skill_bridge_v2_formal_dev4_v1.py) | `23211fb8823507315aa3c0e0a423937b69fb1443d5b6f59d6254fabc2eb56578` |
