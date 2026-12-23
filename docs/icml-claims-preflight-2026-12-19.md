# 12/19 新实验开发预检与执行裁决

[一页科学计划](icml-claims-plan-2026-12-19.md) · [候选版本和核验摘要](evidence/icml-claims-dev-2026-12-19.json) · [统计与回放](../experiments/icml_claims_v1.py) · [隔离入口](../experiments/icml_dev_preflight_v1.py)

**本轮正式执行规模为零。** 先推进 B 的新知识与配对支持构造，A 只推进独立开发闭环。40 流与 48 根是基于假设的拟议样本量。未签发场景冻结、正式代码冻结或运行许可。旧入口不改，不复用历史许可。

## 只读核对

工作检出为用户指定的 SSD 路径（HEAD e53247b，另有未跟踪的桥接 v2 代码、配置和报告），/data 同名旧检出为 d49d13d。后者缺少 v5 与桥接正式审计，仅读取其按既有哈希验证的旧开发角色索引，新增原始回执保存在 /data 的 logs 下。环境变量来自 SSD 的 scripts/storage_env.sh，cache 与 tmp 均落在 /data。

- [ALFWorld v5](alfworld-v5-formal-results-2026-12-17.md) 的 SSD 全量摘要哈希和仓库 factorial 一致。510 格、在线与终局各 30,600 局，两顺序交互均为零。运行参考 alfworld_kecrl_v5_execution.py 的 prepare/train/seal-train/score/seal-score 和独立 S1。历史 valid_unseen 四楼层继续排除。
- [桥接 v2 正式审计](../logs/crafter-knowledge-skill-bridge-v2/formal-dev4-native-v2/independent-audits-v3/000001/audit.json) 及其 v3 绑定优先于 README 开发状态。12 根 A/B/C/D 各 288 局，成功 0/163/260/270。D 有 **12 次**整批复用资格通过、288 次终局复用调用、0 次适应回退。C/D 的桥接阶段合计为 26,740/27,336 步、3,456/2,880 更新。逐根 C−D 步差全部负。旧 D−C 的 Holm p=.375 不检验非劣。参考 formal_dev4_runner_v3、audit_v3 和 dev4_development_v2 的 qualify_or_adapt。旧入口先采支持再验旧模块，后继前缀又可能随臂变化。新设计两臂均计采样，用同一公开前缀，回退另留独立布局，这两项变化需要新绑定。
- [Crafter 知识](crafter-knowledge-formal-final-results-2026-12-05.md) 仍限 30 根固定执行器、主终点零方差点估计。[LIBERO](libero-v3-cprime-matched-results-2026-12-06.md) 等梯度对照维持原结论。未读取 LIBERO held-out 载荷、旧评分游戏或托管组合布局。

## A 角色和诊断

按 v1 历史角色、v5 Stage 1 封存及公开采集尝试（包括未产生有效见证的楼层）排除。再次检查独立楼层、物体类型与路径后，仅 411/412 五份游戏获 Landlock 读取权限。表中其余数量仅来自 train 目录路径。正式前须独立复核全历史及内容去重，绑定游戏字节和快照，未达到原生资格覆盖时停止，禁止使用评分输入挑选场景。

|角色|楼层及候选游戏数|当前用途|
|---|---|---|
|开发|411×3、412×8|取前三、前二|
|源及训练|413×2、414×3|容器、固定表面|
|知识探针|406×1|仍需有效配对见证|
|资格|416×3、421×5、427×3|每技能三个独立楼层，尚未验证前缀|
|候选终局|417×6、428×3、419×6、430×2|前两层 CounterTop，后两层 Toilet，各取两局|

以 SHA256(2026121901:相对路径) 升序选样。开发入口使用 v5 原生公开前缀，每次 16 个 reset、93 个 probe 步，上限 1,800。411 同楼层三次容器对照和台面见证均成功，错误 Open 守卫由阻挡变放行，只能当一个楼层见证。两条 412 容器源示例送入同族共享 SPT。首轮单种子两臂均 3/3，扩为包含该种子的八个固定初始化后，演化先验 24/24、固定 6/24（两种子全中，六种子全错）。每个演化初始化 2 份源梯度、1 次 Adam 更新，目标零更新。两个完成进程合计 186 步、9 次源更新、18 份源梯度，未合并作独立样本。当前只测公开候选命令选择，没有原子资格、注册或四臂组合成功证据。下一开发门需要新开发楼层的独立资格与闭环，原始资格、候选终局均继续封存。

## B 角色和诊断

桥接 v2 的旧开发、适配冒烟和正式非终局共 9,040 条身份，加 288 个匿名终局承诺。新开发根 2026121901 按相同模板构造 440 条，包括 72 支持、288 资格、48 备用、8 保持、24 开发组合。按环境 seed、场景 ID、旋转镜像归一化 family 与预测首帧 RGB 逐项查重通过。family 含装饰地块，不能据此主张新机制或全新拓扑。原生只运行 wood_open 的 12 条开发支持，核对首帧，公开教师逐动作重计 38/144 步，12 次构造、重置和重建，零学习。没有打开真实新资格或终局。

原 12 根绑定来自旧验证知识，现无 48 份独立新知识绑定。只有另建可追溯探针账本、逐根冻结配对投影、匹配支持数据、审核全部新角色及新旧指纹并用开发运行验证冷适应与两条复用路径，才可进入正式冻结。开发角色生成器没有正式入口。统计模块接受已审计的规范化记录，核对资格前后摘要、逐局步数和独立物理总账，尚无原生逐事件到该格式的独立转换审计。正式报告分开披露扩域、调用及回退。非劣估计针对含回退策略的全体根，不能选出成功复用子集宣称效果。

## 复验

在指定检出执行，先 source scripts/storage_env.sh，隐藏 CUDA，OMP、OpenBLAS、MKL 各一线程，禁写 pyc。合成先行，首批 12 项，补入篡改与 SciPy 独立复算后 17 项。下列开发命令会产生新开发交互，不能用来复算正式结果。

```bash
/opt/anaconda3/bin/python -m pytest -q tests/test_icml_claims_v1.py
third_party/alfworld-v5-20261216/.venv/bin/python -m experiments.icml_dev_preflight_v1 alf
~/.conda/envs/kecrl/bin/python -m experiments.icml_dev_preflight_v1 crafter
```

ALFWorld v5 回归 23 项，Crafter dev4 及 formal_dev4_v1 回归 17 项。桥接路径测试初次未过，改用仓库原有 scripts/crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh 与检出内独立 pytest 临时目录后全过。未跑全仓、GPU 或正式预算。首轮开发各有一次启动失败，A 遇到包默认缓存路径拒止，B 在原生构造前比较承诺时未将身份数组放回完整对象。保持隔离与原承诺，修正后通过。所有尝试均保留。
