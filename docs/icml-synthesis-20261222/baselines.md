# Mars v13｜经典与近期方法怎么比

2026-12-22 · [原设计](design.md)的候选补充 · 未实施论文复现，未变更冻结实验

现有五臂包含主方法、固定单位信息计数、简单失败归因、只复用或停、公开脚本。后四项都是为本问题设计的控制。它们检验捷径和组件作用，单靠这些对照无法回答已有的技能练习或实验选择方法能不能同样做到。

## 1　建议优先补的三个比较

| 文献与原问题 | Mars 中的可比版本 | 结果能说明什么 |
|---|---|---|
| [BEMPS，NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/5a7b238ba0f6502e5d6be14424b20ded-Abstract.html)。以严格恰当评分的期望改善选择样本，含平方误差 | **预期 Brier 降幅**。用公开开发状态分布估计每个可行方案对未来预测误差的改善，按过门概率折算，在同一硬预算内择优 | 最接近独立评分目标的竞争者。检验面向环境解释的信息增益是否比直接面向预测的选择更有效 |
| [Practice Makes Perfect，RSS 2024](https://www.roboticsproceedings.org/rss20/p040.pdf)。EES 估计技能能力、外推练习改善及对未来任务成功的影响 | **任务成功导向的练习选择**。将完成合规取证当作任务，使用共同的公开任务分布和学习记录，比较选择不同技能后预计能完成的检查。独立说明改编的任务目标和单轮限制 | 检验只考虑练习能解锁多少有效执行机会，能否替代对不同证据价值的判断 |
| [Deliberate Practice，IROS 2026 Workshop](https://www.merl.com/publications/TR2026-147) · [论文](https://arxiv.org/abs/2608.13415)。原方法考虑掌握所需时间、解锁计划的累计回报及预算分配 | **预算内最大化可完成检查数**。枚举现有窗口可执行的完整计划。允许不练。使用真实预算、资格要求与失败成本。每项有效检查同值，不能使用隐藏答案 | 近期最接近的预算分配竞争思路。固定四步练习、一次选一个技能时，原多计划优化空间退化。与上一行若代数相同，只报一条改编基线，不能标成完整复现两篇论文 |

**优先级。** 若只能增加两项有文献依据的比较，先做预期 Brier 降幅与预算内最大化可完成检查数。若后者和已有臂完全等价，公布等价条件，保留预期 Brier 与下节的纯信息增益。现有计数臂还包含能力奖励和软成本惩罚，不能直接把它改名叫 EES 或 Deliberate Practice。

## 2　经典控制和近年相关工作

- **均匀随机。** 从当前可行的非暂停计划中按预设随机种子均匀选择。无可行计划时停。另报窗口前预测作为零投入参照。只用来给出基本参照，不替代强方法。
- **信息增益。** [ABCD-Strategy，AISTATS 2019](https://proceedings.mlr.press/v89/agrawal19b.html) 研究有限干预预算下针对特定因果结构的实验设计。Mars 可以对同一问题图比较 q × 信息量之和减环境步成本，以及每步期望信息量。两者属于通用信息准则和本方法消融，不能写成 ABCD 原算法。
- **能力进步。** [CURIOUS，ICML 2019](https://proceedings.mlr.press/v97/colas19a.html) 通过绝对学习进步安排课程。v13 可用既往同剂量练习的平均命中率变化绝对值排序，固定平局与预算处理。这里是能力优先启发式，不包含原作的多目标价值网络、事后经验学习和完整课程。单纯设认知权重为零也可能因软成本导致恒停，须报告实际选择分布。
- **预测导向。** [EPIG，AISTATS 2023](https://proceedings.mlr.press/v206/bickfordsmith23a.html) 选择对目标分布预测最有信息的查询。若算力允许，在相同开发参考分布上比较预测熵降与 Brier 降幅。[Causal-EPIG，ICML 2026](https://proceedings.mlr.press/v306/gao26i.html) 面向潜在结果和条件平均处理效应，当前实验预测制作结果，没有估计条件平均处理效应，引用其目标对齐思路即可。
- **近期因果探索。** [GO-CBED，TMLR 2026](https://arxiv.org/abs/2507.07359) 学习面向指定因果量的多步实验策略。[Curious Causality-Seeking Agents，NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/e21c92a1661709c3caf21fdd958bac99-Abstract-Conference.html) 研究随情境变化的因果关系和干预。两者与本轮的单窗口、固定世界及需先取得技能资格的约束不同。适合正文比较问题设定，不按名称硬移植。
- 更早的思路见 [Roy 与 McCallum，ICML 2001](https://groups.csail.mit.edu/rrg/papers/icml01.pdf)，选择预期降低未来错误的查询。[Plan2Explore，ICML 2020](https://proceedings.mlr.press/v119/sekar20a.html) 和像素世界模型可用于讨论探索方法。若本稿不主张端到端探索优势，不以重训整套视觉控制器为当前任务。

## 3　怎样公平改编

所有选择器共用谓词状态、局部图、问题候选、任务分布、技能学习记录、资格门、配对随机数和最坏 36 步上限。只替换决定选哪个计划的准则。对无原生暂停机制的方法，预先写清无正预期收益时停、空菜单停和破平顺序。报告实际环境步和推理耗时。当前比较针对选择规则，不能推断哪一整套外部智能体更强。

**预期 Brier 降幅。** 先锁定双方都能访问的开发参考分布 R，与独立评分身份分离。对每个可行计划 a，在当前局部假设后验上枚举可能的有效观测向量 z，计算假设性更新后的预测 p(z,u)。二值预测 p 的模型内期望 Brier 为 p(1−p)。使用下式作为本项目的适配准则，记 V(p)=p(1−p)。

$$
G(a)=q_a\,\mathbb E_{u\sim R}\big[V(p(u))-\mathbb E_{z\mid a,\,有效} V(p(z,u))\big].
$$

这里沿用受控工坊假设，过门后可取得全部指定配对，失败无新证据。若只取得部分配对也可能更新，必须把失效和部分结果放进 z 的联合分布，不能再乘一次 q。按 G 最大选择，同分选预期费用低者，再按规格身份。零改善可停。只在硬预算内比较，不直接将 Brier 与 bit 相加。不得将独立终局状态清单、标签或实测未来资格结果用于计划选择。另报告单位成本版本时应事先确定主次。

**预计可完成检查数。** 在每个目标只对应一次有效检查、各任务等权、控制器过门后可靠、无替代路线且一次只能选一项的简化条件下，该准则为 q × n。若问题有不同的公开任务出现频率，则以固定任务概率加权。若复用和练习对应同一任务，应计算相对已有实现的增量，避免重复记功。练习时间和资格开销进入可行性约束。用这种简化准则时表头写“预算内有效覆盖，受 EES 和 DP 启发”，不声称复现了多步求解器。

**统计与投稿。** 先在开发角色跑候选选择器，记录分歧率、平局比例、选择模式和独立响应误差。若希望提出优于已有决策方法的正式主张，须在开新数据前把相应强对照列为必要比较，重新计算联合功效和费用。若仍沿用原三项确认门，新增臂只作描述，不能据其声称优于已有方法。若仅保持原先三个确认性对照，公开脚本仍须作为必要性质疑同时披露。

## 4　可以直接复查的选择分歧

在 v12 的独立估计版本上，只读既有决策输入。无新训练，无新终局，未读取未来资格或标签。288 个选择共用 12 根，不能视作 288 个独立样本。改成按预计有效检查数、去掉能力项、按每步信息量选择，分别有 46、29、153 个选择与原策略不同。分歧包括由暂停变为行动。该检查只问策略能否区分，不评价谁更好，也不代表运行了任何外部论文实现。

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
sha256sum --quiet -c logs/mars-decision-20261222/choices.sha256 logs/mars-sharing-20261222/locked.sha256
python -B - <<'PY'
import json, collections
from pathlib import Path
v=json.loads(Path('results/mars-decision-20261222/choice/records.json').read_bytes())
s=json.loads(Path('results/mars-sharing-20261222/history/records.json').read_bytes())
cnt=collections.Counter()
for a,b in zip(v['roots'],s['roots'],strict=True):
    old=a['roles'][0]
    for group in b['choices']:
        for row,choices in zip(a['rows'],group,strict=True):
            item=choices['independent']
            scores=collections.defaultdict(list)
            for target,bid in item['bids'].items():
                key=bid['key']
                pred=b['predictions']['independent']
                q,d=(1.,0.) if target==old else (pred[key]['q'],pred[key]['delta'])
                questions=row['options'][target]['questions']
                h=q*sum(x[1] for x in questions)
                c=bid['cost']
                for kind,val in zip(('full','noD','rate','hits'),(h+.4*d-.045*c,h-.045*c,h/c-.045,q*len(questions))):
                    if val>0 and bid['cap']<=36:
                        scores[kind].append((-val,c,key,target))
            cnt['rows']+=1
            for name in ['full','noD','rate','hits']:
                result=min(scores[name])[-1] if scores[name] else None
                cnt[name]+=int(result!=item['selected'])
print(dict(cnt))
assert (cnt['rows'],cnt['full'],cnt['noD'],cnt['rate'],cnt['hits'])==(288,0,29,153,46)
PY
```
