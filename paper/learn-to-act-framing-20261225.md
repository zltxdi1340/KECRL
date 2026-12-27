# Learn to Act, Act to Learn · 三环境叙事候选稿

2026-12-25 · [现行双语稿](learn-to-act-20261225/README.md) · [现行实验矩阵](../docs/icml-experiment-matrix-2026-12-25.md)

## 题目

1. **Learn to Act, Act to Learn: How Knowledge Guides Action and Skills Enable Discovery**<br>
   学会行动，在行动中求知：知识如何指导行动，技能如何促成发现
2. **Learn to Act, Act to Learn: Connecting What Agents Know with What They Can Do**<br>
   学会行动，在行动中求知：连接智能体所知与所能
3. **Learn to Act, Act to Learn: How Knowledge and Skills Shape Autonomous Exploration**<br>
   学会行动，在行动中求知：知识与技能如何塑造自主探索
4. **Learn to Act, Act to Learn: When Does Knowing More Help Agents Do More?**<br>
   学会行动，在行动中求知：知道得更多，何时才能做得更多？
5. **The Reach of Curiosity: How Skills Shape What Agents Can Learn**<br>
   好奇心能走多远：技能如何影响智能体能够学到什么
6. **Knowing Is Half the Battle: When Do Knowledge and Skills Complement Each Other?**<br>
   知道只是第一步：知识与技能何时能够互补？

## 核心科学问题

在认知不完整、执行能力有限、交互预算固定的条件下，智能体对环境的认识何时能转化为成功行动？它已经掌握的行动能力，又如何改变它能从环境中学到什么？

When does better knowledge of the environment translate into successful action, and how does an agent’s repertoire of skills shape what it can learn within a fixed interaction budget?

## 中文摘要候选

智能体即使会把物品放上台面，也可能因为误以为台面必须先打开而放弃尝试。反过来，智能体即使反复遇到矿石，也可能因为不会制造工具而始终看不到采集成功的结果。我们研究环境知识如何引导行动，以及行动能力如何改变智能体能从环境中学到什么。KECRL 围绕同一种状态变化，分别记录环境在什么条件下允许它发生，以及智能体能否可靠地实现它。面对有限的交互预算，智能体根据尚缺的证据和练习成本决定是否发展一项技能，并在掌握后重新评估何时值得调用。我们在三个环境中分别检验这些联系。在 Crafter 中，固定执行器后，机制验证在全部 30 条探索流中纠正了同一处木镐配方错误，仅靠经验更新的对照组未能纠正。在 ALFWorld 中，知识纠错与技能先验更新对成功率的交互效应在原任务流中为零，在规划和执行均受限的八个固定放置场景中达到 40 个百分点。在 Mars 的一项探索性研究中，允许复用技术技能后，能在不同生命中重复观察到无镐失败、持镐成功的探索流与矿物组合从 5 组增至 19 组。保留过往条件经验减少了前置条件不足时的尝试，但未显示新技能更快通过资格检验。技能可以拓展智能体检验环境规律的机会，而将这些经验转化为更快的技能学习仍是一个开放问题。

## English abstract

An agent that can place an object on a countertop may never try if it believes the countertop must first be opened. Conversely, an agent that repeatedly encounters ore may never observe successful extraction if it cannot make a tool. We ask how knowledge guides action and how skills shape what agents can learn. For each state change, KECRL separately tracks the conditions under which the environment permits it and whether the agent can reliably produce it. Under a fixed interaction budget, the agent weighs opportunities to obtain missing evidence against practice costs, then reassesses when to use an acquired skill. We study these links in three settings. With execution held fixed in Crafter, verification corrected the same seeded recipe error in all 30 streams, compared with none under experience updates alone. In ALFWorld, the interaction between knowledge correction and skill prior updates was zero on the original tasks and reached 40 percentage points in success rate on eight fixed placement scenes with both planning and execution constraints. In an exploratory Mars study, enabling skill reuse increased the number of stream–mineral pairs with a reproducible contrast across lives from 5 to 19. Extraction failed without a pickaxe and succeeded with one. Retaining context history reduced attempts with unmet prerequisites but did not measurably accelerate skill qualification. Skills can expand opportunities to test hypotheses. Turning these observations into faster skill acquisition remains an open problem.

## Introduction · 开场与转折

把一个物品放到台面上，智能体需要知道什么，又需要会做什么？如果它认为所有容器都必须先打开，就可能连放置动作都不会尝试。即使纠正了这个错误，缺少可靠放置能力的智能体依然可能失败。这两种失败在最终得分上看起来完全一样，却对下一次学习提出了不同的要求。

What must an agent know, and what must it know how to do, to put an object on a countertop? An agent that believes every receptacle must first be opened may never attempt the placement. Correcting that belief can still leave it unable to place the object reliably. Both failures produce the same task score, yet they call for different learning experiences.

在给定任务中，目标说明了哪种能力值得发展。现在撤去目标。一个智能体走到河边，发现自己无法前进。它在岸边就能检验河水能否解渴，却看不见更远的水域。没有人要求它过河，它为什么还要学会划水？

A task can tell the agent which ability is worth acquiring. Now remove the task. An agent reaches a river and finds that it cannot move forward. It can test whether drinking the water relieves thirst from the bank, but it cannot see what lies farther out. If nobody asks it to cross, why learn to paddle?

一种答案是，行动能力本身决定了智能体可以做哪些实验。学会划水改变了它可以到达的位置，学会制造工具改变了它可以对同一块矿石做的操作。反过来，当一个问题已有充分证据时，刚刚学到的能力也可以暂时闲置。我们研究如何在同一交互预算下分别评价取得一种能力和再次使用它的价值。

One reason to acquire a skill is that it changes which experiments the agent can conduct. Paddling changes the places it can reach. Making a tool changes the interventions it can perform on the same piece of ore. Once the agent has enough evidence to answer a question, that skill may sit idle. We study how to value acquiring a capability and using it again under a common interaction budget.

## 三项贡献

1. **用共同的状态变化连接知识与技能。** 对同一目标，环境机制描述哪些条件允许变化，技能契约描述智能体怎样实现变化。知识纠错与技能资格分别依据环境转移和独立执行记录判定。
2. **以未来可获得的观察评价技能发展。** 在下游任务尚未指定时，KECRL 用受阻位置、过去到达经验与剩余证据需求评价练习机会，计入练习和资格成本，并在调用时重新评价当前位置。
3. **用不同干预分离知识、执行与取证。** 固定执行器检验知识纠错，交叉切换知识与技能更新检验任务互补，再从共同生活史分叉检验技能复用对取证的作用和条件经验对学习时间的作用。

## 正文实验安排

| 顺序 | 正文问题 | 有辨识力的结果 | 对应记录 |
|---|---|---|---|
| 1 | 执行器固定，能否纠正环境认识？ | Crafter 30 配对根。木镐错误修正 30/30 对 0/30。三个知识槽共 90/90 对 60/90。零方差规则只报点估计 | [知识纠错](../docs/crafter-knowledge-formal-final-results-2026-12-05.md) |
| 2 | 纠错何时改善实际执行？ | ALFWorld v5 的知识与技能交互为零。A6 的 40 条配对流共用八个固定场景，交互为 +40.00 pp [33.52, 46.48]。两项研究的任务结构不同 | [v5](../docs/alfworld-v5-formal-results-2026-12-17.md) · [A6](../docs/icml-stage6-2026-12-20.md) |
| 3 | 没有指定任务时，如何分配练习和探索预算？ | Mars v30 冻结比较，48 根 15 臂，较同批旧版降低误差面积 0.006260。11 项竞争通过 7 项。计数对照与关键消融同表 | [预测](../docs/icml-v30-20261225/results.md) · [移动分叉](../docs/mars-v30-causal-20261225/results.md) |
| 4 | 有能力后，能否获得新的可重复观察？经验是否加快后续学习？ | Mars v34 独立开发诊断。开放调用新增 19 项，对照 5 项。跨生条件次数使前置条件不满足的尝试减少 58.3%，两组新登记均为 6/115 | [自然探索](../docs/mars-feedback-v34-20261225/results.md) |

## 取舍与审稿风险

三个环境使用不同任务结构和实现版本。主文分别检验框架的不同联系，不合并样本，也不以这三个环境证明同一策略的普遍优势。ALFWorld A6 的互补来自规划条件和技能资格的串联约束，普通合批训练也能复现目标程序。Mars 的新增矿物反馈仅涉及石和煤，按根与材料去重，不能当作 19 条独立因果规律。

如果将三环境机制研究作为主文核心，摘要适合采用以上版本。若保留算法竞赛作为主要卖点，摘要应继续报告 v30 与计数对照的比较。建议正文保留 v30 完整主表，附录容纳 Crafter 复用成本、LIBERO、RoboCasa365、历史迁移与受控试用。此前的 SPT/SPI、Policy 与 Module 在方法中分别对应生成器、学习规格、控制器和通过资格的可执行实现。
