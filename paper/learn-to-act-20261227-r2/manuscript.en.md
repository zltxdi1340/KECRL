# Learn to Act, Act to Learn: Connecting What Agents Know with What They Can Do

## Abstract

Why learn to paddle before anyone asks you to cross a river? A new skill can put previously inaccessible observations within reach. We present KECRL, which separately records evidence about environmental transitions and the ability to reproduce them. The agent weighs potential observations across blocked sites against the cost of practice, then reassesses each use of a learned skill locally. We test these links in Crafter, ALFWorld and Mars. In eight fixed ALFWorld placement scenes, correcting a mistaken precondition increased the benefit of updating a shared skill prior by 40 percentage points. The interaction was zero on the original tasks. In a Mars diagnostic, enabling learned skills reduced tool-conditioned prediction error from 0.168 to 0.155. Which records also helped a subsequent learner? In a post hoc transfer study, exploration supplied advice in 92 of 96 pairs where all four equipment choices worked. None qualified earlier. Where only one choice worked, just 40 of 480 pairs received advice, yet 20 of those qualified earlier. Skills broadened access to evidence, but exploration often missed the conditions that distinguished later choices.

## 1 Introduction

An agent on a riverbank tries to move forward and stays put. If its task is to deliver an object across the river, the case for learning to paddle is clear. Now remove the delivery task. The agent can still test whether drinking restores a depleted resource. Beyond the bank, it cannot even see what it might learn. How much of a finite lifetime should it spend practicing a way to get there?

Consider the reverse difficulty. An agent has a working controller for placing objects on surfaces. Its planner requires it to open a countertop before placing anything there. No amount of additional skill practice will remove that requirement. A single valid counterexample could make an existing skill useful.

The two cases put different demands on learning. One concerns the transitions the agent can produce, the other the transitions it believes the environment permits. The distinction matters because actions select the data from which the agent learns. A familiar skill such as gathering wood can affect observations many steps later by making it easier to acquire a tool. Even an accurate record of that tool working may be of little value if empty hands work just as well.

We ask **when knowledge enables an agent to use what it can do, and when skills enable it to learn something that changes a later decision**. We approach this question through three contributions.

1. We introduce a common description of a desired state change with separate criteria for accepting an environmental claim and qualifying a controller to implement it.
2. We develop a rule for valuing practice by the unresolved observations that a movement skill might make accessible. Once a skill qualifies, the agent reevaluates its use at the current site.
3. We vary planning conditions, skill priors, access to learned programs and access to records. These comparisons locate a gap between learning about more conditions and learning about the conditions that distinguish future choices.

Our first two studies isolate knowledge correction and execution on assigned tasks. In Mars we then remove the downstream objective during exploration. We test the practice rule against competing exploration policies, follow how earlier actions affect later observations, and finally supply records to a separate learner. This last step tests the value of what was recorded, holding the recipient's initial controller fixed.

## 2 Related work

**Which skills merit practice?** Options provide temporally extended actions [[1](references.md#r1)]. Intrinsically motivated skill learning, goal exploration and automatic curricula let agents choose what to practice [[20](references.md#r20), [3](references.md#r3), [2](references.md#r2)]. Deep Skill Graphs connect skill discovery to planning and prioritize practice within an expanding graph [[10](references.md#r10), [11](references.md#r11)]. Practice Makes Perfect evaluates future task success, and Deliberate Practice trades estimated mastery time against the return of plans a skill unlocks [[12](references.md#r12), [13](references.md#r13)]. Our controller instead scores access to unresolved local observations before a downstream task is specified. This objective makes a prediction test possible even when no later task is assigned.

**How do actions shape the data?** Count bonuses, imagined novelty, learning progress and active estimation of transition probabilities all yield reasons to revisit or leave a state [[4](references.md#r4), [6](references.md#r6), [7](references.md#r7), [8](references.md#r8)]. Reward-free exploration, causal curiosity and recent studies of predictive generalization connect data collection to later use [[5](references.md#r5), [9](references.md#r9), [16](references.md#r16), [15](references.md#r15)]. We distinguish the policy that obtains a record from the prediction rule that reads it. Keeping or dropping a single condition in an otherwise identical predictor tests how much of a change in experience survives this readout.

**What transfers?** Affordance models describe applicable actions, while embodied agents can test proposed subgoals and retrieve programs from a growing library [[21](references.md#r21), [23](references.md#r23), [14](references.md#r14)]. The effects of skills on exploration and on learning from data can differ [[22](references.md#r22)]. Meta-learning raises a related distinction between improving a starting policy and improving adaptation [[24](references.md#r24), [26](references.md#r26)]. We transfer a suggested equipment choice separately from policy parameters and measure success before the first update, gains during practice and time to qualification.

## 3 Connecting knowledge and execution

### 3.1 One state change, two tests

Let $Y$ denote a target fact, such as a unit of stone entering inventory. An environmental claim $M=(P_s,P_h,Y)$ records conditions required at the start and conditions that must hold during execution. A start condition can be consumed. A held condition cannot. A claim has a scope and a history of observations. In the verification studies, a valid transition to $Y$ with a purported necessary condition absent challenges that condition. Failed execution alone leaves open whether the environment or the controller was responsible.

The skill library organizes controllers by family (Figure 1). A **skill program template** (SPT) binds a request to a **skill program instance** (SPI) specifying the target, resource constraints, adaptation procedure and success check. A policy executes actions. A frozen candidate becomes a callable **Module** only after separate execution checks pass. Updating a family prior affects how future instances start. It leaves registered controllers intact.

A planner can therefore ask for a transition and obtain an existing implementation, a specification to learn, or an indication that no implementation is currently available. A public state transition can update environmental evidence. A qualification result updates skill status. The controlled studies use explicit conditions. Free exploration uses empirical response records and local programs. This distinction lets us test what simple records already accomplish.

![Figure 1. Two records for the same outcome. The left panel illustrates a mining observation. The right panel shows the two decision horizons used for movement.](figures/01-framework.en.png)

### 3.2 Valuing the chance to observe

In Mars [[18](references.md#r18)], the agent sees its cell, four neighbors, orientation and internal state. During free exploration it receives no downstream task reward. A life lasts at most 420 primitive actions. Death clears inventory and the next life begins on a fresh map. The agent retains evidence, trial histories and qualified skills. All branches share a local care routine. Turning, failed attempts, care, checks and waiting all consume steps.

The movement controller considers two predefined program families. Contact programs interact or place an object before advancing. Propulsion programs try pairs of strokes. Success requires reaching the target cell alive. The agent freezes the first successful program and checks it at two other sites. A failed check retires that candidate.

For an operation on a material, an observable binary field has $h$ positive outcomes in $n$ observations. We use $p=(1+h)/(2+n)$. Another Bernoulli outcome $y$ changes this mean by $(y-p)/(n+3)$. Normalizing the expected squared change to one at zero observations gives

$$
E=36p(1-p)/(n+3)^2.
$$

At a site, remaining demand is the largest field-averaged $E$ over operations still untried there. For practice, take the union of neighborhoods of blocked sites of the same material and remove cells adjacent to an already known walkable alternative. Let $b$ be the largest residual demand at a previously seen but unvisited neighbor, and $H$ the number of unseen neighbors. From past arrivals through material $z$, estimate the residual demand $f_z$ of newly exposed cells. The agent never queries the unseen map. Define

$$
G=\min(8,b+Hf_z/3),\quad A=\min(8,H/3).
$$

$G$ estimates access to evidence. $A$ gives some value to opening a route even before a specific question becomes visible. One move can reveal at most three new neighbors on this grid, motivating the scale $H/3$. Both scores use fixed weights.

### 3.3 Valuing acquisition and use separately

For a skill instance $s$ with $r$ remaining programs, let $\pi_s$ estimate the chance that a feasible one remains, using previous trials in the same family. At depth $d$, the controller uses $q_s(d)=\pi_s d/r$ and an approximate cost $C_s(d)$ that includes qualification. It scores practice by

$$
V_p(s)=\max_d\{q_s(d)(0.6G+0.4A)-0.045C_s(d)\}+I_s .
$$

$I_s$ credits immediately observable outcomes during a trial. We reserve three steps per attempt and six for checks. Only depths satisfying $3d+6\leq B_{left}$ and $1\leq d\leq r$ compete. The controller executes one trial and revises the estimate. For a qualified program of length $\ell$, including orientation, it recomputes $b$ and $H$ at the current site only.

$$
V_u(s)=0.32\max\{b,\mathbf{1}[H>0] f_z\}/\ell .
$$

This rule allows the same program to sit idle at a familiar site and compete again at a new frontier. For example, a first crossing might reveal several unfamiliar materials. Once the agent has probed the neighborhood, the same crossing can score zero even if it remains easy to execute. After care, the highest positive score among feasible checks, trials, calls, probes and moves wins. Ties are randomized. With no positive choice the agent waits. Appendix A gives the remaining scores.

The crafting diagnostics add acquisition, manufacturing and placement templates. Agent-visible actions have names but the agent starts with no recipes or registered technologies. A successful interaction yields a local candidate. Reproduction in two subsequent lives qualifies it. New manufacturing and placement attempts use a separate one-step rule based on context visits and past successes. A change in access to these programs tests the consequences of reuse. The movement comparison below tests the practice score itself.

## 4 What the comparisons identify

We keep three outcomes separate. For execution, we measure success on fixed tasks while independently varying knowledge correction and prior updates. For prediction, we measure binary Brier loss $(p-y)^2$ [[19](references.md#r19)] on independent maps. For acquisition, we count practice and check steps to first qualification and report the fraction that qualifies.

**Contrasts from a common history.** Let $H_0$ be a recorded prefix and $\tau_b$ its continuation under call menu $b$. Write $R(H)$ for the set of minerals for which the history contains the response sequence defined in Section 5.4. For a stream, let

$$
C_b=|R(H_0\circ\tau_b)\setminus R(H_0)|.
$$

We estimate the paired difference $C_{on}-C_{off}$. Holding the prefix fixed matches the costs incurred up to the split. Later differences in inventory, survival and practice are part of this intervention. A second comparison holds the trajectories fixed and changes which fields a predictor uses. This isolates the role of representation in reading those trajectories.

**Value to a recipient.** Let $W$ indicate that an exploration history supplies advice. Let $T_0$ denote time to criterion without advice and $T_a$ time with the suggested choice, both capped at the same horizon. Since the recipient falls back to its original order if advice is missing, the mean saving for a recipient drawn with a history is

$$
\mathbb{E}[T_0-T_a]=\Pr(W=1)\,\mathbb{E}[T_0-T_a\mid W=1].
$$

A controller can raise coverage by returning to productive sites where many actions succeed. This increases the first factor while potentially diluting the second. We therefore report which decisions receive advice as well as how recipients fare.

The fixed-executor, task-interaction and movement comparisons used protocols locked before scoring. Subsequent crafting, world and transfer studies are developmental diagnostics. A paired unit is a complete stream or training sequence. Episodes within a stream share experience. Unless stated otherwise, diagnostic intervals are individual 95% paired bootstrap intervals. We keep action interfaces and cohorts separate throughout.

## 5 When Does Skill Reuse Yield Evidence for Future Tasks?

### 5.1 Can the agent correct a belief while its executor stays fixed?

In Crafter [[17](references.md#r17)], we planted the same incorrect wood requirement for a wooden pickaxe in each of 30 paired streams. Each stream had three recipe slots. Verification corrected the error in all 30 streams, compared with none under experience updates alone. Correct slots rose from 60/90 to 90/90. Each paired difference was identical, triggering the prespecified point-estimate-only rule. The change was in the condition available to the planner with the executor held fixed.

### 5.2 When does correction release an existing ability?

In ALFWorld [[27](references.md#r27)], we crossed correction of planning conditions ($K$) with updating the shared skill prior ($S$). All arms had the same low-level learner and qualification rule. In the original ten-seed study, success was 82.67% with fixed knowledge and 97.00% with correction, regardless of the prior update.

We then constructed a separate panel (Figure 2) with a planning constraint and an execution constraint. The low-level policy for the new instance received no target updates. An erroneous opening requirement blocked countertop placement. The other branch required placing an item on a toilet, where that condition did not apply. Updating the prior raised registration of a new placement instance from 7/40 to 39/40 streams. Prior updates raised success by 40 points under fixed knowledge and 80 points after correction. The difference in differences was **40.00 percentage points** [33.52, 46.48].

![Figure 2. ALFWorld success by knowledge condition and prior update. The original study and the fixed panel have different tasks. Each slope is a within-study effect.](figures/02-interaction.en.png)

For example, the prior update alone succeeded on 156 of 160 trials on the unaffected branch but on none of the 160 countertop trials. With both updates it succeeded on 156 trials in each branch. All 40 streams shared the same eight final scenes. On this panel every success matched the conjunction of a permitted plan and a qualified implementation. The interaction measures that conjunction under the chosen task structure.

### 5.3 Is the original investment worthwhile?

In a frozen comparison on 48 paired Mars streams, each of 15 policies started with empty libraries and received 4,200 primitive steps per stream. We measured 20 local response questions on independent maps at five equally spaced checkpoints. The primary outcome was normalized area under the loss curve, with lower values indicating better prediction throughout exploration.

The revised controller changes both direct probes and practice. Probes favor fields with few observations that inventory capacity still permits the agent to measure. Practice discounts sites with a known adjacent approach and credits observations made during a trial. We reran the earlier controller and the ablations on the same fresh streams. Count policies prioritize sparsely sampled operations, either with basic actions alone or with the earlier practice and use rules.

**Table 1.** Selected movement policies. Areas are normalized over 4,200 steps.

| Exploration policy | Loss area |
|---|---:|
| Earlier joint controller | 0.074806 |
| Revised controller | 0.068546 |
| Counts with basic actions | 0.070119 |
| Counts with earlier skill decisions | 0.067028 |
| Revised probe with earlier practice | 0.067092 |
| Revised probe with basic actions | 0.067485 |

Table 1 reports selected policies. The revision improved on the earlier controller by 0.006260 [0.003098, 0.009509], meeting the prespecified criteria against seven of eleven competitors. Neither count comparator cleared those criteria in favor of the revision. Holding the revised probe fixed, the incremental benefit of the new practice score was −0.001453 [−0.005207, 0.002435]. Its upper endpoint falls below the prespecified meaningful improvement of 0.005. Appendix B reports every comparison.

The count policy paired with earlier skill decisions led early in exploration. At 1,050 steps its loss was 0.054742 versus 0.060825 for the revision. By 4,200 steps the ordering had reversed (0.030504 versus 0.028121). Evaluating only the endpoint would miss the cost of the initial delay.

A separate diagnostic explains why observing a useful call is insufficient to value the investment. Of 39 streams proposing a first call, 38 had entered water through practice. Sustained removal of the skill there impaired subsequent prediction. A controller that had never practiced could still explore the bank. Starting both policies from scratch gave no reliable advantage over basic actions with the same probe.

### 5.4 Which actions make new evidence available?

We copied each of 40 histories after 1,260 exploration steps and continued each branch for 3,360 steps under default Mars rules with the movement extension. Turning calls off left primitive actions, practice and checks available. We counted a new contrast when an unsuccessful interaction without a pickaxe preceded successful extraction with the same type of pickaxe in two different lives. We counted each mineral once per stream and excluded completed prefix contrasts.

Enabling all qualified technologies increased new contrasts from 7 to 32, a mean gain of 0.625 [0.400, 0.875] per stream. All concerned stone or coal. Ordinary probes supplied 17 of the 32 final successes and gathering checks supplied the other 15. The action that completed a contrast could be quite ordinary.

**What did the records predict?** We froze two external count predictors (Figure 3) from each history and tested the same 16 mineral–equipment conditions with four fresh maps per condition. With equipment retained, loss fell from 0.167942 to 0.154918. Pooling over equipment gave 0.212497 and 0.210160. The difference in improvements was 0.010686 [0.006636, 0.014994]. The extra observations were more useful to a reader that kept the context of the interaction.

![Figure 3. Left, mean paired loss reductions and individual 95% intervals on a balanced test. Right, new contrasts in a separate intervention on gathering wood. Material memory prioritizes repeat interactions with previously productive materials.](figures/03-access.en.png)

**Where did the trajectories diverge?** In another 32 streams, enabling wood gathering alone produced 25 contrasts, compared with 7 with calls off, 8 with all except wood and 30 with all calls. In every comparison of all calls against all except wood, the first differing command occurred facing a tree. Both branches could interact with it. Availability changed the priority of the action. A simple rule that favored previously productive materials produced 47 contrasts. The same observation pattern can therefore arise from a different allocation of the budget.

One trace illustrates the distinction between acquisition and repetition (Figure 6). The two agents made identical moves for 1,305 steps. One then gathered wood, placed a table three steps later and produced a pickaxe during a qualification check. The other tried to place a furnace, obtained wood soon afterwards and actually acquired stone earlier. It obtained both displayed stones within one life. Only the first branch repeated the observation across lives.

In a native Crafter check, all calls yielded 12 contrasts versus 1 with calls off, and material memory yielded 20. Across four native Mars rule sets the contrast itself sometimes became uninformative. In one, empty hands always worked on stone and coal in the test panel. In another, both branches rarely encountered minerals with tools. Both yielded zero contrasts. Under a third rule set, stone could be obtained both unarmed and with a wooden pickaxe. A contrast alone cannot establish tool necessity. Appendix C reports the corresponding condition coverage and prediction errors.

### 5.5 Do records and training help a new skill qualify?

In a free-exploration diagnostic, retaining context counts reduced attempts with unmet prerequisites from 8,020 to 3,345. With counts retained or masked, only 6/115 stream–target combinations qualified in each arm (Appendix C). We next asked what happens when a record directly identifies a usable loadout.

We separated choosing equipment from controlling movement. Across four Mars rule sets, 48 independent sequences trained on three minerals before receiving a fourth. We showed the target bearing and supplied the chosen equipment. Passing required four successes, one for each direction. First qualification cost 8, 24, 40, 56 or 72 steps. Failures throughout also cost 72.

After identical 32-step surveys of the target, we held the trained initializer fixed and varied access to the record. Mean capped time fell from 39.33 to 24.67 steps, a paired saving of 14.67 [10.67, 18.67]. Passes before target practice rose from 12 to 32 of 48. At least one pass rose from 40 to 43. A single remembered success gave the same results. Charging only the reader for the survey, assuming the other branch can skip it with unchanged outcomes, adds 17.33 steps for one target.

With common target evidence, pre-practice test success rose from 26.56% to 90.10% after three source tasks. The difference in gains from 16 further practice trials was −2.60 points [−7.29, 2.08]. Pooled training reached the criterion in 10.00 steps versus 24.67 for first-order meta-learning. The shared bearing response mainly improved the starting point.

More capable collectors obtained a usable equipment record in 48/48 sequences versus 6/48 before training. Giving their records to the same recipient saved 12.00 steps [8.33, 16.00]. In the other direction, varying record access during source training and supplying identical target evidence gave 24.67 steps in both groups, a difference of 0.00 [−3.33, 3.00]. The link from earlier evidence to a better future initializer remains unresolved.

### 5.6 Does free exploration cover the choices that matter?

We paired each recipient with each of 12 exploration histories from its world. These histories came from the native-action study. This post hoc transfer passed only an equipment suggestion. If a history offered none, the recipient followed its original search order. Thus the mean saving equals advice coverage times the conditional mean saving when advised.

![Figure 4. Left, equipment advice from histories with all calls enabled, grouped after evaluation. Right, mean savings in capped steps across all pairs for each mineral. Time to collect the records is separate.](figures/04-advice.en.png)

Figure 4 groups pairs by the number of equipment choices that worked in the controlled tests. This grouping was used only for analysis. Advice arrived in 92 of 96 pairs where every loadout worked. None qualified earlier. Where only one worked, advice reached 40 of 480 pairs and 20 qualified earlier. All 20 concerned coal. Ten additional pairs passed at the final checkpoint without reducing capped time. Across all 576 pairs, advice from histories with calls enabled saved 0.92 steps [0.17, 1.94] relative to no advice. Histories with calls disabled saved 0.39 steps. The paired difference was 0.53 steps [0.03, 1.25]. Material memory saved 1.61 steps relative to no advice. Its advantage over all calls was uncertain (Appendix D). These comparisons exclude collection costs.

Why did dedicated records save 14.67 steps on average when exploration records saved only 0.92? Dedicated records helped 25 of 48 recipients qualify earlier. Of the 300 pairs involving those recipients, only 20 received advice. On all 132 advised pairs, capped time and pass status matched the dedicated-record condition. For these recipients the shortfall arose from who received advice. Who benefited was only observable after comparing both outcomes.

With all calls enabled, advised pairs saved 4.00 steps on average. By Section 4, the saving across pairs is $(132/576) \times 4.00 \approx 0.92$ steps. Counting only advised pairs would omit 444 opportunities where the history supplied no applicable record.

## 6 Discussion

Three questions that look similar at a riverbank lead to different experiments. Can the agent reliably cross? Would crossing change a prediction? Would that change matter to a later decision? In our studies, prior updates and corrected conditions could jointly enable execution. A call could change exposure to a tool long before the interaction that yielded evidence. Yet a correct recommendation was often easiest to acquire where every choice worked.

The controls narrow the algorithmic interpretation. Counts remained competitive for prediction. A material preference generated more mining contrasts than qualified calls, and a single successful trial sufficed for equipment selection in the controlled study. These comparisons make the distribution of experience central to the explanation. A useful design objective is to value observations that separate plausible future actions, even when the actions themselves are familiar.

The studies vary single links using different controllers and tasks. The fixed placement panel, supplied equipment and local response tests restrict generalization. We have not demonstrated that an agent autonomously invents learning objectives or that a repeated cycle of evidence and practice improves its learning rule. The clearest result is a distinction between having the ability to conduct a test and having conducted the test that a future decision requires.

## AI Disclosure Statement

OpenAI Codex assisted with research questions, literature exploration, experimental design and implementation, statistical analysis, figure generation and substantial writing in both languages. Verification included simulator replays in the underlying studies and independent recomputation from exported observations. The exploration controllers and evaluation procedures use no language model.

## Impact Statement

Agents that seek information can consume resources or change the conditions they investigate. Our simulations charge actions and isolate qualification from learning. Deployment would also require constraints on which interventions are permissible and independent checks of safe stopping. In a separate manipulation diagnostic, reaching a drawer's closed position was substantially easier than stopping reliably there.
