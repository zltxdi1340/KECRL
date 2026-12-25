# Learn to Act, Act to Learn: Skill Development and Evidence Gathering in Autonomous Agents

## Abstract

Why learn to paddle if nobody asks you to cross a river? We study how an autonomous agent spends a finite interaction budget on direct probes, practice, and the use of learned skills. KECRL estimates the evidence that practice could make accessible and the value of deploying a learned program at a particular site. Across 48 paired streams in Mars, a joint revision reduced normalized area under the Brier error curve for local responses from 0.074806 to 0.068546. Simple count policies remained competitive, and changing the practice score alone showed no predictive gain. In a separate diagnostic across 24 streams with crafting, access to qualified skills increased the number of new mining contrasts reproduced across lives from 5 to 19. Context history reduced attempts with unmet prerequisites by 58.3%. We found no clear reduction in time to qualification. Skills can change which evidence an agent obtains. How to turn that evidence into faster skill learning remains open.

## 1　Why learn to paddle if nobody asks you to cross?

Many task-oriented agents start with a given objective. Ask an agent to reach the opposite bank of a river and the goal supplies a reason to practice. If walking will not get it there, paddling might.

> **Receive a task → acquire the required skills → complete the task**

Now remove the task. The agent is still at the water’s edge. It has collected water from shore, but its attempt to walk forward left it in place. It cannot see farther out. It could run another experiment from shore, follow the bank, or spend time practicing a stroke. What experience would make the last choice worthwhile?

We study a second route to learning, in which unresolved questions about the environment motivate the acquisition of abilities.

> **Notice a gap in knowledge → identify a missing ability → develop it → gather evidence → revise beliefs about the world**

From shore, an agent can test whether water replenishes its drink meter. To observe the terrain beyond its field of view, it first needs a way to move. A question can remain open because the agent lacks an observation or because it lacks the ability to make that observation. Both gaps cost interactions to close, but the returns arrive at different times.

The reverse direction is less obvious. An agent that knows how a stone pickaxe affects iron ore may already have the evidence it needs. A sharper question is whether past experience helps it avoid unproductive attempts and acquire reusable skills sooner when new opportunities arise.

We make three contributions.

1. **Problem formulation.** We treat autonomous exploration as allocating a budget between gathering evidence and developing capabilities. We distinguish prediction on new maps, the range of observations obtained, and time to skill qualification.

2. **Decision rule.** KECRL uses past arrivals to estimate opportunities beyond the field of view, accounts for the cost of repeated practice, and reassesses deployment at the current location.

3. **Paired tests in both directions.** After a shared history we vary which skills can be deployed and which records can inform practice. The resulting trajectories separate access to evidence, accuracy of prediction, and speed of skill acquisition.

## 2　Related work

**Where learning goals come from.** Temporal abstraction makes a multi-action policy available as a decision unit [1](https://www.sciencedirect.com/science/article/pii/S0004370299000521). Intrinsically motivated goal exploration and CURIOUS let learning progress shape the practice curriculum [2](https://www.jmlr.org/papers/v23/21-0808.html) · [3](https://proceedings.mlr.press/v97/colas19a.html). Count-based methods prioritize rare experience, while self-supervised curiosity uses prediction errors [4](https://arxiv.org/abs/1606.01868) · [5](https://proceedings.mlr.press/v70/pathak17a.html). Reward-free exploration separates data collection from planning for subsequent rewards [6](https://proceedings.mlr.press/v119/jin20d.html). We examine an intervening decision. When an operation is blocked, should the agent pay to learn another way to act?

**Actively learning about an environment.** Plan2Explore anticipates novelty, active world model learning uses predictive progress, and active model estimation explicitly targets transition error [7](https://proceedings.mlr.press/v119/sekar20a.html) · [8](https://proceedings.mlr.press/v119/kim20e.html) · [9](https://proceedings.mlr.press/v124/tarbouriech20a.html). Expected error reduction and prediction-oriented active learning make the value of a sample depend on the predictions of interest [10](https://mlanthology.org/icml/2001/roy2001icml-optimal/) · [11](https://proceedings.mlr.press/v206/bickfordsmith23a.html). Causal curiosity and targeted interventions address latent factors and subgoal structure [12](https://proceedings.mlr.press/v139/sontakke21a.html) · [13](https://proceedings.mlr.press/v267/khorasani25a.html). Our unit of evidence is a material, an action and an outcome field. We evaluate predictions of these local responses on fresh maps.

**Skill discovery and selective practice.** Deep skill graphs link exploration to planning. Subsequent work considers which edges merit further practice and which features define transferable subgoals [14](https://proceedings.mlr.press/v139/bagaria21a.html) · [15](https://rlj.org/papers/bagaria2025intrinsically) · [23](https://arxiv.org/abs/2609.36473). EES extrapolates competence after practice and evaluates it under a distribution of future tasks. Deliberate Practice jointly models time to mastery and the returns of plans a skill unlocks [16](https://arxiv.org/abs/2402.15025) · [17](https://arxiv.org/abs/2608.13415). In the absence of a specified downstream task, KECRL values practice by prospective evidence. It reassesses each location at deployment, allowing a qualified program to remain idle.

**Knowledge and competence.** Voyager and RoboSkill feed executable programs back into exploration, while ProPlay rehearses actions in a procedural model [18](https://arxiv.org/abs/2305.16291) · [24](https://arxiv.org/abs/2609.37810) · [25](https://arxiv.org/abs/2606.12780). Recent work compares curiosity and competence, separates model and policy transfer, and evaluates experience by predictive generalization or task sufficiency [19](https://escholarship.org/uc/item/0f04713z) · [20](https://arxiv.org/abs/2611.13113) · [21](https://arxiv.org/abs/2609.07575) · [22](https://arxiv.org/abs/2607.04409). Language-agent studies document premature reliance on priors and use downstream feedback during training to encourage pre-task exploration [26](https://arxiv.org/abs/2605.16143) · [27](https://arxiv.org/abs/2604.18131). We branch from a common history to measure how prior experience affects subsequent observations and learning.

## 3　Problem setting

An agent interacts with a sequence of partially observed worlds sharing the same mechanics but differing in layout. It sees its cell, four neighbors, orientation, and internal state. A new life resets the map and inventory while retaining learned experience. Each primitive step counts against a budget $B$, including failed actions, turns, care, sleep, practice, verification, deployment, and waiting. There is no extrinsic task reward. All agents share a hand-coded routine for basic needs and threats.

Let $K_t$ denote accumulated evidence about materials and operations and $S_t$ the set of qualified programs. An action determines the next observation and can change the sequences available for future decisions. We evaluate this process by predicting binary local responses on independent maps. For an evaluation question $q$, outcome $y$, and prediction $p_t(q)$, we track squared error throughout the budget [30](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml).

$$
L(\tau;K_0)=\sum_{j=0}^{4}w_j\,\mathbb E_{(q,y)\sim\mathcal D_{\mathrm{eval}}}
[(p_{jB/4}(q)-y)^2],\qquad w=(1,2,2,2,1)/8. \tag{1}
$$

Equation (1) is a normalized trapezoidal integral over five checkpoints. Lower is better. The evaluation distribution weights materials and operations equally. Decisions use local estimates of value. Evaluation outcomes are generated only after the trajectories are sealed. Whether adding a program improves $L$ is an empirical question.

## 4　KECRL

### 4.1　Evidence and rechecking

For material $z$, a movement succeeds if the agent changes position and survives. For a direct interaction, the outcome is whether a resource below capacity increases. We deduplicate by map, coordinate, material, and operation. With $h$ positives in $n$ eligible observations, a Beta(1,1) prior gives $p=(h+1)/(n+2)$. Repeated attempts still cost steps. A successful stroke does not count as successful walking.

We value access to a question by the expected squared change of its predictive mean after another observation, normalized as $E=36p(1-p)/(n+3)^2$. For an immediate probe we consider the fields observable on that attempt. Let $J$ contain all resource fields, $F$ the subset below inventory capacity, and $h_k$ the number of positive responses. We score the probe by

$$
D=\frac{1+\sum_{k\in F} h_k}{1+\sum_{k\in J} h_k}
\frac{1}{|F|}\sum_{k\in F}\frac{2}{2+n_k},
\qquad V_{\mathrm{probe}}=\frac{0.32(D+T)}{\ell}.\tag{2}
$$

Set $D=0$ if no field is observable. If orientation requires a movement untested at that site, $T=2/(2+n_{\mathrm{move}})$ and otherwise it is zero. The planned length $\ell$ includes orientation. The largest $E$ over untested operations gives residual demand at a site. Movement risk includes fatal attempts.

### 4.2　From a blocked site to a reusable program

A skill program template (SPT) specifies a family and its candidate programs. The contact family offers three operations followed by an advance. The propulsion family offers the four two-step strings over two stroke primitives. Binding a template to a material and an arrival request produces a skill program instance (SPI) with a learning specification and success criterion. The controller (Policy) tests candidates in randomized order. A trial must complete its sequence, reach the requested cell and survive. The first successful program is frozen. It becomes a callable Module only after passing at two additional sites excluded from practice. A failed check retires the candidate and leaves its cost on the ledger.

### 4.3　Valuing what lies out of view

Let $T$ be the blocked targets of one material that a new skill could serve. In the union of their neighborhoods, let $H$ count unseen cells and $b$ be the largest residual demand at a visible or remembered but unvisited cell. The agent estimates demand $f$ beyond the frontier from neighbors revealed by previous successful arrivals through the same material. It backs off to residuals over known materials with one unit of prior mass. An arrival can expose up to three new neighbors, motivating separate estimates of access $A$ and evidence opportunity $G$.

For practice we first discard cells adjacent to any known traversable material, then compute these quantities. This approximates local accessibility. Deployment evaluates a single destination.

$$
A=\min(8,H/3),\qquad G=\min(8,b+Hf/3). \tag{3}
$$

The access term gives an unseen region value before a specific question is known. The evidence term includes both a located question and possible evidence beyond it. The two terms share geometry, so their weights do not measure the separate contributions of two motives.

### 4.4　Practice now or deploy later?

For an instance with $r$ candidates left, the agent estimates the chance $\pi_s$ that a viable program remains using attempts on other materials in the same family. For each affordable depth $d$, it estimates the chance $q_s(d)$ of finding a successful candidate, a proxy $C_s(d)$ for practice and qualification cost, and a practice score.

$$
\begin{aligned}
q_s(d)&=\pi_s d/r,\qquad C_s(d)=3\sum_{j=0}^{d-1}(1-\pi_s j/r)+6q_s(d),\\
V_{\mathrm{search}}(s)&=\max_{1\le d\le r,\,3d+6\le B_{\mathrm{left}}}
\{q_s(d)(0.6G+0.4A)-0.045 C_s(d)\}.
\end{aligned} \tag{4}
$$

Let $I=1$ if the program starts with a direct interaction that has yet to be sampled at this site, and zero otherwise. The practice score is $V_{\mathrm{search}}+0.32(T+ID)$ because an attempt can itself yield evidence. We update observations only for actions actually executed.

The remaining budget is the smaller of the life and stream allowances. The agent reserves up to three steps per attempt and six for verification, then replans after one trial. A qualified program incurs only its immediate cost. For a single destination and sequence length $\ell$ including orientation, we use

$$
V_{\mathrm{use}}(s)=\frac{0.32}{\ell}\max\{b,\mathbf 1[H>0]f\}. \tag{5}
$$

Care takes priority. Otherwise, verification, practice, deployment, ordinary movement, and direct probes compete on the same menu. The agent waits if no positive score is available. Equations (4) and (5) use fixed scales to rank heterogeneous opportunities. We test these heuristics under identical interaction budgets.

### 4.5　Context history in the crafting study

A separate crafting study adds gathering, manufacturing, and placement to the two movement families. Action and item names are public. Starting with an empty technology library, the agent extracts local conditions such as consumed items, held tools, and visible stations from a successful transition. Two checks in distinct later lives qualify the candidate. A failed check retires that version. Ordinary interactions can reveal gathering opportunities.

The nine named crafting and placement goals use a one-step attempt score $0.32[0.6\cdot 2/(2+n_c)+0.4(1+h_a)/(2+n_a)]-0.045$. The count $n_c$ matches the action, technical inventory and visible stations, plus the facing material for placement. Counts $n_a,h_a$ track attempts and successes for that action. This interface tests context history. It does not derive practice goals from a verified causal graph.

## 5　Experimental design

We extend Mars, a descendant of Crafter [28](https://arxiv.org/abs/2109.06780) · [29](https://arxiv.org/abs/2410.08126), with two primitive strokes. Two consecutive distinct strokes allow entry into unoccupied water immediately ahead. A root is an independent stream of experience across lives. Conditions within each root share map and policy seeds by life index. Lives last at most 420 steps. Death changes the number of maps encountered. All intervals resample paired roots.

**Prediction study.** We froze v30 and ran 15 policies from empty libraries on 48 roots for 4,200 steps each. Each root had 20 questions with four independent map instances per question. We applied Holm correction across 11 competitive comparisons and three ablations. A contrast had to meet three criteria, a one-sided adjusted $p<0.05$, a positive lower endpoint of its individual 95% interval, and an area reduction of at least 0.005. Overall superiority required all 11 competitive comparisons to pass.

**Movement diagnostic.** On 48 separate roots we branched at the first proposed deployment, allowing it, skipping it once, or disabling deployment thereafter. A fourth policy used the same probes and basic actions from the outset. The short window starts at the proposal. The full trajectory includes the cost of learning.

**Natural crafting diagnostic.** On 24 additional roots, each agent explored from scratch for 1,260 steps. Four copies then continued for 3,360 steps each without supplied tools, recipes, or assigned learning targets. One contrast masked past lives’ context counts in attempt scoring while retaining action totals and successes. Another disabled technology Module calls while retaining qualification and primitive actions. A fourth branch cleared selected records once at the split. This development study uses the v32 crafting interface. We analyze it separately from prediction.

## 6　Results

### 6.1　Which decisions improve prediction?

Normalized error area was 0.068546 for v30 and 0.074806 for v29 rerun on the same roots. The reduction was 0.006260, with a 95% interval of [0.003098, 0.009509] and Holm-adjusted $p=0.001760$. Seven of 11 competitive comparisons passed. Two count policies achieved 0.070119 and 0.067028. Neither comparison established superiority. The joint count policy led at the first two checkpoints. The ordering reversed by step 3,150.

![Figure 1. Paired differences in prediction error area](figures/prediction.en.svg)

**Figure 1.** Positive differences favor v30. Lines show individual 95% intervals. The dashed line marks the minimum improvement. Appendix B lists all 14 contrasts.

With the revised probe, retaining the earlier practice rule yielded 0.067092 and using only basic actions yielded 0.067485. Neither comparison showed an incremental gain from the new practice score or the learned library. Holding the new practice rule fixed, changing the probe improved area by 0.0049988, just below the prespecified 0.005.

### 6.2　What does keeping a skill enable once the agent enters water?

In the movement diagnostic, 39 of 48 roots proposed a deployment. Of these, 38 proposed paddling and 31 had water on all four sides. In the next 210 steps, agents waited 4.23 steps on average with deployment available and 142.82 with deployment disabled. They reached 93.77 and 23.90 new sites, respectively. Access reduced end-of-window Brier error by 0.027169 [0.015758, 0.038759]. After a single skipped call, 37 roots resumed deployment within two steps. From the outset across all 48 roots, the area reduction relative to the same probes with basic actions was −0.001486 [−0.004111, 0.001186].

### 6.3　Which observations become accessible through skills?

We count a contrast for each of stone, coal, iron, and diamond. The agent must first interact without a pickaxe and fail to obtain the material, then obtain it in at least two different lives while carrying only one type of pickaxe, the same type both times. Each material counts once per root. We exclude contrasts complete before the split. These observations establish repeatability. Testing tool necessity requires a separate intervention.

With technology calls enabled, 15 roots added 19 contrasts, 14 for stone and five for coal. Without calls, five roots added five contrasts, four for stone and one for coal. The mean increase was 0.583 per root, with a 97.5% interval of [0.292, 0.917]. Requiring both successes after the split gave 14 versus zero. The group with calls reached fewer distinct positions summed across lives, 47,939 versus 50,183.

At the second successful life for each of the 19 contrasts, a manufacturing Module had produced the pickaxe in 11 cases and a manufacturing qualification attempt in eight. The final mining action was an ordinary probe in nine cases and a gathering check in ten. A skill can contribute before the action that yields the evidence.

### 6.4　Does experience accelerate skill acquisition?

Before the split we fixed each root’s set of crafting and placement targets with no prior success, giving 115 root–target pairs. Time to first registration was capped at 3,360 steps for unfinished targets. We averaged within roots before pairing. Only six targets qualified in each condition. Mean capped time was 3,315.12 steps with full history and 3,309.78 with context counts masked. Estimated savings from full history averaged −5.34 steps, with a 97.5% interval of [−56.90, 40.21].

![Figure 2. Two paired tests in the crafting study](figures/feedback.en.svg)

**Figure 2.** Each comparison uses its own scale and control. Both use the same 24 roots. Lines show 97.5% bootstrap intervals over roots.

Full history reduced attempts with unmet prerequisites from 8,020 to 3,345. With the same total budget, this reduction did not yield more qualified skills. Clearing selected records once led to 11 qualifications, consistent with past records sometimes discouraging useful retries. That intervention changed several records together, leaving the cause unresolved.

## 7　Discussion

Two issues separate evidence access from predictive improvement. First, practice can take the agent into states where further exploration depends on the skill. Removing it there can cause long waits. Judging the original investment requires comparison from a common starting point. Second, the independent panel weights local questions equally. A few tool-dependent observations may have little effect on that average. The two studies use different action sets and address different outcomes.

What the agent records also matters for learning. Repeated failure in a context may discourage retries without identifying a missing tool. Most new targets never qualified within budget, limiting what the timing comparison can resolve. New repeatable mining contrasts covered only stone and coal.

## 8　Conclusion

Movement in water and mineral gathering illustrate two ways skills shape evidence acquisition. Skills can sustain exploration or prepare a tool for a later interaction. Prior observations change how the agent spends practice steps. Faster acquisition and more accurate prediction remain separate empirical questions.

---

[English manuscript](manuscript.en.md) · [中文](manuscript.zh.md) · [Appendix](appendix.en.md) · [中文附录](appendix.zh.md) · [References](references.md)
