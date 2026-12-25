# Learn to Act, Act to Learn: Knowledge-Guided Skill Development and Use in Autonomous Agents

**KECRL v29 · A study of practice and deployment under a fixed interaction budget**

## Abstract

If nobody asks an agent to cross a river, why learn to paddle? The evidence a skill might reveal is often hard to assess before acquiring it. We introduce KECRL, which weighs prospective evidence, access to unseen locations, and practice cost under a fixed interaction budget. Once a skill qualifies for reuse, the agent reassesses its value at each location. In a partially observable extension of Mars, we separate knowledge transfer, skill transfer, and subsequent exploration over 64 independent paired streams. Relative to a heuristic that deploys skills by spatial novelty, KECRL reduces mean deployment time from 2,246 to 23 steps per stream and lowers normalized area under the Brier error curve by 0.01053. A factorial follow-up on 48 fresh roots attributes the gain primarily to deployment. Transferring qualified programs cuts practice and qualification steps by 51.1%. Transferring knowledge lowers observed prediction error by 0.04060, yet trajectories guided by that knowledge score 0.00594 worse when both predictors receive the same prior evidence. A simple count-based probe attains lower error. Selective deployment curbs repetition, but turning access into informative experience remains a separate challenge.

## 1　Why learn to paddle if nobody asks you to cross?

Many task-oriented agents start with a given objective. Ask an agent to reach the opposite bank of a river and the goal supplies a reason to practice. If walking will not get it there, paddling might.

> **Receive a task → acquire the required skills → complete the task**

Now remove the task. The agent is still at the water’s edge. It has collected water from shore, but its attempt to walk forward left it in place. It cannot see farther out. It could run another experiment from shore, follow the bank, or spend time practicing a stroke. What experience would make the last choice worthwhile?

We study a second route to learning, in which unresolved questions about the environment motivate the acquisition of abilities.

> **Notice a gap in knowledge → identify a missing ability → develop it → gather evidence → revise beliefs about the world**

**What an agent can do constrains the evidence it can obtain. What it knows shapes what it is willing to practice.** An agent can test whether water replenishes its drink meter from shore. Repeatedly collecting water there will tell it little about what lies beyond its field of view. At times the agent knows only that a route is blocked. We therefore assign value to gaining access even before the agent can identify a specific question on the far side.

The value of access also changes over time. A first stroke may expose new terrain. The next may reveal only more water. After learning to paddle, the agent still has to decide when to set out again. **Can an agent use existing evidence to choose what to practice, when to deploy it, and when to spend its remaining budget elsewhere, before it can observe the payoff?**

We make three contributions. **First**, KECRL links local questions to executable transitions and uses past arrivals to estimate the potential of unseen locations. **Second**, we separate the value of a sequence of practice attempts from that of a single deployment and test the two choices independently. **Third**, we transfer evidence and qualified skills separately, then rescore trajectories with equal prior evidence to distinguish the predictive benefit of inherited observations from the consequences of acting on them.

## 2　Related work

**Where learning goals come from.** Temporal abstraction makes a multi-action policy available as a decision unit [1](https://www.sciencedirect.com/science/article/pii/S0004370299000521). Intrinsically motivated goal exploration and CURIOUS let learning progress shape the practice curriculum [2](https://www.jmlr.org/papers/v23/21-0808.html) · [3](https://proceedings.mlr.press/v97/colas19a.html). Count-based methods prioritize rare experience, while self-supervised curiosity uses prediction errors [4](https://arxiv.org/abs/1606.01868) · [5](https://proceedings.mlr.press/v70/pathak17a.html). Reward-free exploration separates data collection from planning for subsequent rewards [6](https://proceedings.mlr.press/v119/jin20d.html). We examine an intervening decision. When an operation is blocked, should the agent pay to learn another way to act?

**Actively learning about an environment.** Plan2Explore anticipates novelty, active world model learning uses predictive progress, and active model estimation explicitly targets transition error [7](https://proceedings.mlr.press/v119/sekar20a.html) · [8](https://proceedings.mlr.press/v119/kim20e.html) · [9](https://proceedings.mlr.press/v124/tarbouriech20a.html). Expected error reduction and prediction-oriented active learning make the value of a sample depend on the predictions of interest [10](https://mlanthology.org/icml/2001/roy2001icml-optimal/) · [11](https://proceedings.mlr.press/v206/bickfordsmith23a.html). Causal curiosity and targeted interventions address latent factors and subgoal structure [12](https://proceedings.mlr.press/v139/sontakke21a.html) · [13](https://proceedings.mlr.press/v267/khorasani25a.html). Our unit of evidence is a material, an action and an outcome field. We evaluate predictions of these local responses on fresh maps.

**Skill discovery and selective practice.** Deep skill graphs link exploration to planning. Subsequent work considers which edges merit further practice and which features define transferable subgoals [14](https://proceedings.mlr.press/v139/bagaria21a.html) · [15](https://rlj.org/papers/bagaria2025intrinsically) · [23](https://arxiv.org/abs/2609.36473). EES extrapolates competence after practice and evaluates it under a distribution of future tasks. Deliberate Practice jointly models time to mastery and the returns of plans a skill unlocks [16](https://arxiv.org/abs/2402.15025) · [17](https://arxiv.org/abs/2608.13415). In the absence of a specified downstream task, KECRL values practice by prospective evidence. It reassesses each location at deployment, allowing a qualified program to remain idle.

**Knowledge and competence.** Voyager and RoboSkill feed executable programs back into exploration, while ProPlay rehearses actions in a procedural model [18](https://arxiv.org/abs/2305.16291) · [24](https://arxiv.org/abs/2609.37810) · [25](https://arxiv.org/abs/2606.12780). Recent work compares curiosity and competence, separates model and policy transfer, and evaluates experience by predictive generalization or task sufficiency [19](https://escholarship.org/uc/item/0f04713z) · [20](https://arxiv.org/abs/2611.13113) · [21](https://arxiv.org/abs/2609.07575) · [22](https://arxiv.org/abs/2607.04409). Language-agent studies document premature reliance on priors and use downstream feedback during training to encourage pre-task exploration [26](https://arxiv.org/abs/2605.16143) · [27](https://arxiv.org/abs/2604.18131). We cross the transfer of environmental summaries and qualified programs from the same donor. Adding donor counts to the recorded trajectories of recipients that lacked them lets us ask whether acting on prior knowledge changed the predictive value of subsequent experience.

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

Direct probes are ranked by uncertainty $U$. To value access to a question, we use the expected squared change $E$ of its predictive mean after one additional observation. Both scores are normalized to one before any observations.

$$
U(n,h)=\frac{4p(1-p)}{n+1},\qquad E(n,h)=\frac{36p(1-p)}{(n+3)^2}. \tag{2}
$$

We average across fields. Residual demand at a location is the largest $E$ among operations still untried there. After a blocked move, the agent may recheck the same material at a new site, weighing expected gain against historical health loss. Risk records retain every movement request, including fatal failures.

### 4.2　From a blocked site to a reusable program

A skill program template (SPT) specifies a family and its candidate programs. The contact family offers three operations followed by an advance. The propulsion family offers the four two-step strings over two stroke primitives. Binding a template to a material and an arrival request produces a skill program instance (SPI) with a learning specification and success criterion. The controller (Policy) tests candidates in randomized order. A trial must complete its sequence, reach the requested cell and survive. The first successful program is frozen. It becomes a callable Module only after passing at two additional sites excluded from practice. A failed check retires the candidate and leaves its cost on the ledger.

### 4.3　Valuing what lies out of view

Let $T$ be the blocked targets of one material that a new skill could serve. In the union of their neighborhoods, let $H$ count unseen cells and $b$ be the largest residual demand at a visible or remembered but unvisited cell. The agent estimates demand $f$ beyond the frontier from neighbors revealed by previous successful arrivals through the same material. It backs off to residuals over known materials with one unit of prior mass. An arrival can expose up to three new neighbors, motivating separate estimates of access $A$ and evidence opportunity $G$.

$$
A=\min(8,H/3),\qquad G=\min(8,b+Hf/3). \tag{3}
$$

The access term gives an unseen region value before a specific question is known. The evidence term includes both a located question and possible evidence beyond it. The two terms share geometry, so their weights do not measure the separate contributions of two motives.

### 4.4　Practice now or deploy later?

For an instance with $r$ candidates left, the agent estimates the chance $\pi_s$ that a viable program remains using attempts on other materials in the same family. For each affordable depth $d$, it estimates the chance $q_s(d)$ of finding a successful candidate, a proxy $C_s(d)$ for practice and qualification cost, and a practice score.

$$
\begin{aligned}
q_s(d)&=\pi_s d/r,\qquad C_s(d)=3\sum_{j=0}^{d-1}(1-\pi_s j/r)+6q_s(d),\\
V_{\mathrm{learn}}(s)&=\max_{1\le d\le r,\,3d+6\le B_{\mathrm{left}}}
\{q_s(d)(0.6G+0.4A)-0.045 C_s(d)\}.
\end{aligned} \tag{4}
$$

The remaining budget is the smaller of the life and stream allowances. The agent reserves up to three steps per attempt and six for verification, then replans after one trial. A qualified program incurs only its immediate cost. For a single destination and sequence length $\ell$ including orientation, we use

$$
V_{\mathrm{use}}(s)=\frac{0.32}{\ell}\max\{b,\mathbf 1[H>0]f\}. \tag{5}
$$

Care takes priority. Otherwise, verification, practice, deployment, ordinary movement, and direct probes compete on the same menu. The agent waits if no positive score is available. Equations (4) and (5) use fixed scales to rank heterogeneous opportunities. We test these heuristics under identical interaction budgets.

## 5　Experimental design

**Environment and budget.** We use Mars, derived from Crafter [28](https://arxiv.org/abs/2109.06780) · [29](https://arxiv.org/abs/2410.08126), with fixed mechanics and fresh layouts. We add two stroke primitives. A pair of different strokes permits entry into unoccupied water directly ahead. Program search determines the sequence. Each independent root has one donor and 21 recipient conditions, each receiving 4,200 steps with at most 420 per life. The 64 roots yield 1,344 recipient trajectories. Conditions share map and action seeds by life index within a root. Death changes how many maps a policy encounters. Donor, recipient, and controlled evaluation maps are disjoint. Independent processes reproduce trajectories byte for byte.

**Readout and inference.** Each root covers two operations on each of ten materials, with four independent maps per question, yielding 5,120 one-step labels. A root, the unit of inference, indexes one independent set of paired streams. Positive control-minus-target error favors the target. We use one-sided sign flips with Holm correction separately for competition, transfer, and mechanism families. Prediction contrasts require adjusted $p<0.05$, a positive lower endpoint of a paired 95% bootstrap interval and a point improvement of at least 0.005. Intervals are marginal.

**One donor, four starting conditions.** A full v29 agent starting empty supplies the donor. K receives materials, outcome counts, traversability history, health-loss summaries and post-arrival material frequencies. S receives qualified programs and contracts. Two additional conditions receive neither bank or both banks (KS). Each recipient starts on a fresh map. For each skill endowment $s$, denote the actual trajectories without and with inherited knowledge by $\tau_{0s}$ and $\tau_{1s}$, and the donor counts by $D$. We apply the following decomposition using counts at every checkpoint, then average equally over the two skill endowments.

$$
\begin{aligned}
L(\tau_{0s};0)-L(\tau_{1s};D)
={}&\underbrace{L(\tau_{0s};0)-L(\tau_{0s};D)}_{\text{readout}}\\
&+\underbrace{L(\tau_{0s};D)-L(\tau_{1s};D)}_{\text{trajectory}} .
\end{aligned} \tag{6}
$$

The first term changes the predictor on an unchanged trajectory. The second gives both predictors the same historical counts, included exactly once. It captures the entire trajectory difference induced by online access to knowledge, including changes in risk exposure and opportunities.

**Attributing the joint effect.** The original joint heuristic changes both practice and deployment. After seeing the main results, we designed a separate $2\times2$ follow-up on 48 fresh roots. We locked its analysis, interventions, and stopping rule before collecting those roots. All four empty-bank conditions share v29 probes, risk handling, care, qualification and budget. The reference practice rule scores the number of seen but unvisited targets and local uncertainty. The reference deployment rule uses spatial novelty alone. We analyze this follow-up separately.

## 6　Results

### 6.1　What became visible after learning to paddle?

The empty-bank agent in root 0 collected water from shore at step 26. Attempts to walk into three water cells at steps 27, 29, and 34 all failed, moving the predicted probability of success from $1/2$ to $1/5$. Starting at step 29, five candidate programs failed. The sixth entered water at step 44. The agent verified the same program at two further sites and registered it at step 49. Three deployments later, a patch of grass came into view. At step 59 the agent stepped onto it.

![Local observation history in root 0](figures/trace.en.svg)

**Figure 1. Local views reconstructed from the recorded trajectory.** All panels show the same coordinates. The dark line traces the path from step 26. Pale cells had not yet been observed.

Across empty-bank runs, agents registered 125 modules, 61 for contact and 64 for propulsion. Of 682 deployments, 679 succeeded. In a post hoc replay, 530 successful deployments revealed a previously unseen location on that map across 57 roots. In 107 cases across 49 roots, the very next decision yielded a sample for an evaluated field at a newly revealed location. Just 13 deployments revealed a material type new to the stream. Most new locations offered opportunities to test familiar materials again.

### 6.2　Which decisions improved prediction?

**Table 1. Empty-bank comparison.** The first nine rows cover the focal policy and eight competitors. The last two are mechanism controls. Entries are means over 64 roots. Probes are deliberate interactions, development includes practice and qualification, and deployment counts primitive steps. Literature-inspired rules run on the shared local interface.

|Policy|Area ↓|Final ↓|Probe steps|Development|Deployment|
|---|---|---|---|---|---|
|KECRL|0.075389|0.040723|64.56|59.56|23.38|
|Basic|0.073858|0.039923|67.84|0.00|0.00|
|Count + basic|0.069332|0.034418|183.67|0.00|0.00|
|Count + joint|0.069391|0.032066|201.31|62.06|27.91|
|Local EER|0.075974|0.041037|52.19|36.08|743.09|
|Information|0.073413|0.037173|166.00|16.05|364.25|
|Local EES|0.075083|0.039583|64.45|87.16|26.48|
|Budget|0.074475|0.039013|64.31|85.39|36.95|
|Progress|0.074610|0.040170|62.16|40.89|13.27|
|Fixed pair|0.085915|0.047109|38.92|72.59|2246.27|
|No calls|0.075259|0.039672|63.20|59.72|0.00|

The reference heuristic spent over half its budget deploying skills. Switching to KECRL reduced mean deployment from 2,246.27 to 23.38 steps and improved error area by 0.01053, 95% interval [0.00684, 0.01410], Holm $p=0.00010$. Disabling deployment gave a similar error. KECRL met the superiority criterion against none of the eight competitors. Basic actions with count-based probes gave the lowest area and spent about 2.8 times as many steps probing as KECRL. Under identical count probes, adding skills yielded an estimated improvement of −0.00006 [−0.00241, 0.00236].

**Table 2. Crossing practice and deployment rules.** Each cell averages 48 fresh paired roots. The reference rules use local gaps for practice and spatial novelty for deployment.

|Practice|Deployment|Area ↓|Develop|Deploy|Probe|Deaths|
|---|---|---:|---:|---:|---:|---:|
|Local gap|Novelty|0.084778|70.71|2221.06|39.46|13.48|
|Evidence demand|Novelty|0.085405|54.54|2211.19|41.92|13.10|
|Local gap|Evidence demand|0.074355|81.08|19.71|63.85|15.69|
|Evidence demand|Evidence demand|0.073883|60.79|17.90|67.29|16.19|

**Deployment accounts for the gain.** Under the two practice rules, demand-based deployment improved area by 0.01042 and 0.01152. The average improvement was 0.01097 [0.00794, 0.01413], positive in 39 of 48 roots, Holm $p=0.00003$. Changing the practice score reduced development steps under both deployment rules, yet the error improvement was −0.00008 [−0.00240, 0.00233], Holm $p=0.526$. The joint improvement was 0.01089 [0.00692, 0.01497], Holm $p=0.00004$. Both demand-based deployment groups also experienced more deaths. Restraining deployment changed subsequent exposure and exploration, with a trade-off between prediction and survival.

### 6.3　What does each bank transfer?

**Table 3. Four transfers from a shared donor.** Live area uses the evidence actually held. Common area gives every predictor the same donor counts. Costs refer to recipients.

|Banks|Initial|Live ↓|Common ↓|Development|Deployment|
|---|---|---|---|---|---|
|Empty|0.250000|0.075389|0.028098|59.56|23.38|
|K|0.037359|0.033149|0.033149|57.63|19.17|
|S|0.250000|0.073051|0.027271|30.67|31.05|
|KS|0.037359|0.034091|0.034091|26.63|3.16|

**Practice saved.** Averaging over the two K conditions, transferring S reduced development from 58.59 to 28.65 steps, saving 29.95 [27.62, 32.27] with savings in every root. This was 51.1% of development and 0.71% of the total budget. Every condition spent all 4,200 steps. The live-area improvement from skills was 0.00070 [−0.00063, 0.00198].

**Different uses of identical programs.** S and KS receive identical programs within each root. Adding K cut deployment from 31.05 to 3.16 steps, a difference of 27.89 [19.37, 38.41]. S succeeded on 898 of 906 calls to inherited programs. KS made only 75 calls, all successful. Knowledge changed both the opportunities encountered and the calls selected, so the difficulty of attempted cases can differ.

### 6.4　Where did the prediction gain come from?

Applying Eq. (6), knowledge lowered live area from 0.074220 to 0.033620. All 64 roots improved, by a mean of 0.040600 [0.038100, 0.043269]. Yet adding donor counts to the original no-K trajectories alone brought error down to 0.027685. The observed gain decomposes into readout and trajectory terms.

$$
0.040600 = 0.046535 + (-0.005935). \tag{7}
$$

With equal prior counts, only 2 of 64 roots favored online guidance. The trajectory interval was [−0.006787, −0.005117]. On average, the donor already cleared the direction threshold and matched the independent labels on 17.14 of 20 questions. Restricting evaluation to questions with weak donor evidence still gave a negative trajectory term, −0.011736 [−0.016736, −0.006786]. Thus the gap was also present where prior evidence left substantial room for improvement.

![Paired error-area contrasts](figures/interval.en.svg)

**Figure 2. Prediction gains depend on the comparison.** Points show paired means and bars show marginal 95% intervals. Positive differences favor the focal intervention. The first two rows score the same trajectories with live and common prior evidence.

**Risk and evidence.** Averaged over recipients with K, risk-aware ranking with rechecks disabled reduced repeated same-material deaths on ordinary moves by 2.56 [1.93, 3.19] per root. Relative to legacy movement, the full rule reduced total deaths by 2.34 [1.55, 3.10] but yielded a common-area improvement of −0.00141. For questions with one or two donor observations, rechecking improved area by 0.00054, with ties in 55 of 61 eligible roots. Reducing loss of life and improving prediction can favor different choices.

## 7　Discussion

**Does reaching a site make the outcome measurable?** In Figure 1 the agent probed water at steps 50, 53, and 56. Its drink meter was full each time. An increase could not be observed, although other unsaturated fields could still update. The location was new but the response of interest was censored by the agent’s state. Equation (3) anticipates spatial opportunity without predicting which field will still be measurable on arrival.

**Why counts are competitive.** The panel weights two operations per material equally. Many can be attempted from an adjacent cell. Prioritizing under-sampled operations aligns closely with that objective. Opening a new stretch of water often exposes familiar materials. A wider-ranging explorer can therefore score worse. To test whether a skill enables a previously infeasible experiment, an evaluation would need to track which questions were reachable before acquisition.

**Scope.** Two predefined families and fixed mechanics let us audit programs, qualification and deployment. Empty-bank agents spent only about 60 of 4,200 steps on skill development. Transferring skills strongly affects that small component but frees little of the overall budget. The trajectory term in Eq. (6) also includes the effects of traversability and risk summaries. Isolating the influence of a single belief requires changing it at the same decision state.

## 8　Conclusion

An agent can have a reason to learn to paddle even without a crossing task. A stroke can bring a new site within reach and make a local experiment possible. KECRL draws on experience when choosing what to practice and when to deploy a retained program. The factorial study locates the prediction gain over the reference heuristic in the deployment decision. Reducing practice, curbing repeated deployment, and improving predictions from prior data are all achievable here. None guarantees more informative subsequent experience. The value of a skill depends both on where it takes the agent and on which possible outcomes the agent can still distinguish when it arrives.

---

[English manuscript](manuscript.en.md) · [中文](manuscript.zh.md) · [Appendix](appendix.en.md) · [中文附录](appendix.zh.md) · [References](references.md)
