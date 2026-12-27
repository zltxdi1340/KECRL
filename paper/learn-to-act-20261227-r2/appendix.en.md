# Appendix

## A Implementation of the exploration policy

### A.1 Motion, observations and cost

Free exploration uses local semantic observations on $48\times48$ maps in Mars (revision `d705e19f299a`). The default-rule movement and initial crafting studies add two stroke primitives. The native studies retain the environment's original action set. The common care routine reacts to nearby threats, food and water opportunities, low energy and known water locations. The policy receives neither the map outside its view nor the questions on the prediction panel.

A site is indexed by life and local coordinates. The movement record registers survival with displacement. Direct interactions measure positive inventory changes in wood, drink, sapling, stone, coal, iron and diamond. Repeated measurements of the same operation, site and material are filtered for the online movement estimator. The later offline mineral readout keeps every valid trial, including failures.

Write $J$ for the seven fields and $F$ for those below inventory capacity. A direct probe scores $0.32(D+T)/\ell$, where

$$
D=\frac{1+\sum_{k\in F}h_k}{1+\sum_{k\in J}h_k}
\frac{1}{|F|}\sum_{k\in F}\frac{2}{2+n_k}.
$$

An empty $F$ gives zero. A turn is issued as a movement command. A required turn that offers a fresh movement observation contributes $T=2/(2+n_{move})$, otherwise $T=0$. Before a direct interaction the controller checks its alignment. An untested material scores 0.30 for movement. After observing it, a normally traversable destination with $v$ visits scores $0.07(h/n)/(1+v)-0.32R$. Risk $R$ is mean fractional health loss on movement requests toward that material, with death counted as one. A fresh movement test of a blocked material scores $0.32(E-R)-0.045$.

### A.2 Frontier estimate and practice

Let $e(u)$ denote the maximum remaining demand over both operations on material $u$. Write $m_z(u)$ for the number of previously unseen neighbors of material $u$ revealed after successful arrivals through $z$. With observed vocabulary $Z$,

$$
f_z=\frac{(1+\sum_{u\in Z} e(u))/(1+|Z|)+\sum_u m_z(u)e(u)}
{1+\sum_u m_z(u)}.
$$

The first term supplies one smoothed prior observation. Contact programs try direct interaction, placing stone or placing a table followed by advancing. Propulsion uses the four ordered pairs of stroke actions. A family with $M$ programs has $r$ remaining after earlier attempts. Each other material tried at or beyond the same attempt index in that family votes $v_i=1$ for any success in the remaining range, zero otherwise. For $N$ votes,

$$
\pi_s=\frac{4r/(M+r)+\sum_i v_i}{4+N},\qquad
C_s(d)=3\sum_{j=0}^{d-1}(1-\pi_s j/r)+6q_s(d).
$$

The immediate credit is $I_s=0.32(T+\iota D)$, where $\iota$ indicates a new direct probe at the start of the program. Remaining budget is the smaller of life and stream budgets. The call rule recomputes demand without the alternative-route exclusion. Checks at eligible locations score 2. This is a finite program search with fixed score scales. A candidate success probability concerns discovery of a program, not passage of its independent checks.

### A.3 Technology extensions

The public interfaces include six manufacturing targets (wood, stone or iron pickaxes and swords) and three placement targets (table, furnace and stone). Five gathering targets arise from observed resource gains. A first success provides a candidate with observed local conditions. Independent checks take place in two distinct later lives. A failed check retires that version. Calling a registered program requires matching its contract.

For a manufacturing or placement attempt, $n_c$ counts attempts in the same action and context. The context includes resource and tool inventory, nearby stations and, for placement, the material ahead. With $a$ attempts of the action and $h$ successes across contexts, the score is

$$
0.32\left(0.6\frac{2}{2+n_c}+0.4\frac{1+h}{2+a}\right)-0.045.
$$

An applicable call scores $0.32\cdot2/(2+n)$ for $n$ observations of the relevant output in the response context. A check scores 2. The controller can always select primitive actions. A call changes which programs compete and at what priority. The technology score does not read a verified causal graph.

## B Frozen movement comparison and temporal controls

### B.1 Prediction protocol

Each of 48 paired streams supplies four new one-step maps per material and operation. The ten materials are tree, water, grass, stone, coal, iron, diamond, sand, path and lava. Movement measures survival with displacement. The interaction question measures wood for tree, drink for water, sapling for grass, the matching resource for minerals, and stone for sand, path and lava. We weight the 20 questions equally. The checkpoints at 0, 1,050, 2,100, 3,150 and 4,200 steps receive trapezoidal weights $(1,2,2,2,1)/8$. The 15 arms cost 3,027,840 steps including the shared evaluation maps. Map seeds start at 2,130,000,000 plus one million times role, 10,000 times stream and episode index. Online and evaluation roles are 2 and 3.

We compare each policy to the revised controller on the same streams. We use 100,000 one-sided paired sign flips with a plus-one correction, Holm correction over fourteen comparisons and 20,000 paired bootstrap draws. A pass requires adjusted $p<0.05$, a positive lower interval endpoint and at least 0.005 mean improvement before rounding. Overall superiority required all eleven competitor passes. Table 2 and Figure 5 show the full comparison. The final three rows are separate ablations. All baselines implement decision rules on the shared action interface. The count probe assigns weight 1 to an unseen material–operation pair and averages $2/(n+3)$ across sampled fields otherwise. Random practice keeps the practice trigger of the count policy with skill decisions, then samples a proposed instance and a bearing uniformly in turn.

**Table 2.** All movement comparisons. Positive differences favor the revision. The final three rows are ablations.

| Policy | Area | Difference and 95% interval | Holm p | Pass |
| --- | ---: | ---: | ---: | ---: |
| Revised controller (v30) | 0.068546 | Reference | — | — |
| Earlier controller (v29) | 0.074806 | +0.0062597 [+0.003098, +0.009509] | 0.001760 | Yes |
| Earlier probe, basic actions | 0.074494 | +0.0059479 [+0.002935, +0.009022] | 0.002070 | Yes |
| Counts, basic actions | 0.070119 | +0.0015733 [-0.002119, +0.005430] | 0.852431 | No |
| Counts, earlier skill rule | 0.067028 | -0.0015176 [-0.003940, +0.000943] | 1.000000 | No |
| Local expected error reduction | 0.077732 | +0.0091857 [+0.005862, +0.012558] | 0.000240 | Yes |
| Information mixture | 0.072853 | +0.0043070 [+0.000810, +0.008095] | 0.073019 | No |
| One practice trial | 0.076725 | +0.0081788 [+0.005103, +0.011307] | 0.000140 | Yes |
| Local budget allocation | 0.077567 | +0.0090208 [+0.005681, +0.012546] | 0.000140 | Yes |
| Learning progress | 0.074935 | +0.0063887 [+0.003282, +0.009474] | 0.001760 | Yes |
| Counts, random practice | 0.070482 | +0.0019362 [-0.001031, +0.004900] | 0.539095 | No |
| Practice whenever possible | 0.075880 | +0.0073340 [+0.003543, +0.011100] | 0.002070 | Yes |
| Revised probe only | 0.067092 | -0.0014534 [-0.005207, +0.002435] | 1.000000 | No |
| Revised practice only | 0.073545 | +0.0049988 [+0.001827, +0.008329] | 0.015470 | No |
| New probe, basic actions | 0.067485 | -0.0010614 [-0.004037, +0.001925] | 1.000000 | No |

![Figure 5. Mean paired differences with individual 95% intervals. Positive values favor the revision. The vertical dashed line marks the minimum effect.](figures/05-movement.en.png)

Changing the probe alone given the revised practice rule saved 0.0049988, just below the threshold. The revised probe changes support weighting, handling of full inventory and credit for turning together.

### B.2 Does the timing of removal matter?

In 48 additional diagnostic streams, 39 proposed calls. Measured 210 steps after a first proposal, loss improvement relative to skipping one call was −0.002575 [−0.010570, 0.004927]. Relative to disabling all subsequent calls it was 0.027169 [0.015758, 0.038759]. At 31 first calls the four neighbors were water. Persistent removal could leave the agent stranded. From the beginning of the stream the integrated improvement over the same probe with basic actions was −0.001486 [−0.004111, 0.001186].

An earlier, separate transfer study used 64 streams. Importing old environment records reduced mean loss area from 0.074220 to 0.033620 across skill conditions. Scoring the trajectories that had explored without these records after merging them into the predictor yielded 0.027685. With the same old information available at scoring, online guidance had no demonstrated advantage. The comparison distinguishes information already in the predictor from the effect of using it to act.

## C From action histories to predictions

### C.1 Shared prefixes and independent continuations

Each prefix costs 1,260 steps and each branch another 3,360. A new life starts at the split. Initial map identities are paired by life index. The duration and number of lives can diverge. The table counts the prefix once per stream. Panel tests and audit replays are separate.

**Table 3.** Exploration costs. Common histories are counted once per stream.

| Diagnostic | Streams | Branches | Exploration steps |
|---|---:|---:|---:|
| v34 context | 24 | 4 | 352,800 |
| v35 families | 40 | 5 | 722,400 |
| v36 wood | 32 | 5 | 577,920 |
| v37 native Mars | 48 | 5 | 866,880 |
| v38 native Crafter | 12 | 5 | 216,720 |

In v34, allowing calls increased new contrasts from 5 to 19. Keeping context counts reduced active attempts with unmet prerequisites from 8,020 to 3,345. Both groups qualified 6/115 new stream–target combinations. Masked minus retained time was −5.34 steps, paired 97.5% interval [−56.90, 40.21]. A separate partial reset changed several histories at once and qualified 11/115. These interventions change stored frequencies during free exploration. Section 5.5 instead changes access to a specific equipment recommendation.

### C.2 Aggregation rule and controls

A qualifying mining contrast requires a failed interaction with no pickaxe, then inventory gains in two different lives with only one type of pickaxe, identical across those successes. Exclude death, sleep, movement, turning, full inventory, ambiguous changes and known stone placements in that life. A prefix may provide part of the sequence. Exclude all completed prefix cases (4, 10 and 7 in v34, v35 and v36). Under the stricter rule requiring both gains after branching, v35 gave 1 and 24 with calls off and on. Counts summarize experiences within streams.

**Table 4.** Five interventions on the same 40 streams. Coverage counts mineral and equipment conditions.

| v35 branch | Stone | Coal | Total | Cells / 640 | Conditional loss | Pooled loss |
|---|---:|---:|---:|---:|---:|---:|
| Calls off | 5 | 2 | 7 | 230 | 0.167942 | 0.212497 |
| Manufacture and place | 11 | 3 | 14 | 241 | 0.163767 | 0.210868 |
| Gathering only | 21 | 6 | 27 | 260 | 0.157885 | 0.209703 |
| All calls | 21 | 11 | 32 | 267 | 0.154918 | 0.210160 |
| Retry named actions | 9 | 2 | 11 | 241 | 0.164549 | 0.210019 |

The external predictors use $(1+h)/(2+n)$, with and without conditioning on equipment. The independent panel crosses four minerals and four equipment choices with four fresh maps each. The 40 streams share 2,560 panel trials across arms. The conditional improvement was 0.013023 [0.008930, 0.017305] and the pooled improvement 0.002337 [−0.001201, 0.005496]. Neither stone nor iron pickaxes were observed alone in valid natural mineral trials. Test cells are equally weighted regardless of encounter frequency.

![Figure 6. Selected trajectory in v36, ordered by event. Both branches could act on the tree. The branch without the wood call obtained stone earlier but both displayed successes occurred in the same life.](figures/06-trace.en.png)

In v36, adding wood calls to other calls increased contrasts by 0.6875 per stream [0.46875, 0.90625]. Enabling only wood relative to no calls added 0.5625 [0.34375, 0.78125]. Material memory raised the score for direct probes of previously productive materials. It exceeded all calls by 0.53125 [0.25, 0.8125] contrasts per stream. It paid 12,207 probe steps versus 7,015 under all calls. No prediction panel accompanied this second cohort. The trace is selected after inspection. The intervention changes the entire continuation.

### C.3 Native actions

Each row below uses 12 new streams. Triplets give calls off, all calls and material memory in that order. Coverage counts stream–mineral–equipment cells out of 192, including valid failures. Each row uses 768 independent one-step panel tests shared across arms. Rule sets B, C and D correspond to `world_npc_ach`, `world_terr_ach` and `world_terr_npc_ach`.

**Table 5.** Native actions. Each entry lists calls off, all calls and material memory.

| Rules | Contrasts | Coverage | Brier loss |
|---|---:|---:|---:|
| Mars default | 4 / 6 / 15 | 71 / 79 / 94 | .1647 / .1568 / .1388 |
| Mars B | 0 / 0 / 0 | 50 / 54 / 55 | .1919 / .1872 / .1861 |
| Mars C | 0 / 6 / 12 | 68 / 76 / 80 | .1901 / .1824 / .1811 |
| Mars D | 0 / 0 / 0 | 50 / 50 / 57 | .2032 / .2032 / .1999 |
| Crafter | 1 / 12 / 20 | 58 / 64 / 69 | .1840 / .1762 / .1700 |

In B, empty hands yielded stone and coal in 48/48 trials each. In C, stone was obtained on 24/48 trials with bare hands and 18/48 with a wooden pickaxe. The contrast can arise with stochastic yields. In D, off and on each covered just two cells with a pickaxe. In Crafter, wood only yielded nine contrasts and other calls alone one. The loss improvement for all calls over off was 0.00778 [0.00284, 0.01276]. The shared dependency on wood makes this a check of an upstream link.

In order of default, B, C and D, all calls minus calls off changed coverage per stream by +0.67 [−0.17, 1.50], +0.33 [−0.67, 1.33], +0.67 [0.08, 1.33] and 0 [0, 0]. The corresponding Brier loss differences were −0.0079 [−0.0182, 0.0018], −0.0047 [−0.0198, 0.0101], −0.0076 [−0.0156, −0.0008] and −0.00003 [−0.00095, 0.00099]. These are individual paired 95% intervals without multiplicity adjustment. In C and D, stone blocks can yield wood, limiting generalization of the default route.

In the native Mars audit, serialization omitted absent counter keys. Before main panel labels were created, the auditor was amended to insert two zeros only when both counts were absent and the original actions, decisions and paid steps independently showed zero technology attempts. Other mismatches still fail. The trajectories and scoring rules were unchanged.

## D From records to qualification

### D.1 Controlled task

For each of four rule sets we held out coal, iron or diamond in four sequences apiece. Stone and the other two targets served as sources. A target appears two cells away on a cleared patch of a $24\times24$ map. The learner receives a one-hot bearing and selects empty hands, a wooden, stone or iron pickaxe supplied at reset. One move and one interaction cost two steps. Only valid contacts count toward equipment evidence. A frozen survey covers four tools by four bearings. A suggestion requires at least two valid contacts with no failures and uses the predetermined tool order to break ties. Without advice, the learner cycles through equipment by batch until a practice success.

A 12-unit tanh hidden layer maps bearings to four action logits with an additional linear mineral-specific bias. Each source uses ten updates with four support and four query trials each. Policy gradients use normalized binary returns, zero discount and no entropy bonus. First-order MAML takes a support step of 0.15 and applies the query gradient with Adam at 0.03. Pooled training averages both losses at the initial policy with equal interactions and outer updates. We evaluated isolated initializer candidates, leaving the active template unchanged.

Each route uses 576 source steps and a 32-step target survey. Practice uses 32 steps and qualification 40. Another 40 steps score separate resets. Every branch runs to completion. Checks occur before practice and after 4, 8, 12 and 16 trials. Target times include qualification and practice through first passage. Across branches, 48 sequences cost 245,760 steps. Intervals use 20,000 within-world and held-out-mineral stratified bootstrap samples (seed 390312).

**Table 6.** Common target records on 48 sequences. Immediate and ever are counts out of 48.

| Initializer | Capped steps | Immediate | Ever | Initial test | Final test |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 72.00 | 0 | 0 | 26.56% | 35.94% |
| FO, one source | 61.33 | 5 | 14 | 56.77% | 65.10% |
| FO, two sources | 43.33 | 16 | 30 | 76.04% | 86.46% |
| FO, three sources | 24.67 | 32 | 43 | 90.10% | 96.88% |
| Pooled | 10.00 | 46 | 47 | 98.44% | 99.48% |
| Bearing rule | 8.00 | 48 | 48 | 100.00% | 100.00% |

![Figure 7. The shared equipment record isolates the effect of the starting controller. FO denotes first-order training after one, two or three source tasks.](figures/07-start.en.png)

Figure 7 separates pre-practice success and time to criterion. With the same target record, changing access to records during source training changed 34 of 48 initializers. Three qualified earlier, two later and 43 tied. Ever passing was 43 versus 41. Equal mean capped times leave differences in qualification unresolved.

### D.2 Reusing exploration records (post hoc)

We crossed 12 native exploration donors and 12 controlled recipients within each world. An eligible recommendation requires at least two observed successes without failure for the same tool and mineral. Test labels never enter advice. A missing recommendation preserves the recipient's original choice. We simulated fixed equipment inputs on the same recipient seeds. The resulting lookup table transfers no policy weights, locations, inventory or action sequences. The 54,528 reconstruction and check steps include repeated recipients. We resample donors by world and recipients by world and held-out mineral, independently, with shared indices across arms (20,000 draws, seed 400317). The 576 pairs reuse 48 donors and 48 recipients.

**Table 7.** Savings relative to no advice. Intervals resample both donors and recipients.

| Source of advice | Advised / 576 | Steps saved | Individual 95% interval |
|---|---:|---:|---:|
| Calls off | 108 | 0.39 | [0.00, 1.03] |
| Wood only | 120 | 0.75 | [0.17, 1.61] |
| All except wood | 124 | 0.75 | [0.14, 1.67] |
| All calls | 132 | 0.92 | [0.17, 1.94] |
| Material memory | 156 | 1.61 | [0.33, 3.31] |

Material memory minus all calls saved 0.69 steps [−0.22, 1.97]. Under all calls the overall pass rate rose by 1.74 points [0.00, 4.69] relative to no advice. Requiring only a single success increased advice to 148 pairs with a mean saving of 1.25 steps. Historical exploration costs are excluded.

For a descriptive decomposition let $g_i$ be recipient $i$'s capped saving with a dedicated survey and $W_{ij}$ the presence of advice from history $j$. On these all-call records, the observed saving in each pair equals $W_{ij}g_i$. Of 72 coal, 84 iron and 144 diamond pairs involving recipients with positive $g_i$, advice covered 20, 0 and 0 respectively. The 48 recommendations for iron occurred elsewhere. Across the same 300 pairs, calls off, all calls and material memory supplied advice in 8, 20 and 32 cases respectively. We defined this subset using outcomes observed after the survey. The loadout groups in Figure 4 likewise use controlled test outcomes only for reporting. The sum of paired savings was 528 steps out of 8,448 when dedicated savings were repeated across all donors. The ratio 6.25% describes these paired tables. It does not estimate the effect of intervening to fill the gaps.

## E Controlled studies and deployment

### E.1 Crafter

The Crafter knowledge study used one correct initial stone-pickaxe entry, a wrong wooden-pickaxe entry and an unresolved wooden-sword entry. Its 90 entries cluster within 30 streams. The injected rule required two units of wood. A successful craft with one challenges that lower bound. All initialized arms retained the correct entry. Direct experience filled the sword slot but left the incorrect pickaxe slot active. Across 15 downstream trials per stream, chains leading to a stone pickaxe succeeded in 450/450 versus 130/450 trials under verification and experience updates. The fixed zero-variance rule closed secondary confirmatory testing, so these downstream totals are descriptive.

In a separate comparison, independently adapting a new instance yielded 1,076/1,152 successes. Checking a frozen controller on the new instance before reuse yielded 1,086/1,152. The 48-root paired difference was 0.868 percentage points [−0.896, 2.632]. Its lower bound exceeded the prespecified −4.167 margin. Updates fell from 13,824 to 11,520 while charged interactions rose from 172,839 to 175,438. All 48 reuse checks passed. These results apply to one predefined opportunity.

### E.2 Placement

In the ALFWorld panel each stream shared the same final eight episodes across arms. Static, correction only, prior only and both achieved 28, 56, 156 and 312 successes out of 320. We computed $(Full-K)-(S-Static)$ per stream and used a paired $t$ interval with 39 degrees of freedom. Each implementation needed two passes in three independent qualification cases. One case failed on all 80 attempts across the two prior settings. The controller issued no candidate action in 34 cases, and the environment returned `Nothing happens.` in 46. All remained in the analysis. A pooled training diagnostic also reproduced the target policies. These data isolate complementary constraints on execution.

The same observations from a paired probe were available to all four arms. Only the correction arms removed the false opening requirement. When enabled, one Adam update combined two equally weighted source gradients. Each of four ordinary instances used twelve Adam updates at learning rate 0.003. The new instance received only a specification. Each prior condition shared one frozen qualification decision across knowledge arms. Final evaluation used four held-out training floors with two episodes each and a 60-step limit. All 728 timeouts remained in the denominator of 1,280 episodes. Initialization varies across streams, while the scene panel stays fixed.

### E.3 Manipulation

In a supplementary LIBERO study [[28](references.md#r28), [25](references.md#r25)], matched at 60,000 source gradients, joint behavioral cloning versus Adam-Reptile yielded 94/120 versus 96/120 validation successes and 89/180 versus 73/180 held-out successes. In a separate five-layout RoboCasa365 diagnostic [[29](references.md#r29)], initial drawer closure succeeded in 13/15 trials and autonomous stopping with the specified stability in 3/15. These checks concern initializer choice and execution criteria.
