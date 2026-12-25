# Appendix · Learn to Act, Act to Learn

## A　Decision rules for replication

**A.1　Evidence units.** Each life has a map index and relative coordinates. A key $k$ combines a material, operation and outcome field. The first observation with eligible fields counts for a given life, destination, material and operation. Interaction fields are wood, drink, sapling, stone, coal, iron and diamond. A field already at its cap of 9 is ineligible. Movement requires displacement and survival. Turning alone is insufficient. Movement requests can supply evidence even during care, orientation, practice or qualification. A new life clears the local map and visit counts but preserves material counts, programs, attempts and risk summaries.

**A.2　Interpreting Eq. (2).** Let $Y$ be the next eligible binary sample for the same question. The working model assumes conditionally independent Bernoulli observations with a common response rate. The posterior mean changes by $(Y-p)/(n+3)$. Taking its expected square under the predictive distribution yields $p(1-p)/(n+3)^2$, equal to $1/36$ before any data. Normalization gives $E$ in Eq. (2). By total variance the unnormalized quantity also equals the expected reduction in posterior variance of the rate. In the game, inventory and location affect outcomes, so the evaluation measures prediction error directly on held-out maps.

**A.3　Frontier estimator.** Let $e(z)$ be the larger of the move and interaction scores $E$ for material $z$, with an unobserved operation scoring one. Let $Z$ be the observed vocabulary, and $m_z(u)$ count previously unseen neighbors of material $u$ revealed after successful arrivals at $z$. Each newly revealed neighbor contributes at most once per life. The frontier estimate is

$$
f_z=\frac{(1+\sum_{u\in Z} e(u))/(1+|Z|)+\sum_u m_z(u)e(u)}
{1+\sum_u m_z(u)}.
$$

For practice we pool remembered, unvisited targets whose latest material still matches, proposing candidates only for adjacent blocked materials. An existing qualified module for that material empties the practice target set. Deployment evaluates the current destination alone. The score $b$ omits visited sites and operations already sampled there.

**A.4　Program search.** Contact pairs an interaction, placing a stone, or placing a table with an advance. Propulsion enumerates length-two programs over two strokes. Orientation costs one step when needed. Two different successive strokes propel the agent only into an unoccupied water cell ahead. Each stroke costs a step. Program order is randomized by root within each family. Failed programs leave the candidate set. A successful candidate must pass at two distinct new sites. A failed check releases the frozen candidate and retires the sites already used.

Let $M$ be family size with $M-r$ candidates tried. A different material in the same family contributes one vote if it has trials at or beyond the current zero-based attempt index. Its vote $v_i$ indicates any success among those trials. With four prior votes for $r/(M+r)$, we use $\pi_s=(4r/(M+r)+\sum_i v_i)/(4+|I|)$. This estimates a search prospect. Actual qualification still requires independent checks.

**A.5　Primitive actions.** Care responds to nearby threats, food, water, low energy and known water sources. Qualification scores 2. Direct interactions score $0.32U/\ell$. Initial movement scores 0.30. With movement evidence and no surviving block flag, the score is $0.07(h/n)/(1+v)-0.32R$, where $v$ is destination visits and $R$ the mean observed fractional health loss on requests toward that material. Death costs one. Surviving loss counts only decreases divided by pre-action health floored at one. Known blocked material may be rechecked at a fresh site for $0.32(E-R)-0.045$. With no positive score the controller waits. Seeded random choice resolves ties for the maximum.

## B　Controls and evaluation

**B.1　Competitive rules.** All learning competitors share candidates, qualification, movement and care. The two basic-action controls retain direct probes and ordinary movement rechecks. The count score averages $2/(n+3)$ over observed fields and assigns one to a new operation. Count plus joint changes only the direct probe. Local EER scores probes by $E$ and practice by success prospect times local gaps and interaction $E$, divided by cost. The information hybrid combines count probes with the earlier information-per-cost practice score. Both use spatial novelty at deployment.

Local EES weights the one-attempt success prospect by the fraction of blocked opportunities. The budget rule optimizes over currently visible, mutually exclusive projects, reserves worst-case practice and qualification steps, and replans after the first decision. Multiple projects competed in only 7 of 64 roots. Progress uses the absolute success-rate difference between two successive three-trial windows within a family, backing off to one-attempt success prospect. These three rules retain common direct probes and dynamic deployment.

**B.2　Ablations.** brier replaces $A$ with $G$. no_use allows practice and registration but filters calls. no_gain and no_cost remove the evidence and cost terms from practice, respectively. fixed uses the number of seen, unvisited targets capped at eight for $A$, that number times direct-operation $U$ for $G$, and $0.085/(1+v)$ for deployment. In K and KS, risk disables rechecks, while legacy also removes risk-aware ranking. Both receive identical summaries.

**B.3　Independent panel.** On each fresh map the evaluator sets the cell ahead to the specified material, removes any object there, sets drink to six, and executes one forward move or interaction. Movement requires displacement and survival. Interactions test an increase in the specified field. Tree, water, grass, stone, iron, coal and diamond map to wood, drink, sapling, stone, iron, coal and diamond. Sand, path and lava test an increase in stone. These are controlled local interventions with equal weights across questions.

Weak items have donor $n<3$ or $0.2<p<0.8$. Sparse items have donor $n=1,2$. A direction passes when at least three observations give a prediction at most 0.2 or at least 0.8 and that direction matches four unanimous independent outcomes. Mixed outcomes do not pass. Donor subsets are defined before using any evaluation labels.

## C　Complete results for the main study

**Table A1. All 21 conditions.** Means weight roots equally. Development includes practice and qualification. Deployment and probes count steps, deaths count events, and visits count distinct positions summed over lives. Death can change the number of maps seen.

|Condition|Live|Common|Develop|Deploy|Probe|Deaths|Visits|
|---|---|---|---|---|---|---|---|
|cold_full|0.075389|0.028098|59.56|23.38|64.56|15.95|2789.75|
|cold_reuse|0.073858|0.027343|0.00|0.00|67.84|15.77|2811.69|
|cold_count_base|0.069332|0.026358|0.00|0.00|183.67|16.30|2801.33|
|cold_count_joint|0.069391|0.026485|62.06|27.91|201.31|16.11|2722.06|
|cold_eer|0.075974|0.027625|36.08|743.09|52.19|16.34|2587.95|
|cold_information|0.073413|0.027216|16.05|364.25|166.00|15.91|2657.45|
|cold_ees|0.075083|0.027674|87.16|26.48|64.45|16.28|2756.86|
|cold_budget|0.074475|0.027030|85.39|36.95|64.31|16.30|2765.08|
|cold_progress|0.074610|0.027237|40.89|13.27|62.16|16.45|2821.94|
|cold_brier|0.074486|0.027705|48.84|19.80|66.19|16.23|2801.84|
|cold_no_use|0.075259|0.027741|59.72|0.00|63.20|16.02|2699.17|
|cold_no_gain|0.073526|0.027159|49.98|17.53|64.48|16.09|2788.97|
|cold_no_cost|0.075918|0.027668|85.48|33.00|64.44|15.95|2748.75|
|cold_fixed|0.085915|0.029397|72.59|2246.27|38.92|13.22|1919.25|
|S_full|0.073051|0.027271|30.67|31.05|63.53|15.95|2790.30|
|K_full|0.033149|0.033149|57.62|19.17|11.11|15.50|2807.77|
|K_risk|0.033236|0.033236|57.11|19.67|10.88|15.56|2813.42|
|K_legacy|0.031911|0.031911|56.02|14.59|6.92|18.06|2907.55|
|KS_full|0.034091|0.034091|26.62|3.16|10.59|15.80|2850.75|
|KS_risk|0.034116|0.034116|27.09|3.16|10.69|15.81|2849.98|
|KS_legacy|0.032512|0.032512|24.41|0.67|6.17|17.91|2925.28|

**Inference.** The main sample size was fixed at 64 roots. A one-sided normal approximation under the strictest ten-way Bonferroni threshold gives an 80% detection scale of about 0.43 paired standard deviations against zero. We use 100,000 random sign flips with a plus-one correction under sign exchangeability of root differences under the null. Percentile intervals use 20,000 paired root resamples. Seeds are 250310 and 250311, respectively. At least 32 eligible roots are required. Counts require positive gains and the statistical gates, including within-family Holm correction. Area contrasts additionally require point gains of at least 0.005. No reverse tests are added.

**Table A2. All prespecified contrasts.** C denotes competition, T transfer, M mechanisms and F the follow-up. Positive favors the prespecified direction. Competitors subtract full from the named control. Transfers subtract present from absent, averaging over the other factor. Deployment is S minus KS. Risk is legacy minus risk for repeat same-material deaths on ordinary moves. Rechecking is risk minus full for sparse area. Deaths and common area are legacy minus full. These four average over K and KS. Count skill subtracts count plus joint from count plus basic. The remaining five subtract full from the ablation.

|Set|Contrast|N|Gain|95% interval|Win/tie|Raw p|Holm p|Pass|
|---|---|---|---|---|---|---|---|---|
|C|reuse|64|-0.001531|[-0.004214, 0.000920]|29/0|0.870631|1.000000|No|
|C|count_base|64|-0.006057|[-0.008358, -0.003915]|17/0|1.000000|1.000000|No|
|C|count_joint|64|-0.005998|[-0.008556, -0.003636]|18/0|1.000000|1.000000|No|
|C|eer|64|0.000585|[-0.002421, 0.003562]|30/0|0.353246|1.000000|No|
|C|information|64|-0.001976|[-0.005167, 0.001317]|28/0|0.878221|1.000000|No|
|C|ees|64|-0.000306|[-0.002784, 0.002246]|30/0|0.592484|1.000000|No|
|C|budget|64|-0.000914|[-0.003818, 0.002080]|29/0|0.721473|1.000000|No|
|C|progress|64|-0.000779|[-0.003377, 0.001839]|29/0|0.718633|1.000000|No|
|T|knowledge|64|0.040600|[0.038100, 0.043269]|64/0|0.000010|0.000060|Yes|
|T|skill|64|0.000698|[-0.000627, 0.001983]|38/0|0.153508|0.460525|No|
|T|practice|64|29.945313|[27.617188, 32.273438]|64/0|0.000010|0.000060|Yes|
|T|online|64|-0.005935|[-0.006787, -0.005117]|2/0|1.000000|1.000000|No|
|T|weak|64|-0.011736|[-0.016736, -0.006786]|15/0|0.999990|1.000000|No|
|T|use|64|27.890625|[19.374609, 38.406250]|63/0|0.000010|0.000060|Yes|
|M|risk|64|2.562500|[1.929688, 3.187500]|48/4|0.000010|0.000100|Yes|
|M|recheck|61|0.000537|[0.000069, 0.001121]|5/55|0.031570|0.220988|No|
|M|total_deaths|64|2.335938|[1.554688, 3.101563]|46/4|0.000010|0.000100|Yes|
|M|total_error|64|-0.001408|[-0.002114, -0.000759]|17/0|0.999970|1.000000|No|
|M|count_skill|64|-0.000059|[-0.002408, 0.002363]|29/0|0.517585|1.000000|No|
|M|brier|64|-0.000903|[-0.002929, 0.001136]|31/0|0.804652|1.000000|No|
|M|no_use|64|-0.000130|[-0.002248, 0.001921]|30/3|0.548605|1.000000|No|
|M|no_gain|64|-0.001863|[-0.004481, 0.000761]|27/0|0.911751|1.000000|No|
|M|no_cost|64|0.000529|[-0.002226, 0.003210]|33/0|0.353676|1.000000|No|
|M|fixed|64|0.010526|[0.006839, 0.014101]|51/0|0.000010|0.000100|Yes|

## D　Independent factorial study and trajectory checks

**D.1　Effects.** The first digit switches practice and the second switches deployment. One denotes evidence demand and zero the local reference rule. We compute three contrasts per root and correct them as a separate family. With 48 fixed roots, the strictest of three one-sided Bonferroni thresholds gives an approximate 80% detection scale of 0.43 paired standard deviations.

$$
\begin{aligned}
\Delta_P&=((L_{00}-L_{10})+(L_{01}-L_{11}))/2,\\
\Delta_U&=((L_{00}-L_{01})+(L_{10}-L_{11}))/2,\\
\Delta_J&=L_{00}-L_{11}=\Delta_P+\Delta_U.
\end{aligned}
$$

**Table A3. Prespecified follow-up tests.** The joint improvement is the sum of the two main effects. It supplies no additional independent replication.

|Set|Contrast|N|Gain|95% interval|Win/tie|Raw p|Holm p|Pass|
|---|---|---|---|---|---|---|---|---|
|F|practice|48|-0.000077|[-0.002399, 0.002330]|25/0|0.525975|0.525975|No|
|F|use|48|0.010972|[0.007936, 0.014126]|39/0|0.000010|0.000030|Yes|
|F|joint|48|0.010895|[0.006921, 0.014965]|39/0|0.000020|0.000040|Yes|

The descriptive interaction $(L_{10}-L_{11})-(L_{00}-L_{01})$ was 0.00110 [−0.00352, 0.00570]. Practice improvements were −0.00063 with reference deployment and 0.00047 with demand-based deployment. Averaging over deployment settings, practice plus qualification fell from 75.90 to 57.67 steps. The deployment contrast measures a change relative to spatial novelty. The main study’s disabled-deployment condition addresses the separate question of net value over making no calls.

**D.2　Post hoc replay.** Root 0 illustrates the sequence. Counts cover all main-study empty-bank full-policy runs. At the end of a call we subtract all sites observed in that life before the last primitive from the currently identifiable neighbors, excluding edges and occlusions. We credit a call once if the next decision records at least one deduplicated evaluation sample at one of those coordinates and materials. Material novelty uses the whole stream up to arrival. The two events can overlap.

|Event|Count|Roots / 64|
|---|---:|---:|
|Call|682|62|
|Success|679|61|
|New location after success|530|57|
|New material type there|13|11|
|Next decision samples there|107|49|

These are adjacent events on recorded paths. The 682 calls do not provide 682 independent units. Assessing whether another route could supply the same evidence requires comparing trajectories. Table A2 reports the no-deployment and shared-count-probe contrasts.

## E　Component evidence from other environments

These studies use distinct systems and task designs. They identify conditions under which individual components mattered. Only Mars supports inference about v29 in the main text.

**Crafter [28](https://arxiv.org/abs/2109.06780).** In a 30-root correction study with fixed execution, verified updates recovered 90 of 90 mechanism slots versus 60 of 90 for experience updates. Constant root differences triggered the original point-estimate-only rule. All four arms in bridge v1 scored 0/288. In v2, 12 roots yielded 0, 163, 260 and 270 successes out of 288 per arm. Verified knowledge improved success by 33.68 percentage points over experience updates. Reuse saved 576 updates but cost 596 additional steps relative to independent adaptation.

**One frozen reuse opportunity.** Crafter B4 yielded 1,086/1,152 versus 1,076/1,152 on 48 fresh roots. The difference was 0.868 percentage points. The one-sided lower bound of −0.896 exceeded the prespecified −4.167 margin, meeting noninferiority. Updates fell from 13,824 to 11,520 while environment steps rose from 172,839 to 175,438. No fallback occurred. A subsequent common-clock check produced perfect scores for both arms. An exploratory native Crafter v26 comparison with only contact skills gave areas of 0.08458 for the joint rule and 0.07928 for count plus joint over 24 roots.

**ALFWorld [31](https://arxiv.org/abs/2010.03768).** In v5 over ten seeds, Full and K-only each scored 97.00%, Static and S-only 82.67%, yielding zero interaction. In A6, 40 initializations shared eight fixed episodes. Static, K-only, S-only and Full scored 8.75%, 17.50%, 48.75% and 97.50%. The interaction was +40.00 percentage points [33.52, 46.48]. An erroneous opening condition blocked only the countertop branch. Success required both branch permission and skill registration. Ordinary pooled training reproduced the target policies in 40 of 40 roots, tying the interpretation to this task structure.

**Robotic tasks.** At 60,000 source gradients each, the supplementary LIBERO [32](https://arxiv.org/abs/2306.03310) comparison gave joint behavioral cloning versus Adam-Reptile 94/120 versus 96/120 on validation and 89/180 versus 73/180 on held-out data. It detected no advantage for Adam-Reptile. In a five-layout RoboCasa365 [33](https://arxiv.org/abs/2603.04356) development check, initial drawer closure succeeded in 13/15 trials but autonomous stopping with the required stability in 3/15. This gap motivates separate tests for reaching a state and delivering a reliable skill.

## F　Reproduction, cost and scope

**Main study.** Locally locked on 24 December 2026 at 16:07:47 and completed at 16:57:51, Beijing time. CPU, Python 3.10.22, NumPy 2.2.6, 26 collection workers and single-threaded numerical libraries. Donors used 268,800 steps, recipients 5,644,800 and evaluation 5,120, for 5,918,720 steps or 11,837,440 including full replay. Preflight used 18,480 additional steps. Unique map counts were 1,180, 1,350 and 5,120. Program search used no gradient optimizer.

**Follow-up.** Locked at 23:56:45 on 24 December 2026 and completed at 00:08:20 the next day with 24 workers. It used 918 distinct training maps and 3,840 panel maps. The 192 streams cost 806,400 steps plus 3,840 evaluations. Including replay gave 1,620,480 steps, with 3,360 additional preflight steps. Both studies required qualification audits and trajectory reproduction before opening evaluation. Replays contribute no independent samples.

**Identities and seeds.** Main world seeds are $2110000000+10^6s+10^4i+j$, with stage $s$ equal to 2, 3 and 4 for donor, recipient and panel. The follow-up uses base 2120000000 and stages 1 and 2 for training and evaluation. The root $i$ is zero-based. The index $j$ is a life index or 100 times the repeat index plus question index. Program and action bases are 150000000 and 160000000 in the main run, 170000000 and 180000000 in the follow-up. Program seeds omit $j$. The accompanying reproduction notes index the archive, protocol hashes and scripts.

**Broader impact.** Simulated agents can die and restart. Errors on physical equipment may be irreversible. Real deployments would need explicit limits on permitted experiments and a separate mechanism for stopping unsafe execution. The health-loss estimates studied here depend on past exposure and offer no safety guarantee.

---

[English manuscript](manuscript.en.md) · [中文](manuscript.zh.md) · [Appendix](appendix.en.md) · [中文附录](appendix.zh.md) · [References](references.md)
