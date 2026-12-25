# Appendix · Learn to Act, Act to Learn

## A　Decision rules for replication

**A.1　Evidence units.** Each life has a map index and relative coordinates. A key $k$ combines a material, operation and outcome field. The first observation with eligible fields counts for a given life, destination, material and operation. Interaction fields are wood, drink, sapling, stone, coal, iron and diamond. A field already at its cap of 9 is ineligible. Movement requires displacement and survival. Turning alone is insufficient. Movement requests can supply evidence even during care, orientation, practice or qualification. A new life clears the local map and visit counts but preserves material counts, programs, attempts and risk summaries.

**A.2　Residual demand.** Let $Y$ be the next eligible binary sample for the same question. The working model assumes conditionally independent Bernoulli observations with a common response rate. The posterior mean changes by $(Y-p)/(n+3)$. Taking its expected square under the predictive distribution yields $p(1-p)/(n+3)^2$, equal to $1/36$ before any data. Normalization gives $E$ in Section 4.1. By total variance the unnormalized quantity also equals the expected reduction in posterior variance of the rate. In the game, inventory and location affect outcomes, so the evaluation measures prediction error directly on held-out maps.

**A.3　Frontier estimator.** Let $e(z)$ be the larger of the move and interaction scores $E$ for material $z$, with an unobserved operation scoring one. Let $Z$ be the observed vocabulary, and $m_z(u)$ count previously unseen neighbors of material $u$ revealed after successful arrivals at $z$. Each newly revealed neighbor contributes at most once per life. The frontier estimate is

$$
f_z=\frac{(1+\sum_{u\in Z} e(u))/(1+|Z|)+\sum_u m_z(u)e(u)}
{1+\sum_u m_z(u)}.
$$

For practice we pool remembered, unvisited targets whose latest material still matches, proposing candidates only for adjacent blocked materials. An existing qualified module for that material empties the practice target set. Deployment evaluates the current destination alone. The score $b$ omits visited sites and operations already sampled there.

**A.4　Program search.** Contact pairs an interaction, placing a stone, or placing a table with an advance. Propulsion enumerates length-two programs over two strokes. Orientation costs one step when needed. Two different successive strokes propel the agent only into an unoccupied water cell ahead. Each stroke costs a step. Program order is randomized by root within each family. Failed programs leave the candidate set. A successful candidate must pass at two distinct new sites. A failed check releases the frozen candidate and retires the sites already used.

Let $M$ be family size with $M-r$ candidates tried. A different material in the same family contributes one vote if it has trials at or beyond the current zero-based attempt index. Its vote $v_i$ indicates any success among those trials. With four prior votes for $r/(M+r)$, we use $\pi_s=(4r/(M+r)+\sum_i v_i)/(4+|I|)$. This estimates a search prospect. Actual qualification still requires independent checks.

**A.5　Primitive actions.** Care responds to nearby threats, food, water, low energy and known water sources. Qualification scores 2. Direct interactions use Eq. (2). Initial movement scores 0.30. With movement evidence and no surviving block flag, the score is $0.07(h/n)/(1+v)-0.32R$, where $v$ is destination visits and $R$ the mean observed fractional health loss on requests toward that material. Death costs one. Surviving loss counts only decreases divided by pre-action health floored at one. Known blocked material may be rechecked at a fresh site for $0.32(E-R)-0.045$. With no positive score the controller waits. Seeded random choice resolves ties for the maximum.

## B　Frozen prediction study

Table B1. We subtract v30 area from each control within root. Positive differences favor v30. One-sided paired sign flips use 100,000 draws with a plus-one correction. Holm adjustment covers all 14 tests. Percentile intervals use 20,000 root resamples. Decisions use unrounded values.

|Method|Area|Difference [95% interval]|Wins|Holm p|Pass|
|---|---:|---:|---:|---:|---:|
|v30|0.068546|Reference|—|—|—|
|Earlier v29|0.074806|+0.0062597 [+0.003098, +0.009509]|37/48|0.001760|Yes|
|Earlier probe + basic|0.074494|+0.0059479 [+0.002935, +0.009022]|34/48|0.002070|Yes|
|Count + basic|0.070119|+0.0015733 [-0.002119, +0.005430]|25/48|0.852431|No|
|Count + earlier joint|0.067028|-0.0015176 [-0.003940, +0.000943]|23/48|1.000000|No|
|Local EER|0.077732|+0.0091857 [+0.005862, +0.012558]|36/48|0.000240|Yes|
|Information mixture|0.072853|+0.0043070 [+0.000810, +0.008095]|26/48|0.073019|No|
|One-attempt opportunity|0.076725|+0.0081788 [+0.005103, +0.011307]|34/48|0.000140|Yes|
|Local budget|0.077567|+0.0090208 [+0.005681, +0.012546]|36/48|0.000140|Yes|
|Learning progress|0.074935|+0.0063887 [+0.003282, +0.009474]|36/48|0.001760|Yes|
|Count + random practice|0.070482|+0.0019362 [-0.001031, +0.004900]|30/48|0.539095|No|
|Eager practice|0.075880|+0.0073340 [+0.003543, +0.011100]|33/48|0.002070|Yes|
|Revised probe only|0.067092|-0.0014534 [-0.005207, +0.002435]|20/48|1.000000|No|
|Revised practice only|0.073545|+0.0049988 [+0.001827, +0.008329]|34/48|0.015470|No|
|Revised probe + basic|0.067485|-0.0010614 [-0.004037, +0.001925]|24/48|1.000000|No|

**B.1　Policy contrasts.** The first 11 controls assess competition and the final three isolate components. Baselines implement local rules under matched action and budget constraints. Count with earlier joint decisions retains the earlier skill policy. Random practice preserves its trigger and samples an available instance. Initial error was 0.25. Subsequent v30 errors were 0.060825, 0.041320, 0.032978 and 0.028121. The joint count policy gave 0.054742, 0.039188, 0.033932 and 0.030504.

**B.2　Independent panel.** On each fresh map the evaluator sets the cell ahead to the specified material, removes any object there, sets drink to six, and executes one forward move or interaction. Movement requires displacement and survival. Interactions test an increase in the specified field. Tree, water, grass, stone, iron, coal and diamond map to wood, drink, sapling, stone, iron, coal and diamond. Sand, path and lava test an increase in stone. These are controlled local interventions with equal weights across questions.

## C　Separating evidence and skills

**Movement.** The full analysis retains the nine roots without a proposed deployment. Of the 39 triggered roots, 38 entered water through practice before the first proposed call. Errors after 210 steps were 0.099539, 0.096964 and 0.126707 for natural deployment, one skipped call and persistent disabling. The full-trajectory comparison includes the initial investment on all 48 diagnostic roots.

**Crafting.** Each prefix runs once. Subsequent branches share that experience. The study used 352,800 steps and 494 distinct initial maps. Four mining contrasts completed before the split were excluded. We excluded deaths, sleep, full inventory for the relevant material, changes of location or heading, and sites where stone placement was observed in that life. The second success must occur in a different life. Each primary contrast uses 20,000 paired root resamples and a 97.5% interval. The table sums counts over 24 roots.

|Branch|Attempts|Unmet conditions|New registrations|New mining contrasts|Deaths|
|---|---:|---:|---:|---:|---:|
|Full|3374|3345|6|19|282|
|Masked context|8046|8020|6|17|284|
|Partial reset|5567|5529|11|27|257|
|Calls disabled|4201|4095|1|5|302|

The partial reset removes attempt statistics, conditional responses and direct probe records once while preserving skills and movement experience. With calls disabled, registered crafting and placement actions can reenter the ordinary trial menu. An external check evaluates prerequisites for each selected action without revealing them to the agent.

## D　A controlled comparison of development and use

In an earlier 24-root crafting study, random targeting completed 74 root–skill sequences comprising success with multiple options available, qualification and reuse. Persistent scoring completed 57. We selected nine snapshots from the latter group after repeated stone gathering with a wooden pickaxe and before successful stone crafting. In paired trials we supplied three tools to mine iron or stone. Both histories contained one success and two failures. After tool removal, all nine roots retained the same manufacturing score difference between a stone pickaxe and sword when facing iron. Copies with iron experience subsequently passed two qualification checks and one assigned reuse test.

During 32 autonomous steps on fresh maps, six roots in each group crafted a pickaxe first and obtained iron. Three crafted a sword first. Of the six successes, five used a Module after iron experience. All six controls used ordinary probes. Primitive actions and observations matched exactly across histories. The supplied tools isolate the source of the decision in this diagnostic. The natural crafting study in the main text begins from scratch.

## E　Component evidence from other environments

These studies use different tasks, controllers and statistical units. Each comparison informs its own component.

**Crafter [28](https://arxiv.org/abs/2109.06780).** In a 30-root correction study with fixed execution, verified updates recovered 90 of 90 mechanism slots versus 60 of 90 for experience updates. Constant root differences triggered the original point-estimate-only rule. All four arms in bridge v1 scored 0/288. In v2, 12 roots yielded 0, 163, 260 and 270 successes out of 288 per arm. Verified knowledge improved success by 33.68 percentage points over experience updates. Reuse saved 576 updates but cost 596 additional steps relative to independent adaptation.

**One frozen reuse opportunity.** Crafter B4 yielded 1,086/1,152 versus 1,076/1,152 on 48 fresh roots. The difference was 0.868 percentage points. The one-sided lower bound of −0.896 exceeded the prespecified −4.167 margin, meeting noninferiority. Updates fell from 13,824 to 11,520 while environment steps rose from 172,839 to 175,438. No fallback occurred. A subsequent common-clock check produced perfect scores for both arms. An exploratory native Crafter v26 comparison with only contact skills gave areas of 0.08458 for the joint rule and 0.07928 for count plus joint over 24 roots.

**ALFWorld [31](https://arxiv.org/abs/2010.03768).** In v5 over ten seeds, Full and K-only each scored 97.00%, Static and S-only 82.67%, yielding zero interaction. In A6, 40 initializations shared eight fixed episodes. Static, K-only, S-only and Full scored 8.75%, 17.50%, 48.75% and 97.50%. The interaction was +40.00 percentage points [33.52, 46.48]. An erroneous opening condition blocked only the countertop branch. Success required both branch permission and skill registration. Ordinary pooled training reproduced the target policies in 40 of 40 roots, tying the interpretation to this task structure.

**Robotic tasks.** At 60,000 source gradients each, the supplementary LIBERO [32](https://arxiv.org/abs/2306.03310) comparison gave joint behavioral cloning versus Adam-Reptile 94/120 versus 96/120 on validation and 89/180 versus 73/180 on held-out data. It detected no advantage for Adam-Reptile. In a five-layout RoboCasa365 [33](https://arxiv.org/abs/2603.04356) development check, initial drawer closure succeeded in 13/15 trials but autonomous stopping with the required stability in 3/15. This gap motivates separate tests for reaching a state and delivering a reliable skill.

## F　Transfer in the earlier version

The earlier v29 study transferred environmental summaries and qualified skills separately across 64 independent roots. Transferred programs reduced practice and qualification steps by 51.1%. Prior knowledge reduced overall prediction error area by 0.04060. After giving both predictors the same historical counts retrospectively, the online knowledge group had 0.00594 higher error area. Retrospective merging fixes the path already taken, separating the value of old observations from the effects of collecting new ones. This study and a separate 48-root factorial study of practice and deployment remain distinct from the 48-root v30 comparison.

---

[English manuscript](manuscript.en.md) · [中文](manuscript.zh.md) · [Appendix](appendix.en.md) · [中文附录](appendix.zh.md) · [References](references.md)
