# ICML 2027 main experiment matrix

| Environment | Evidence and role |
| --- | --- |
| LIBERO v3 | Closed archive of continual visual manipulation transfer and the compute-matched SPT update comparison motivating (K=0). |
| Crafter knowledge v2, bridge v1 and bridge v2 development | Archived knowledge correction, the audited bridge v1 composition floor, and the bridge v2 development gate failure. |
| ALFWorld v4 TextWorld | Archived 115-cell joint Knowledge–Skill evaluation and five-seed S1 adaptation-efficiency supplement. |

In ALFWorld, compare Static, K-only, S-only and Full with interface-matched STRIPS-RL, MSGI/MTSGI, Causal HRL and Reflexion/Unverified-Rule-Update. All arms share the predicate vocabulary, detector, interaction cap and low-level learner. Use three-valued relational predicates, `p_hold` and category-specific `applicability_scope` to test cross-category prior correction. Table 1 reports total interactions, including probes, training, qualification and reuse checks. Evaluate default and alternative task orders, plus detector false-positive rates from 0% to 20% under ternary and binary detection. Use independent retention with frozen Modules. Old-task resets are excluded from model selection.

[LIBERO archive](../docs/evidence/libero-v3-formal-archive-index-2026-12-06.json) · [Crafter archive](../docs/evidence/crafter-knowledge-formal-archive-index-2026-12-05.json) · [Bridge v1 results](../docs/crafter-knowledge-skill-bridge-v1-formal-results-2026-12-08.md) · [Bridge v2 closeout](../docs/crafter-knowledge-skill-bridge-v2-dev3-ssd-refill-and-closeout-2026-12-11.md) · [ALFWorld design](../docs/alfworld-initiation-2026-12-11.md)

Crafter bridge v2 native development recorded 0/52/91/69 successes per 96 trials for A/B/C/D and 71/72 qualified B/C/D slots. C exceeded B by 39 successes. All four CPU synthetic calibration rounds yielded 0/52/91/91. The development gate failed, and the December 13 closeout kept all 12 formal roots sealed and closed the knowledge reconstruction branch. [Native development results](../docs/crafter-knowledge-skill-bridge-v2-dev3-native-witness-v2-results-2026-12-11.md) · [Synthetic results and closeout](../docs/crafter-knowledge-skill-bridge-v2-dev3-ssd-refill-and-closeout-2026-12-11.md)

### ALFWorld v4 results

The 115-cell matrix passed independent audit over 13,800 episodes. Full, K-only, and Causal HRL each solved 300/300 final-snapshot episodes under the default condition. The other five arms averaged 84.67% ± 2.47%. Both skill contrasts matched on final success and charged steps within each seed at a fixed knowledge setting. The seven primary comparisons had no Holm-adjusted p value below 0.05. The two stages used 394,831 actual environment steps and 594,349 charged steps. [Formal results](../docs/alfworld-v4-formal-final-results-2026-12-14.md) · [Main tables](alfworld-v4-final-tables.tex)

The five-seed S1 supplement measured adaptation to new SPIs on disjoint training, qualification, and query layouts within the official training corpus. With token features that omit the explicit request–action verb match, the evolved prior improved zero-target-update qualification by 33.33 percentage points and held-out grounding by 30.83 points. Mean rounds to first qualification fell from 0.92 to 0.60 at equal final coverage. Within the subset with a prior, zero-update qualification increased from 3.33% to 70.00% with token features and from 16.67% to 100.00% with Round 2 features. The six exact paired tests each returned raw p = 0.0625 and Holm-adjusted p = 0.3750. Source optimization was accounted for separately. Total compute and environment-step savings remain unverified. The S2 extension was dropped. [S1 report](../docs/alfworld-v4-skill-s1-5seed-2026-12-14.md) · [S1 summary](../docs/evidence/alfworld-v4-skill-s1-5seed/summary.json) · [S1 tables](alfworld-v4-skill-s1-5seed-table.tex)

## Historical controlled-stage candidate

﻿
# Experiments: Controlled Stage Candidate

> Draft status: candidate-stage report. The results below are retained as
> `formal_result=false` and must not be presented as final paper evidence.

## Setting

The first executable stage uses the deterministic controlled discrete-resource
environment with five disjoint roles per seed: train, support, independent
query, qualification, and SPT validation. The candidate run uses seeds
`0,1,2,3,4`, 200 episodes per role, one NVIDIA RTX 4090 (GPU1), Python 3.10.22,
PyTorch 2.14.1+cu130, and commit `c5e15c4`. The policy backend is a CUDA
PyTorch categorical REINFORCE implementation; context-conditioned FOMAML is
the current reference path for Skill Evolution.

The comparison contains the full method, a Module-reuse baseline with both
evolution components disabled, a Knowledge Evolution ablation, and a Skill
Evolution ablation. A Knowledge action prior of strength 1.5 is enabled only
when Knowledge Evolution is enabled. Qualification requires 20 held-out
episodes, success rate at least 0.8, and zero hard contract violations.

## Candidate-stage results

The full artifact is [the generated main-results table](../results/formal_stage_v1/tables/main_results.md).
Mean query success was 0.995 for the method and Skill ablation and 0.991 for
the baseline and Knowledge ablation. The method's paired query-success delta
against the baseline was 0.004, with a five-seed diagnostic bootstrap interval
of [-0.002, 0.012]. Every variant qualified and every run reached the query
threshold. Knowledge status accuracy was 1.0 for Knowledge-enabled variants;
ordinary query execution evidence remained `unknown`, while Skill Feedback was
recorded separately.

The support curve is reported at 0, 50, 100, and 200 support episodes. For
the method, mean query success was 0.977, 0.963, 0.981, and 0.996 at these
budgets. These values describe the current controlled backend and are useful
for checking reproducibility and data flow. They do not establish a general
learning-efficiency advantage.

## Scope and limitations

This stage verifies that the Knowledge Bank, Skill Library, Module
qualification, CUDA policy execution, continual-learning pipeline, and result
provenance can be exercised together. It does not yet establish performance in
Crafter or another external environment. The Policy and FOMAML components are
stage implementations, and the five-seed bootstrap interval is diagnostic.
The action prior has shown sensitivity in holdout scans, including interactions
with Skill Evolution, so its value remains a candidate setting. Formal paper
claims require a frozen backend, final seed budget, independent statistical
procedure, and external-environment validation.
