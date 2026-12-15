"""Deterministic paired analysis and paper tables for the v4 S1 supplement."""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import io
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from experiments.alfworld_kecrl_v3_production import local_path
from experiments.alfworld_kecrl_v4_custody import publish, readonly, sha
from experiments.alfworld_kecrl_v4_skill_efficiency_probe import GRID, POLICIES, STREAM
from experiments.alfworld_kecrl_v4_skill_s1_5seed import OUT, SEEDS
from experiments.alfworld_kecrl_v3_checkpoint import durable_write


ARMS = ("cold", "evolved")
FEATURES = tuple(POLICIES)
UNIT = {"qualified": "percentage points", "query": "percentage points", "updates": "target updates"}


def sample(values):
    values = [float(v) for v in values if v is not None]
    return dict(mean=mean(values) if values else None, sd=stdev(values) if len(values) > 1 else None, seeds=len(values))


def exhaustive_test(deltas):
    """Percentile bootstrap and two-sided exact paired sign flips."""
    values = tuple(map(Fraction, deltas))
    if len(values) != 5:
        raise ValueError("exactly five paired seed effects required")
    observed = sum(values)
    ordered = sorted(sum(draw) / 5 for draw in product(values, repeat=5))

    def percentile(p):
        at = p * (len(ordered)-1)
        index = int(at)
        return ordered[index] + (ordered[index+1]-ordered[index]) * (at-index)

    extreme = sum(abs(sum(sign*value for sign, value in zip(signs, values))) >= abs(observed)
                  for signs in product((-1, 1), repeat=5))
    return dict(mean=float(observed/5), ci95=[float(percentile(p)) for p in (Fraction(1, 40), Fraction(39, 40))],
                exact_p=extreme/32, bootstrap_draws=len(ordered), sign_flips=32, paired_deltas=list(map(float, values)))


def holm(rows):
    previous = 0.
    for position, row in enumerate(sorted(rows, key=lambda r: r["exact_p"])):
        previous = max(previous, min(1., (len(rows)-position)*row["exact_p"]))
        row["holm_p"] = previous


def pair_records(runs):
    rows, optimizer, ledgers = {}, {}, {}
    for run in runs:
        prefix = run["seed"], run["feature"], run["arm"]
        if not all((prefix[0] in SEEDS, prefix[1] in FEATURES, prefix[2] in ARMS)):
            raise PermissionError("unexpected S1 cell axis")
        stats = optimizer.setdefault(prefix, Counter())
        stats.update(run["updates"])
        ledgers.setdefault(prefix, Counter()).update(run["qualification_ledger"]["steps"])
        if run["qualification_ledger"]["resets"]["qualification"] != len(run["scores"])*3:
            raise RuntimeError("S1 missing native qualification resets")
        for score in run["scores"]:
            key = (*prefix, score["position"], score["k"])
            if key in rows or score["query_n"] != 2 or len(score["qualifications"]) != 3:
                raise PermissionError("duplicate or incomplete S1 observation")
            rows[key] = score
    expected = set(product(SEEDS, FEATURES, ARMS, range(len(STREAM)), GRID))
    if set(rows) != expected or len(runs) != 60:
        raise PermissionError("the five-seed paired tensor is incomplete")
    anchors = 0
    for seed, feature, position, k in product(SEEDS, FEATURES, range(len(STREAM)), GRID):
        cold, evolved = (rows[seed, feature, arm, position, k] for arm in ARMS)
        if cold["source_version"] != 0:
            raise PermissionError("cold start moved off its fixed initial weights")
        if evolved["source_version"] == 0:
            if cold != evolved:
                raise PermissionError("zero-version endpoints differ despite equal initialization")
            anchors += 1
    for seed, feature, arm in product(SEEDS, FEATURES, ARMS):
        count = optimizer[seed, feature, arm]
        expected_sources = 0 if arm == "cold" else 9
        if (count["target"] != len(STREAM)*max(GRID) or count["source"] != expected_sources
                or count["source_gradients"] != (27 if expected_sources else 0)):
            raise PermissionError("target budget or K=0 source window drift")
    return rows, optimizer, ledgers, anchors


def summarize(runs):
    rows, optimizer, ledgers, anchors = pair_records(runs)
    first = {}
    per_seed = []
    for seed, feature, arm in product(SEEDS, FEATURES, ARMS):
        hits = {i: next((k for k in GRID if rows[seed, feature, arm, i, k]["qualified"]), None)
                for i in range(len(STREAM))}
        first[seed, feature, arm] = hits
        for k in GRID:
            current = [rows[seed, feature, arm, i, k] for i in hits]
            observed = [hit for hit in hits.values() if hit is not None and hit <= k]
            per_seed.append(dict(seed=seed, feature=feature, arm=arm, k=k,
                                 qualified=sum(r["qualified"] for r in current), query_hits=sum(r["query_hits"] for r in current),
                                 first_observed=len(observed), first_sum=sum(observed),
                                 restricted_sum=sum(hit if hit is not None and hit <= k else k+1 for hit in hits.values())))
    fractions = {"qualified_count": lambda r: r["qualified"], "qualified_pct": lambda r: r["qualified"]*100/12,
                 "query_count": lambda r: r["query_hits"], "query_pct": lambda r: r["query_hits"]*100/24,
                 "first_conditional": lambda r: r["first_sum"]/r["first_observed"] if r["first_observed"] else None,
                 "first_restricted": lambda r: r["restricted_sum"]/12,
                 "first_observed": lambda r: r["first_observed"]}
    curves = []
    for feature, k, arm in product(FEATURES, GRID, ARMS):
        subset = [row for row in per_seed if (row["feature"], row["k"], row["arm"]) == (feature,k,arm)]
        curves.append(dict(feature=feature, k=k, arm=arm, **{key: sample(transform(r) for r in subset)
                                                            for key, transform in fractions.items()}))
    groups = []
    for feature, k, evolved_prior in product(FEATURES, GRID, (False, True)):
        for arm in ARMS:
            seed_results = []
            for seed in SEEDS:
                ids = [pos for pos in range(len(STREAM))
                       if bool(rows[seed, feature, "evolved", pos, k]["source_version"]) == evolved_prior]
                chosen = [rows[seed, feature, arm, pos, k] for pos in ids]
                reached = first[seed, feature, arm]
                seed_results.append((len(ids), sum(r["qualified"] for r in chosen)/len(ids)*100,
                                     sum(r["query_hits"] for r in chosen)/(2*len(ids))*100,
                                     sum(reached[pos] if reached[pos] is not None and reached[pos] <= k else k+1
                                         for pos in ids)/len(ids)))
            groups.append(dict(feature=feature, k=k, group=">=1" if evolved_prior else "0", arm=arm,
                               spi_per_seed=seed_results[0][0], qualification_pct=sample(x[1] for x in seed_results),
                               query_pct=sample(x[2] for x in seed_results),
                               first_restricted=sample(x[3] for x in seed_results)))
    spi = []
    for feature, position, k in product(FEATURES, range(len(STREAM)), GRID):
        entry = dict(feature=feature, position=position, spi="/".join(STREAM[position]), k=k,
                     source_version=rows[SEEDS[0], feature, "evolved", position, k]["source_version"])
        for arm in ARMS:
            endpoint = [rows[s, feature, arm, position, k] for s in SEEDS]
            first_k = [first[s, feature, arm][position] for s in SEEDS]
            entry.update({f"{arm}_qualified":sum(r["qualified"] for r in endpoint),
                          f"{arm}_query_hits":sum(r["query_hits"] for r in endpoint),
                          f"{arm}_first_restricted":mean(x if x is not None and x<=k else k+1 for x in first_k)})
        spi.append(entry)
    paired = []
    for feature, key in product(FEATURES, UNIT):
        deltas = []
        for seed in SEEDS:
            if key == "updates":
                metric = [Fraction(sum(hit if hit is not None else max(GRID)+1
                                       for hit in first[seed, feature, arm].values()), len(STREAM)) for arm in ARMS]
            else:
                measure, denominator = ("qualified", 12) if key == "qualified" else ("query_hits", 24)
                metric = [Fraction(100*sum(rows[seed, feature, arm, p, 0][measure] for p in range(len(STREAM))), denominator)
                          for arm in ARMS]
            deltas.append(metric[1]-metric[0])
        paired.append(dict(feature=feature, metric=key, unit=UNIT[key], k=12 if key=="updates" else 0,
                           **exhaustive_test(deltas)))
    holm(paired)
    token_k1 = []
    for seed, pos in product(SEEDS, range(len(STREAM))):
        c, e = (rows[seed, "词元", arm, pos, 1] for arm in ARMS)
        if c["qualified"] != e["qualified"]:
            token_k1.append(dict(seed=seed, spi="/".join(STREAM[pos]), source_version=e["source_version"],
                                 cold=c["qualifications"], evolved=e["qualifications"],
                                 cold_qualified=c["qualified"], evolved_qualified=e["qualified"]))
    costs = [dict(seed=seed, feature=feature, arm=arm, updates=dict(optimizer[seed, feature, arm]),
                  native_qualification_steps=ledgers[seed, feature, arm]["qualification"])
             for seed, feature, arm in product(SEEDS, FEATURES, ARMS)]
    censored = [dict(seed=seed, feature=feature, arm=arm, spi="/".join(STREAM[pos]))
                for (seed, feature, arm), hits in first.items() for pos, k in hits.items() if k is None]
    return dict(seeds=list(SEEDS), budgets=list(GRID), curves=curves, per_seed=per_seed, prior_groups=groups,
                per_spi=spi, paired=paired, costs=costs, censored_at_12=censored,
                zero_version_bitwise_comparisons=anchors, lexical_k1_discordant=token_k1,
                native_qualification_episodes=len(rows)*3, held_out_query_predictions=len(rows)*2,
                first_update_definition="first passing measured k; conditional and right-censored k+1; main contrast uses cap 13")


def output_text(path, data):
    durable_write(path, data.encode(), exclusive=True)
    path.chmod(0o444)


def output_csv(path, data):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    output_text(path, out.getvalue())


def curve_csv(curves):
    return [dict(**{axis: coordinate for axis, coordinate in row.items() if not isinstance(coordinate, dict)},
                 metric=key, **value) for row in curves for key, value in row.items() if isinstance(value, dict)]


def lookup(summary, feature, k, arm):
    return next(r for r in summary["curves"] if (r["feature"], r["k"], r["arm"]) == (feature, k, arm))


def fmt(value, sep=" ± ", ndigits=2):
    if value["mean"] is None:
        return "—"
    if value["sd"] is None:
        return f"{value['mean']:.{ndigits}f} ({value['seeds']} seed)"
    return f"{value['mean']:.{ndigits}f}{sep}{value['sd']:.{ndigits}f}"


def latex(summary):
    lines = [r"% v4 S1 supplement. 5 paired seeds, mean and sample SD.",
             r"\begin{tabular}{lr|rr|rr|rr}", r"\hline",
             r" & & \multicolumn{2}{c|}{Qualification (\%)} & \multicolumn{2}{c|}{Query (\%)} & \multicolumn{2}{c}{Updates to qualify$^{*}$} \\",
             r"Feature & $k$ & Cold & SPT & Cold & SPT & Cold & SPT \\", r"\hline"]
    names = {"Round 2": "Round~2", "词元": "Token"}
    for feature, k in product(FEATURES, GRID):
        cols = [lookup(summary, feature, k, arm)[key] for key in ("qualified_pct", "query_pct", "first_restricted") for arm in ARMS]
        lines.append(" & ".join([names[feature], str(k)] + ["$"+fmt(cell, r" \pm ")+"$" for cell in cols])+r" \\")
    lines.extend([r"\hline", r"\end{tabular}",
                  r"% * First passing measured budget, censored at k+1 (13 at k=12).",
                  r"% Contrasts are Evolved minus Cold, paired over seeds. CIs use 3,125 exact resamples.",
                  r"\begin{tabular}{llrrr}", r"\hline", r"Feature & Metric & Effect [95\% CI] & Exact $p$ & Holm $p$ \\", r"\hline"])
    for r in summary["paired"]:
        lab = {"qualified":"$k=0$ Qualification (pp)", "query":"$k=0$ Query (pp)", "updates":"Updates to qualify"}[r["metric"]]
        lo,hi=r["ci95"]
        effect = rf"${r['mean']:+.2f}\;[{lo:+.2f},{hi:+.2f}]$"
        lines.append(f"{names[r['feature']]} & {lab} & {effect} & {r['exact_p']:.4f} & {r['holm_p']:.4f} " + r"\\")
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines)+"\n"


def emit(output):
    timing = readonly(output / "timing.json", sha(output / "timing.json"))
    raw = readonly(output / "runs.json", timing["runs_sha256"])
    if sha(output / "plan.json") != raw["plan_sha256"]:
        raise PermissionError("S1 paired plan SHA changed")
    before, after = [readonly(output / f"historical-pins-{phase}.json", sha(output / f"historical-pins-{phase}.json"))
                     for phase in ("before","after")]
    if before != after:
        raise PermissionError("historical SHA ledger differs")
    summary = summarize(raw["runs"])
    summary.update(plan_sha256=raw["plan_sha256"], runs_sha256=timing["runs_sha256"],
                   historical_sha256=sha(output / "historical-pins-after.json"))
    pin = publish(output / "summary.json", summary)
    output_csv(output / "curve.csv", curve_csv(summary["curves"]))
    output_csv(output / "curve-per-seed.csv", summary["per_seed"])
    output_csv(output / "spi.csv", summary["per_spi"])
    output_csv(output / "prior-groups.csv", curve_csv(summary["prior_groups"]))
    output_text(output / "paper-table.tex", latex(summary))
    print(f"summary SHA-256 {pin}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    emit(local_path(args.output, ("logs/alfworld-kecrl-v1",)))
