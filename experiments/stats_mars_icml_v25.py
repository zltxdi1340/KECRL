"""Pre-specified root-level inference. Each paired root contributes one number."""

from pathlib import Path
import sys
import numpy as np
from src.algorithms.mars_icml_v25 import PRIMARY
from experiments.audit_mars_ab_v23 import load, publish

DRAWS = 100000
BOOT = 20000
ALPHA = 0.05
MINIMUM = 0.005


def holm(ps):
    if not ps or not all(np.isfinite(p) and 0 <= p <= 1 for p in ps.values()):
        raise ValueError("invalid p")
    corrected = {}
    h = 0.0
    for i, k in enumerate(sorted(ps, key=ps.get)):
        h = max(h, min(1.0, (len(ps) - i) * ps[k]))
        corrected[k] = h
    return corrected


def tail(x, signs):
    if signs.ndim != 2 or signs.shape[1] != len(x) or not np.isin(signs, [-1, 1]).all():
        raise ValueError("invalid signs")
    return int(np.sum(signs @ x >= x.sum() - 1e-12))


def flip(x):
    if len(x) <= 16:
        j = np.arange(1 << len(x))[:, None]
        signs = 1 - 2 * ((j >> np.arange(len(x))) & 1)
        return tail(x, signs) / len(signs)
    rng = np.random.default_rng(250310)
    k = 0
    for j in range(0, DRAWS, 2000):
        signs = (
            rng.integers(2, size=(min(2000, DRAWS - j), len(x)), dtype=np.int8) * 2 - 1
        )
        k += tail(x, signs)
    return (1 + k) / (1 + DRAWS)


def contrast(values, primary=False):
    x = np.asarray(values, dtype=float)
    if not (x.ndim == 1 and len(x) > 0 and np.isfinite(x).all()):
        raise ValueError("invalid paired roots")
    samples = np.random.default_rng(250311).choice(x, (BOOT, len(x))).mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    result = dict(
        mean=float(x.mean()),
        lo=float(lo),
        hi=float(hi),
        wins=int(sum(x > 1e-12)),
        ties=int(sum(abs(x) <= 1e-12)),
    )
    if primary:
        result["p"] = flip(x)
    return result


def power(old, n):
    """Empirical centered paired-root resampling with shared Monte Carlo signs."""
    rows = [load(old / f"audit-{i}.json") for i in range(16)]
    x = np.array(
        [[row[k]["auc"] - row["joint"]["auc"] for k in PRIMARY] for row in rows]
    )
    rng = np.random.default_rng(250312)
    centered = x - x.mean(0)
    out = dict(
        n=n,
        source="v24 development",
        sd=x.std(0, ddof=1).tolist(),
        simulations=3000,
        signs=1999,
    )
    signs = (rng.integers(2, size=(1999, n)) * 2 - 1).astype(float)
    errors = centered[rng.integers(16, size=(3000, n))]
    for delta in (0.0, 0.005, 0.0075):
        values = errors + delta
        obs = values.mean(1)
        # Same null signs within each simulation across the three comparisons.
        passes = []
        for batch in np.array_split(values, 30):
            scores = (signs @ batch.transpose(1, 0, 2).reshape(n, -1)).reshape(
                1999, -1, 3
            )
            p = (1 + (scores >= batch.sum(1) - 1e-12).sum(0)) / 2000
            passes.extend((np.sort(p, axis=1) <= ALPHA / np.arange(3, 0, -1)).all(1))
        out[str(delta)] = dict(
            all_significant=float(np.mean(passes)),
            joint_gate=float(np.mean(np.array(passes) & (obs >= MINIMUM).all(1))),
        )
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    publish(Path(sys.argv[2]), power(Path(sys.argv[1]), 80))
