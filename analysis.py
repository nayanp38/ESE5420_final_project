"""Statistics on saved evaluation results. Loads no images and trains nothing.

    python analysis.py --split val     # writes results/val_paired.json
    python analysis.py --split test    # reads the saved test outcomes; does not touch the data

The paired comparison: a quantized model and its fp32 parent are the same trained network
scored on the same images, so the effect of quantization is the mean of the per-image
difference in correctness. Its 95% interval comes from a two-level bootstrap that resamples
images (shared by all seeds) and, for the MLPs, the trained seeds.
"""
import argparse
import json

import numpy as np

import common as C

MARGIN = 0.01
N_BOOT = 5000
GROUPS = ["lr"] + [f"mlp_wd{wd:g}" for wd in C.WEIGHT_DECAYS]


def members(group):
    return ["lr"] if group == "lr" else [f"{group}_s{s}" for s in C.SEEDS]


def load(split):
    return json.load(open(f"results/{split}_summary.json")), np.load(f"results/{split}_correct.npz")


def outcomes(correct, group, precision, metric, eps_index=None):
    """seeds x images 0/1 array for one group, precision and metric ('clean', 'fgsm', 'pgd', 'cert')."""
    rows = [correct[f"{m}|{precision}|{metric}"] for m in members(group)]
    return np.stack([r if metric == "clean" else r[eps_index] for r in rows]).astype(np.int8)


_RESAMPLES = {}


def _resamples(S, N, n_boot, seed):
    """Image counts (n_boot x N) and seed indices (n_boot x S), drawn once and reused so that
    every comparison sees the same resampled images."""
    key = (S, N, n_boot, seed)
    if key not in _RESAMPLES:
        rng = np.random.default_rng(seed)
        W = rng.multinomial(N, np.full(N, 1.0 / N), size=n_boot).astype(np.float32)
        _RESAMPLES[key] = (W, rng.integers(0, S, size=(n_boot, S)))
    return _RESAMPLES[key]


def two_level_bootstrap(D, n_boot=N_BOOT, seed=0):
    """D: seeds x images. Returns (estimate, lo, hi) for the grand mean, resampling images and seeds."""
    S, N = D.shape
    W, seed_idx = _resamples(S, N, n_boot, seed)
    per_seed = (W @ D.astype(np.float32).T) / N                     # n_boot x S
    reps = np.take_along_axis(per_seed, seed_idx, axis=1).mean(1)
    return float(D.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def verdict(lo, hi, margin=MARGIN):
    if lo > margin or hi < -margin:
        return "material"
    if -margin < lo and hi < margin:
        return "none"
    return "inconclusive"


def paired(correct, group, precision, metric, eps_index=None):
    D = outcomes(correct, group, precision, metric, eps_index) - outcomes(correct, group, "fp32", metric, eps_index)
    est, lo, hi = two_level_bootstrap(D)
    return {"diff": est, "lo": lo, "hi": hi, "per_seed": D.mean(1).tolist(), "verdict": verdict(lo, hi)}


def level(correct, group, precision, metric, eps_index=None):
    """Accuracy of one group: mean, SD over seeds, and a two-level bootstrap interval."""
    A = outcomes(correct, group, precision, metric, eps_index)
    est, lo, hi = two_level_bootstrap(A)
    per_seed = A.mean(1)
    return {"mean": est, "lo": lo, "hi": hi, "per_seed": per_seed.tolist(),
            "sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    summary, correct = load(args.split)
    eps = summary["epsilons"]
    out = {"split": args.split, "epsilons": eps, "margin": MARGIN, "n_boot": N_BOOT,
           "levels": {}, "paired": {}}
    for g in GROUPS:
        out["levels"][g], out["paired"][g] = {}, {}
        for prec in C.PRECISIONS:
            lv = {"clean": level(correct, g, prec, "clean")}
            for metric in ("fgsm", "pgd", "cert"):
                lv[metric] = [level(correct, g, prec, metric, i) for i in range(len(eps))]
            out["levels"][g][prec] = lv
            if prec == "fp32":
                continue
            pr = {"clean": paired(correct, g, prec, "clean")}
            for metric in ("fgsm", "pgd", "cert"):
                pr[metric] = [paired(correct, g, prec, metric, i) for i in range(len(eps))]
            out["paired"][g][prec] = pr
        i = eps.index(0.1)
        p = out["paired"][g]["int4"]
        print(f"{g}: int4 - fp32 at eps 0.1:  " + "  ".join(
            f"{m} {100 * p[m][i]['diff']:+.2f} [{100 * p[m][i]['lo']:+.2f}, {100 * p[m][i]['hi']:+.2f}] {p[m][i]['verdict']}"
            for m in ("fgsm", "pgd")), flush=True)
    with open(f"results/{args.split}_paired.json", "w") as f:
        json.dump(out, f)
    print(f"wrote results/{args.split}_paired.json")


if __name__ == "__main__":
    main()
