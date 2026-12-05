"""Statistics on saved evaluation results. Loads no images and trains nothing.

    python analysis.py --split val     # writes results/val_paired.json (and val_control.json)
    python analysis.py --split test    # reads the saved test outcomes; does not touch the data

The paired comparison: a quantized model and its fp32 parent are the same trained network
scored on the same images, so the effect of quantization is the mean of the per-image
difference in correctness. Its 95% interval comes from a two-level bootstrap that resamples
images (shared by all seeds) and, for the MLPs, the trained seeds.

Comparisons between two different groups of models (the MLP against the baseline, one weight
decay against another) resample the same images for both groups and the seeds of each group
independently.
"""
import argparse
import json
import os

import numpy as np

import common as C

MARGIN = 0.01
N_BOOT = 5000
GROUPS = ["lr"] + [f"mlp_wd{wd:g}" for wd in C.WEIGHT_DECAYS]
CONTROL_VARIANTS = ["int4", "prune", "round", "int4-row", "prune-row", "round-row"]


def members(group):
    return ["lr"] if group == "lr" else [f"{group}_s{s}" for s in C.SEEDS]


def load(split):
    return (json.load(open(f"{C.RESULTS_DIR}/{split}_summary.json")),
            np.load(f"{C.RESULTS_DIR}/{split}_correct.npz"))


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


def _replicates(D, n_boot, seed, independent=False):
    """Bootstrap replicates of the grand mean of D (seeds x images). The image resamples are the
    same for every call; `independent` draws the seed resamples from a second stream, for the
    second of two groups being compared."""
    S, N = D.shape
    W, seed_idx = _resamples(S, N, n_boot, seed)
    if independent:
        seed_idx = np.random.default_rng([seed, 1, S]).integers(0, S, size=(n_boot, S))
    per_seed = (W @ D.astype(np.float32).T) / N                     # n_boot x S
    return np.take_along_axis(per_seed, seed_idx, axis=1).mean(1)


def two_level_bootstrap(D, n_boot=N_BOOT, seed=0):
    """D: seeds x images. Returns (estimate, lo, hi) for the grand mean, resampling images and seeds."""
    reps = _replicates(D, n_boot, seed)
    return float(D.mean()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))


def verdict(lo, hi, margin=MARGIN):
    if lo > margin or hi < -margin:
        return "material"
    if -margin < lo and hi < margin:
        return "none"
    return "inconclusive"


def _diff(D):
    est, lo, hi = two_level_bootstrap(D)
    return {"diff": est, "lo": lo, "hi": hi, "per_seed": D.mean(1).tolist(), "verdict": verdict(lo, hi)}


def paired(correct, group, precision, metric, eps_index=None):
    return _diff(outcomes(correct, group, precision, metric, eps_index)
                 - outcomes(correct, group, "fp32", metric, eps_index))


def level(correct, group, precision, metric, eps_index=None):
    """Accuracy of one group: mean, SD over seeds, and a two-level bootstrap interval."""
    A = outcomes(correct, group, precision, metric, eps_index)
    est, lo, hi = two_level_bootstrap(A)
    per_seed = A.mean(1)
    return {"mean": est, "lo": lo, "hi": hi, "per_seed": per_seed.tolist(),
            "sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None}


def gap(A, B, n_boot=N_BOOT, seed=0):
    """Accuracy of group A minus group B (each seeds x images, same images). The images are
    resampled jointly and the seeds of each group independently. `exceeds` says whether the
    95% interval excludes zero."""
    reps = _replicates(A, n_boot, seed) - _replicates(B, n_boot, seed, independent=True)
    lo, hi = float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
    return {"diff": float(A.mean() - B.mean()), "lo": lo, "hi": hi, "exceeds": bool(lo > 0 or hi < 0)}


def proportion_interval(k, n, n_boot=N_BOOT, seed=0):
    """Image-bootstrap interval for an accuracy of k correct out of n. The bootstrap of a 0/1
    mean depends only on the counts, so this equals resampling the per-image outcomes."""
    v = np.zeros((1, n), dtype=np.int8)
    v[0, :k] = 1
    _, lo, hi = two_level_bootstrap(v, n_boot, seed)
    return {"mean": k / n, "lo": lo, "hi": hi}


def extras(summary, correct, selected_wd):
    """Comparisons quoted in the text that are not quantized-minus-parent differences."""
    eps = summary["epsilons"]
    e = eps.index
    sel = f"mlp_wd{selected_wd:g}"
    o = lambda g, q, m, x=None: outcomes(correct, g, q, m, None if x is None else e(x))
    out = {"selected": sel}
    out["selected_minus_lr"] = {"clean": gap(o(sel, "fp32", "clean"), o("lr", "fp32", "clean"))} | {
        f"{m}@{x:g}": gap(o(sel, "fp32", m, x), o("lr", "fp32", m, x)) for m in ("fgsm", "pgd") for x in (0.05, 0.1)}
    hi_wd, lo_wd, mid_wd = "mlp_wd0.01", "mlp_wd0", "mlp_wd0.001"
    out["wd0.01_minus_wd0"] = {q: {"clean": gap(o(hi_wd, q, "clean"), o(lo_wd, q, "clean")),
                                   "pgd@0.1": gap(o(hi_wd, q, "pgd", 0.1), o(lo_wd, q, "pgd", 0.1))}
                               for q in C.PRECISIONS}
    out["wd0.01_minus_wd0.001"] = {f"{m}@{x:g}": gap(o(hi_wd, "fp32", m, x), o(mid_wd, "fp32", m, x))
                                   for m, x in (("pgd", 0.05), ("pgd", 0.1), ("fgsm", 0.1))}
    out["fgsm_minus_pgd@0.1"] = {g: _diff(o(g, "fp32", "fgsm", 0.1) - o(g, "fp32", "pgd", 0.1)) for g in GROUPS}
    n, lr = summary["n"], summary["models"]["lr"]["precisions"]
    out["lr_check"] = {q: {k: [proportion_interval(round(a * n), n) for a in lr[q][k]]
                           for k in ("certified_acc", "pgd_noclip_acc", "fgsm_noclip_acc", "pgd_acc", "fgsm_acc")}
                       for q in ("fp32", "int4")}
    return out


def control(correct):
    """Exploratory control (validation only, see control.py): each variant of int4 against the
    fp32 parent, paired on the same images, with the same bootstrap and verdicts."""
    path = f"{C.RESULTS_DIR}/val_control_correct.npz"
    if not os.path.exists(path):
        return None
    ctrl, info = np.load(path), json.load(open(f"{C.RESULTS_DIR}/val_control_summary.json"))
    eps = info["epsilons"]
    out = {"epsilons": eps, "variants": CONTROL_VARIANTS, "paired": {}, "weights": info["weights"]}
    for g in GROUPS:
        out["paired"][g] = {}
        for v in CONTROL_VARIANTS:
            rows = {m: np.stack([ctrl[f"{mid}|{v}|{m}"] for mid in members(g)]).astype(np.int8)
                    for m in ("clean", "fgsm", "pgd")}
            out["paired"][g][v] = {"clean": _diff(rows["clean"] - outcomes(correct, g, "fp32", "clean"))} | {
                m: [_diff(rows[m][:, i] - outcomes(correct, g, "fp32", m, i)) for i in range(len(eps))]
                for m in ("fgsm", "pgd")}
    return out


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
    selection = f"{C.RESULTS_DIR}/selection.json"
    if os.path.exists(selection):
        out["extra"] = extras(summary, correct, json.load(open(selection))["selected_weight_decay"])
    with open(f"{C.RESULTS_DIR}/{args.split}_paired.json", "w") as f:
        json.dump(out, f)
    print(f"wrote {C.RESULTS_DIR}/{args.split}_paired.json")
    if args.split == "val":
        ctrl = control(correct)
        if ctrl is not None:
            with open(f"{C.RESULTS_DIR}/val_control.json", "w") as f:
                json.dump(ctrl, f)
            print(f"wrote {C.RESULTS_DIR}/val_control.json")


if __name__ == "__main__":
    main()
