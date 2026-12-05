"""Exploratory control, validation split only: which part of int4 rounding changes robustness?

    python control.py        # then: python analysis.py --split val

This was run AFTER the test results had been seen, so it is reported as exploratory and it
never loads the test set. int4 rounding does two things to a weight matrix: it sets the small
weights to exactly zero, and it moves the remaining weights onto a coarse grid. For every
trained model and both scale choices (one scale per matrix, one per row) this script scores
three versions against the fp32 parent:

    int4        every weight rounded (recomputed here; must reproduce evaluate.py exactly)
    prune       the weights int4 rounds to zero are zeroed; the others keep their fp32 value
    round       the weights int4 keeps are rounded to its grid; the ones it would zero keep fp32

Writes results/val_control_summary.json and results/val_control_correct.npz.
"""
import copy
import json

import numpy as np
import torch

import common as C

VARIANTS = {"int4": ("int4", False), "prune": ("prune", False), "round": ("round", False),
            "int4-row": ("int4", True), "prune-row": ("prune", True), "round-row": ("round", True)}


def make_variant(model, kind, per_row):
    q = copy.deepcopy(model)
    with torch.no_grad():
        for lin in C.linears(q):
            w = lin.weight.clone()
            wq = C.quantize_tensor(w, 4, per_row)
            zeroed = wq == 0
            new = {"int4": wq, "prune": torch.where(zeroed, torch.zeros_like(w), w),
                   "round": torch.where(zeroed, w, wq)}[kind]
            lin.weight.copy_(new)
    return q


def main():
    torch.set_num_threads(8)
    X, y = (torch.tensor(a) for a in C.load_eval_split("val"))      # validation only, by design
    start = torch.rand(X.shape, generator=torch.Generator().manual_seed(0)) * 2 - 1
    saved = np.load(f"{C.RESULTS_DIR}/val_correct.npz")
    model_ids = ["lr"] + [C.mlp_id(wd, s) for wd in C.WEIGHT_DECAYS for s in C.SEEDS]
    arrays, weights = {}, {}
    for mid in model_ids:
        base = C.load_model(mid)
        weights[mid] = {"fp32": {**C.weight_stats(base), "linf_bound": C.linf_bound(base),
                                 "spectral_bound": C.spectral_bound(base)}}
        line = []
        for name, (kind, per_row) in VARIANTS.items():
            m = make_variant(base, kind, per_row)
            clean = C.correct(m, X, y)
            fgsm = torch.stack([C.fgsm_correct(m, X, y, e) for e in C.EPSILONS])
            pgd = torch.stack([C.pgd_correct(m, X, y, e, start) for e in C.EPSILONS])
            for metric, t in [("clean", clean), ("fgsm", fgsm), ("pgd", pgd)]:
                arrays[f"{mid}|{name}|{metric}"] = t.numpy()
            if kind == "int4":      # the recomputed int4 must be the one evaluate.py scored
                assert np.array_equal(pgd.numpy(), saved[f"{mid}|{name}|pgd"]), (mid, name)
            weights[mid][name] = {**C.weight_stats(m), "linf_bound": C.linf_bound(m),
                                  "spectral_bound": C.spectral_bound(m)}
            line.append(f"{name} {pgd[C.EPSILONS.index(0.1)].float().mean().item():.4f}")
        print(f"{mid}: PGD@0.1  " + "  ".join(line), flush=True)
    with open(f"{C.RESULTS_DIR}/val_control_summary.json", "w") as f:
        json.dump({"split": "val", "epsilons": C.EPSILONS, "variants": list(VARIANTS), "weights": weights}, f, indent=1)
    np.savez_compressed(f"{C.RESULTS_DIR}/val_control_correct.npz", **arrays)
    print(f"wrote {C.RESULTS_DIR}/val_control_summary.json and val_control_correct.npz")


if __name__ == "__main__":
    main()
