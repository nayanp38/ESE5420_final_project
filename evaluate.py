"""Score every saved model on one split, at every weight precision.

    python evaluate.py --split val     # as often as needed
    python evaluate.py --split test    # ONCE, after results/selection.json fixes every choice

For each model (logistic regression + each MLP weight decay x seed) and each precision
(fp32, int8, int4, per-row int4) this records clean accuracy, FGSM and PGD accuracy on the
epsilon grid, the Lipschitz bounds, and the per-image 0/1 outcomes needed for paired
comparisons. Writes results/<split>_summary.json and results/<split>_correct.npz.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

import common as C


def acc(t):
    return t.float().mean(-1).tolist()


def evaluate_model(model_id, X, y, start, split):
    base = C.load_model(model_id)
    summary, arrays = {}, {}
    for prec in C.PRECISIONS:
        m = C.quantize_weights(base, prec)
        clean = C.correct(m, X, y)
        fgsm = torch.stack([C.fgsm_correct(m, X, y, e) for e in C.EPSILONS])
        pgd = torch.stack([C.pgd_correct(m, X, y, e, start) for e in C.EPSILONS])
        radius = C.certified_radius(m, X, y)
        cert = torch.stack([radius > e for e in C.EPSILONS])
        entry = {"clean_acc": acc(clean), "fgsm_acc": acc(fgsm), "pgd_acc": acc(pgd),
                 "certified_acc": acc(cert), "median_certified_radius": radius.median().item(),
                 "spectral_bound": C.spectral_bound(m), "linf_bound": C.linf_bound(m),
                 **C.weight_stats(m)}
        if split == "val":
            entry["jacobian_lower_bound"] = C.jacobian_lower_bound(m, X)
        if model_id == "lr":
            # Attack-code check: without the [0,1] clip the linear model has an exact answer
            # (certified_acc above), which no attack can beat.
            entry["fgsm_noclip_acc"] = acc(torch.stack(
                [C.fgsm_correct(m, X, y, e, clip=False) for e in C.EPSILONS]))
            entry["pgd_noclip_acc"] = acc(torch.stack(
                [C.pgd_correct(m, X, y, e, start, clip=False) for e in C.EPSILONS]))
        summary[prec] = entry
        for name, t in [("clean", clean), ("fgsm", fgsm), ("pgd", pgd), ("cert", cert)]:
            arrays[f"{model_id}|{prec}|{name}"] = t.numpy()
    return summary, arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    out_json, out_npz = f"{C.RESULTS_DIR}/{args.split}_summary.json", f"{C.RESULTS_DIR}/{args.split}_correct.npz"
    if args.split == "test":
        if not os.path.exists(f"{C.RESULTS_DIR}/selection.json"):
            sys.exit("Refusing to touch the test set: run select_model.py first (fixes every choice).")
        # The committed results/ always counts, so a rerun into another RESULTS_DIR cannot
        # score the test set a second time.
        for done in {out_json, "results/test_summary.json"}:
            if os.path.exists(done):
                sys.exit(f"Refusing to touch the test set again: {done} exists.")
        print("*** Scoring the MNIST test set. This is the single allowed run. ***", flush=True)

    torch.set_num_threads(8)
    X, y = (torch.tensor(a) for a in C.load_eval_split(args.split))
    start = torch.rand(X.shape, generator=torch.Generator().manual_seed(0)) * 2 - 1
    models = {"lr": {"family": "lr"}}
    for wd in C.WEIGHT_DECAYS:
        for seed in C.SEEDS:
            models[C.mlp_id(wd, seed)] = {"family": "mlp", "wd": wd, "seed": seed}

    summary, arrays = {}, {}
    for model_id, meta in models.items():
        s, a = evaluate_model(model_id, X, y, start, args.split)
        summary[model_id] = {**meta, "precisions": s}
        arrays.update(a)
        i = C.EPSILONS.index(0.1)
        print(f"{model_id}: " + "  ".join(
            f"{p} clean {e['clean_acc']:.4f} fgsm {e['fgsm_acc'][i]:.4f} pgd {e['pgd_acc'][i]:.4f}"
            for p, e in s.items()), flush=True)

    with open(out_json, "w") as f:
        json.dump({"split": args.split, "n": len(X), "epsilons": C.EPSILONS,
                   "pgd_steps": C.PGD_STEPS, "models": summary}, f, indent=1)
    np.savez_compressed(out_npz, **arrays)
    print("wrote", out_json, "and", out_npz)


if __name__ == "__main__":
    main()
