"""Build video/slides.html, the click-through visual aid for the five-minute talk.

    python video/make_slides.py          # run from the repository root

Every number on the slides is read from the saved results (results/*.json), the same files
the paper's tables use. Two things are computed here for illustration, on the VALIDATION
split only: one adversarial example for the opening slide, and a sample of first-layer
weights for the rounding animations. The test set is never loaded.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import common as C                                    # noqa: E402
from analysis import GROUPS, members                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO_MODEL = "mlp_wd0.001_s0"       # the selected weight decay, first seed
DEMO_IMAGE = 14                     # index into the validation split
N_WEIGHTS = 150                     # first-layer weights shown as dots

LABELS = {"lr": "Logistic regression", "mlp_wd0": "MLP, λ = 0", "mlp_wd0.0001": "MLP, λ = 10⁻⁴",
          "mlp_wd0.001": "MLP, λ = 10⁻³", "mlp_wd0.01": "MLP, λ = 10⁻²"}


def pct(x):
    return round(100 * float(x), 2)


def interval(d, key="mean"):
    return {"v": pct(d[key]), "lo": pct(d["lo"]), "hi": pct(d["hi"]), "verdict": d.get("verdict")}


def results():
    R = C.RESULTS_DIR
    paired = json.load(open(f"{R}/test_paired.json"))
    summary = json.load(open(f"{R}/test_summary.json"))
    control = json.load(open(f"{R}/val_control.json"))
    eps = paired["epsilons"]
    i = eps.index(0.1)
    L, P, X = paired["levels"], paired["paired"], paired["extra"]
    mean = lambda g, q, k: float(np.mean([summary["models"][m]["precisions"][q][k] for m in members(g)]))
    worst8 = max(abs(d["diff"]) for g in GROUPS for m in ("fgsm", "pgd") for d in P[g]["int8"][m])
    ck = X["lr_check"]["fp32"]
    return {
        "groups": [{"id": g, "label": LABELS[g]} for g in GROUPS],
        "selected": X["selected"],
        "eps": eps,
        "clean": {g: pct(L[g]["fp32"]["clean"]["mean"]) for g in GROUPS},
        "pgd": {g: [interval(d) for d in L[g]["fp32"]["pgd"]] for g in GROUPS},
        "pgd01": {g: interval(L[g]["fp32"]["pgd"][i]) for g in GROUPS},
        "pgd01_int8": {g: pct(L[g]["int8"]["pgd"][i]["mean"]) for g in GROUPS},
        "int8_max": round(100 * worst8, 2),
        "bound": {g: {"fp32": round(mean(g, "fp32", "spectral_bound"), 4),
                      "int4": round(mean(g, "int4", "spectral_bound"), 4)} for g in GROUPS},
        "paired": {q: {g: [interval(d, "diff") for d in P[g][q]["pgd"]] for g in GROUPS}
                   for q in ("int4", "int4-row")},
        "gap_sel_lr": interval(X["selected_minus_lr"]["pgd@0.1"], "diff"),
        "gap_wd": interval(X["wd0.01_minus_wd0"]["fp32"]["pgd@0.1"], "diff"),
        "gap_wd_clean": interval(X["wd0.01_minus_wd0"]["fp32"]["clean"], "diff"),
        "gap_wd_all": {q: pct(v["pgd@0.1"]["diff"]) for q, v in X["wd0.01_minus_wd0"].items()},
        "lr_check": [{"eps": e, "exact": pct(ck["certified_acc"][eps.index(e)]["mean"]),
                      "pgd": pct(ck["pgd_noclip_acc"][eps.index(e)]["mean"]),
                      "fgsm": pct(ck["fgsm_noclip_acc"][eps.index(e)]["mean"])} for e in (0.025, 0.05, 0.1)],
        "control": {g: {v: interval(control["paired"][g][v]["pgd"][control["epsilons"].index(0.1)], "diff")
                        for v in ("prune", "round", "int4")} for g in GROUPS},
    }


def illustrations():
    """One adversarial example and a sample of weights, from the validation split and one model."""
    torch.set_num_threads(8)
    X, y = (torch.tensor(a) for a in C.load_eval_split("val"))
    model = C.load_model(DEMO_MODEL)
    n = DEMO_IMAGE + 1
    x, t = X[:n], y[:n]
    start = (torch.rand(X.shape, generator=torch.Generator().manual_seed(0)) * 2 - 1)[:n]
    eps, steps = 0.1, C.PGD_STEPS
    delta = (x + eps * start).clamp(0, 1) - x                       # same PGD as common.pgd_correct
    for _ in range(steps):
        g = C._input_grad(model, x + delta, t)
        delta = (delta + 2.5 * eps / steps * g.sign()).clamp(-eps, eps)
        delta = (x + delta).clamp(0, 1) - x
    with torch.no_grad():
        clean_pred = int(model(x).argmax(1)[DEMO_IMAGE])
        adv_pred = int(model(x + delta).argmax(1)[DEMO_IMAGE])
    label = int(t[DEMO_IMAGE])
    assert clean_pred == label and adv_pred != label, "pick a demo image the attack fools"
    assert float(delta[DEMO_IMAGE].abs().max()) <= eps + 1e-6
    adv = {"clean": [round(float(v), 3) for v in x[DEMO_IMAGE]],
           "adv": [round(float(v), 3) for v in (x + delta)[DEMO_IMAGE]],
           "label": label, "pred": adv_pred, "eps": eps}

    W = C.linears(model)[0].weight.detach()
    q8, q4, q4r = (C.quantize_tensor(W, 8), C.quantize_tensor(W, 4), C.quantize_tensor(W, 4, per_row=True))
    idx = np.random.default_rng(0).choice(W.numel(), size=N_WEIGHTS, replace=False)
    pick = lambda M: [round(float(v), 5) for v in M.flatten()[idx]]
    w, a4 = np.array(pick(W)), np.array(pick(q4))
    weights = {"w": pick(W), "q8": pick(q8), "q4": pick(q4), "q4row": pick(q4r),
               "prune": [round(float(v), 5) for v in np.where(a4 == 0, 0.0, w)],
               "round": [round(float(v), 5) for v in np.where(a4 == 0, w, a4)],
               "max": round(float(W.abs().max()), 5), "scale4": round(float(W.abs().max()) / 7, 5),
               "zero4": round(100 * float((q4 == 0).float().mean())),
               "zero4row": round(100 * float((q4r == 0).float().mean())),
               "zero8": round(100 * float((q8 == 0).float().mean()))}
    return adv, weights


def main():
    data = results()
    data["adv"], data["weights"] = illustrations()
    template = open(f"{HERE}/slides_template.html").read()
    assert template.count("/*DATA*/") == 1
    with open(f"{HERE}/slides.html", "w") as f:
        f.write(template.replace("/*DATA*/", json.dumps(data)))
    w = data["weights"]
    print(f"wrote video/slides.html  (demo image: true {data['adv']['label']}, read as {data['adv']['pred']}; "
          f"layer zeroed by int4: {w['zero4']}% per-tensor, {w['zero4row']}% per-row)")


if __name__ == "__main__":
    main()
