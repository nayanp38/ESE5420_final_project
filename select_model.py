"""Fix every remaining choice on the validation split, before the test set is scored.

Writes results/selection.json, which evaluate.py requires before it will load the test set.
Both rules below were stated in the early draft (16 November), before these runs existed.
"""
import json

import numpy as np

import common as C

CLEAN_TOLERANCE = 0.01      # eligible if within one point of the best mean clean accuracy
MARGIN = 0.01               # a quantization effect matters only beyond +/- one point
SELECT_EPS = 0.1


def main():
    val = json.load(open(f"{C.RESULTS_DIR}/val_summary.json"))
    i = val["epsilons"].index(SELECT_EPS)
    rows = []
    for wd in C.WEIGHT_DECAYS:
        runs = [m["precisions"]["fp32"] for m in val["models"].values()
                if m["family"] == "mlp" and m["wd"] == wd]
        assert len(runs) == len(C.SEEDS)
        rows.append({"wd": wd, "clean": float(np.mean([r["clean_acc"] for r in runs])),
                     "fgsm": float(np.mean([r["fgsm_acc"][i] for r in runs]))})
    best_clean = max(r["clean"] for r in rows)
    for r in rows:
        r["eligible"] = bool(r["clean"] >= best_clean - CLEAN_TOLERANCE)
    chosen = max((r for r in rows if r["eligible"]), key=lambda r: r["fgsm"])
    for r in rows:
        print(f"wd {r['wd']:g}: clean {r['clean']:.4f}  FGSM@{SELECT_EPS} {r['fgsm']:.4f}  "
              f"{'eligible' if r['eligible'] else 'not eligible'}")
    print(f"selected weight decay: {chosen['wd']:g}")
    out = {
        "selection_rule": "Among MLP weight decays whose mean validation clean accuracy (fp32, over "
                          "seeds) is within one point of the best, take the highest mean validation "
                          "FGSM accuracy at epsilon = 0.1.",
        "candidates": rows, "selected_weight_decay": chosen["wd"],
        "margin_rule": "A quantization effect (quantized minus fp32 accuracy, paired on the same "
                       "images) is 'material' if its 95% interval lies entirely beyond +/- one "
                       "point, 'no material effect' if the interval lies entirely within +/- one "
                       "point, and 'inconclusive' otherwise.",
        "margin": MARGIN,
        "frozen": {"seeds": C.SEEDS, "weight_decays": C.WEIGHT_DECAYS, "epsilons": C.EPSILONS,
                   "precisions": list(C.PRECISIONS), "pgd_steps": C.PGD_STEPS,
                   "pgd_step_size": "2.5 * eps / steps", "pgd_start": "uniform, seed 0, shared by all models",
                   "headline_epsilon": SELECT_EPS},
    }
    with open(f"{C.RESULTS_DIR}/selection.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {C.RESULTS_DIR}/selection.json")


if __name__ == "__main__":
    main()
