"""Compare a rerun with the committed results.

    RESULTS_DIR=rerun python mlp.py            # ... the validation-side pipeline, see README.md
    python verify_rerun.py rerun

Checks, file by file, that the rerun reproduced results/: the cross-validation table, the
trained weights (when results/models/ is present), the validation summary and per-image
outcomes, the selection, and the statistics. Reads no images.
"""
import json
import os
import sys

import numpy as np
import torch

REFERENCE = "results"


def max_diff(a, b, path=""):
    """Largest absolute difference between two JSON-like objects; inf on any structural mismatch."""
    if isinstance(a, dict) and isinstance(b, dict):
        return max([max_diff(a[k], b[k], f"{path}/{k}") for k in a] + [0.0]) if a.keys() == b.keys() else float("inf")
    if isinstance(a, list) and isinstance(b, list):
        return max([max_diff(x, y, path) for x, y in zip(a, b)] + [0.0]) if len(a) == len(b) else float("inf")
    if isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or a is None:
        return 0.0 if a == b else float("inf")
    return abs(a - b)


def main():
    rerun = sys.argv[1] if len(sys.argv) > 1 else "rerun"
    rows = []
    for name in ["cv.json", "val_summary.json", "selection.json", "val_paired.json", "val_control.json"]:
        a, b = f"{REFERENCE}/{name}", f"{rerun}/{name}"
        if os.path.exists(a) and os.path.exists(b):
            rows.append((name, max_diff(json.load(open(a)), json.load(open(b)))))
        else:
            rows.append((name, None))
    for name in ["val_correct.npz", "val_control_correct.npz"]:
        a, b = f"{REFERENCE}/{name}", f"{rerun}/{name}"
        if os.path.exists(a) and os.path.exists(b):
            za, zb = np.load(a), np.load(b)
            same_keys = sorted(za.keys()) == sorted(zb.keys())
            n_diff = sum(int((za[k] != zb[k]).sum()) for k in za.keys()) if same_keys else -1
            rows.append((f"{name} (per-image outcomes that differ)", float(n_diff) if same_keys else float("inf")))
        else:
            rows.append((name, None))
    if os.path.isdir(f"{REFERENCE}/models") and os.path.isdir(f"{rerun}/models"):
        worst = 0.0
        for f in sorted(os.listdir(f"{REFERENCE}/models")):
            a, b = f"{REFERENCE}/models/{f}", f"{rerun}/models/{f}"
            if f.endswith(".pt"):
                sa, sb = torch.load(a), torch.load(b)
                worst = max([worst] + [float((sa[k] - sb[k]).abs().max()) for k in sa])
            elif f.endswith(".npz"):
                za, zb = np.load(a), np.load(b)
                worst = max([worst] + [float(np.abs(za[k] - zb[k]).max()) for k in za.keys()])
        rows.append(("models/ (largest weight difference)", worst))
    else:
        rows.append(("models/", None))

    ok = True
    for name, d in rows:
        if d is None:
            print(f"  skipped   {name}: missing on one side")
        else:
            ok &= d == 0.0
            print(f"  {'identical' if d == 0.0 else 'DIFFERS  '} {name}: largest difference {d:g}")
    print("Rerun reproduces the committed results exactly." if ok else "Rerun does NOT match the committed results.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
