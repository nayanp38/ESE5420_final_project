"""Baseline: multinomial logistic regression with an L2 penalty.

The penalty is tuned by stratified 5-fold CV inside the 50,000-image training split, repeated
with each seed's fold shuffle. The model is refit on all 50,000 at the chosen C and saved to
results/models/lr.npz. Scoring is done by evaluate.py. The MNIST test set is not loaded here.
"""
import json
import os
import warnings
from collections import Counter

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

import common as C

warnings.filterwarnings("ignore", category=ConvergenceWarning)
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]  # C = 1 / lambda (inverse L2 strength)
K = 5


def main():
    os.makedirs(C.MODEL_DIR, exist_ok=True)
    Xtr, ytr, _, _ = C.load_train_val()
    repeats, fitted = [], {}
    for seed in C.SEEDS:
        cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
        gs = GridSearchCV(LogisticRegression(max_iter=2000, tol=1e-4), {"C": C_GRID},
                          cv=cv, scoring="accuracy", n_jobs=-1, refit=True)
        gs.fit(Xtr, ytr)
        best = gs.best_params_["C"]
        fitted[best] = gs.best_estimator_          # the refit is deterministic given C
        repeats.append({"seed": seed, "best_C": best,
                        "cv_mean": [float(m) for m in gs.cv_results_["mean_test_score"]],
                        "cv_se": [float(s / np.sqrt(K)) for s in gs.cv_results_["std_test_score"]]})
        print(f"fold seed {seed}: best C = {best:g}, CV accuracy {max(repeats[-1]['cv_mean']):.4f}", flush=True)
    # Selection rule: the C chosen by the most repeats (ties broken toward the smaller C).
    counts = Counter(r["best_C"] for r in repeats)
    chosen = min(c for c, n in counts.items() if n == max(counts.values()))
    clf = fitted[chosen]
    np.savez(f"{C.MODEL_DIR}/lr.npz", coef=clf.coef_.astype(np.float32),
             intercept=clf.intercept_.astype(np.float32))
    with open(f"{C.RESULTS_DIR}/cv.json", "w") as f:
        json.dump({"C_grid": C_GRID, "K": K, "chosen_C": chosen, "repeats": repeats}, f, indent=1)
    print(f"chosen C = {chosen:g}; saved {C.MODEL_DIR}/lr.npz")


if __name__ == "__main__":
    main()
