"""Shared pieces: data splits, models, weight-only quantization, Lipschitz bounds, attacks.

Conventions (fixed before looking at any results):
  * Pixels are scaled to [0, 1] by dividing by 255. No standardization, so no statistic is
    learned from data and the attack size epsilon is in raw pixel units.
  * The 60,000 MNIST training images are split ONCE (SPLIT_SEED) into 50,000 train and
    10,000 validation. The 10,000-image MNIST test set is loaded only by
    `evaluate.py --split test`, which runs once, after every choice is fixed.
  * Quantization is weight-only and symmetric: scale = max|W| / (2^(b-1) - 1),
    W_q = scale * clamp(round(W / scale), -qmax, qmax), with one scale per weight matrix
    (per-tensor) or one per output unit (per-row). Biases and activations stay fp32, so
    input gradients are exact and the attacks are not fooled by gradient masking.
"""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DATA_DIR = "data"
# Everything the pipeline writes goes under RESULTS_DIR. Set the environment variable to send a
# rerun somewhere else (see README.md); the committed results stay in results/.
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")
MODEL_DIR = f"{RESULTS_DIR}/models"
SPLIT_SEED = 0
N_VAL = 10_000
SEEDS = [0, 1, 2, 3, 4]
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3, 1e-2]
# name -> None (full precision) or (bits, per_row)
PRECISIONS = {"fp32": None, "int8": (8, False), "int4": (4, False), "int4-row": (4, True)}
EPSILONS = [0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2]
PGD_STEPS = 20          # step size is 2.5 * eps / PGD_STEPS (Madry et al. 2018)


# ----------------------------------------------------------------------------- data
def _scale(ds):
    X = ds.data.numpy().reshape(-1, 784).astype(np.float32) / 255.0
    return X, ds.targets.numpy().astype(np.int64)


def load_train_val():
    """Return (X_tr, y_tr, X_val, y_val) as float32 [0,1] arrays, from the MNIST train set only."""
    X, y = _scale(datasets.MNIST(DATA_DIR, train=True, download=True))
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(X))
    val_idx, tr_idx = perm[:N_VAL], perm[N_VAL:]
    return X[tr_idx], y[tr_idx], X[val_idx], y[val_idx]


def load_eval_split(split):
    """(X, y) for 'val' or 'test'. 'test' is the MNIST test set: call it once, at the end."""
    if split == "val":
        return load_train_val()[2:]
    if split == "test":
        return _scale(datasets.MNIST(DATA_DIR, train=False, download=True))
    raise ValueError(split)


# --------------------------------------------------------------------------- models
class MLP(nn.Module):
    """Two-layer MLP: 784 -> 256 (ReLU) -> 10."""

    def __init__(self, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(F.relu(self.fc1(x)))


def linear_model(coef, intercept):
    """Logistic regression weights (10 x 784, 10) as a torch Linear(784, 10)."""
    m = nn.Sequential(nn.Linear(784, 10))
    with torch.no_grad():
        m[0].weight.copy_(torch.as_tensor(coef, dtype=torch.float32))
        m[0].bias.copy_(torch.as_tensor(intercept, dtype=torch.float32))
    return m.eval()


def mlp_id(wd, seed):
    return f"mlp_wd{wd:g}_s{seed}"


def load_model(model_id):
    if model_id == "lr":
        z = np.load(f"{MODEL_DIR}/lr.npz")
        return linear_model(z["coef"], z["intercept"])
    m = MLP()
    m.load_state_dict(torch.load(f"{MODEL_DIR}/{model_id}.pt"))
    return m.eval()


def linears(model):
    return [m for m in model.modules() if isinstance(m, nn.Linear)]


# --------------------------------------------------------------------- quantization
def quantize_tensor(w, bits, per_row=False):
    qmax = 2 ** (bits - 1) - 1
    amax = w.abs().amax(dim=1, keepdim=True) if per_row else w.abs().max()
    scale = (amax / qmax).clamp_min(1e-12)
    return torch.clamp(torch.round(w / scale), -qmax, qmax) * scale


def quantize_weights(model, precision):
    """Copy of model with every Linear weight quantized as PRECISIONS[precision]; biases fp32."""
    q = copy.deepcopy(model)
    spec = PRECISIONS[precision]
    if spec is not None:
        bits, per_row = spec
        with torch.no_grad():
            for lin in linears(q):
                lin.weight.copy_(quantize_tensor(lin.weight, bits, per_row))
    return q


# -------------------------------------------------------------------------- bounds
def spectral_bound(model):
    """Upper bound on the l2 -> l2 Lipschitz constant of the logits: product of layer spectral
    norms (ReLU is 1-Lipschitz). Exact for a single linear layer."""
    return float(np.prod([torch.linalg.matrix_norm(l.weight, ord=2).item() for l in linears(model)]))


def linf_bound(model):
    """Upper bound on the l_inf -> l_inf Lipschitz constant of the logits: product over layers
    of the largest row l1 norm. This is the norm that matches an l_inf attack."""
    return float(np.prod([l.weight.abs().sum(1).max().item() for l in linears(model)]))


def margin_linf_bounds(model):
    """G[y, k] >= Lipschitz constant of (f_y - f_k) with respect to l_inf input changes.
    Linear model: ||w_y - w_k||_1, exact. MLP: sum_j |W2[y,j] - W2[k,j]| * ||W1[j,:]||_1."""
    ls = linears(model)
    W_last = ls[-1].weight
    diff = (W_last[:, None, :] - W_last[None, :, :]).abs()           # 10 x 10 x width
    if len(ls) == 1:
        return diff.sum(-1)
    return diff @ ls[0].weight.abs().sum(1)


def certified_radius(model, X, y):
    """Per-image l_inf radius within which the prediction provably cannot change (ignoring the
    [0,1] clip): min over k != y of margin_k / G[y, k]. Zero if misclassified. For a linear
    model this is the exact robust radius; for the MLP it is a lower bound."""
    with torch.no_grad():
        logits = model(X)
        margins = logits.gather(1, y[:, None]) - logits                # N x 10, zero at k = y
        ratio = margins / margin_linf_bounds(model)[y].clamp_min(1e-12)
        ratio.scatter_(1, y[:, None], float("inf"))
        return ratio.min(1).values.clamp_min(0.0)


def jacobian_lower_bound(model, X, batch=2000):
    """Lower bound on the l2 Lipschitz constant: max over X of the spectral norm of the
    input-to-logit Jacobian."""
    best = 0.0
    for i in range(0, len(X), batch):
        J = torch.func.vmap(torch.func.jacrev(lambda z: model(z.unsqueeze(0)).squeeze(0)))(X[i:i + batch])
        best = max(best, torch.linalg.matrix_norm(J, ord=2).max().item())
    return best


def weight_stats(model):
    """Row l1 norms of the first layer and the share of weights that are exactly zero."""
    ls = linears(model)
    rows = ls[0].weight.abs().sum(1)
    n_zero = sum((l.weight == 0).sum().item() for l in ls)
    return {"first_layer_row_l1_mean": rows.mean().item(), "first_layer_row_l1_max": rows.max().item(),
            "zero_fraction": n_zero / sum(l.weight.numel() for l in ls)}


# ------------------------------------------------------------------------- attacks
def correct(model, X, y):
    with torch.no_grad():
        return model(X).argmax(1) == y


def accuracy(model, X, y):
    return correct(model, X, y).float().mean().item()


def _input_grad(model, x, y):
    x = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return g


def fgsm_correct(model, X, y, eps, clip=True):
    """Per-image correctness under FGSM (Goodfellow et al. 2015): one signed-gradient step."""
    x_adv = X + eps * _input_grad(model, X, y).sign()
    return correct(model, x_adv.clamp(0, 1) if clip else x_adv, y)


def pgd_correct(model, X, y, eps, start, steps=PGD_STEPS, clip=True):
    """Per-image correctness under l_inf PGD (Madry et al. 2018), scored at the last iterate.
    `start` is uniform noise in [-1, 1] with the shape of X; it is scaled by eps for the random
    start, so the same noise can be shared by the models being compared."""
    project = (lambda z: z.clamp(0, 1)) if clip else (lambda z: z)
    delta = project(X + eps * start) - X
    alpha = 2.5 * eps / steps
    for _ in range(steps):
        g = _input_grad(model, X + delta, y)
        delta = (delta + alpha * g.sign()).clamp(-eps, eps)
        delta = project(X + delta) - X
    return correct(model, X + delta, y)


# ---------------------------------------------------------------------- statistics
def bootstrap_ci(correct_vec, n_boot=2000, seed=0):
    """Percentile 95% bootstrap interval for the mean of a 0/1 vector."""
    c = np.asarray(correct_vec, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = c[rng.integers(0, len(c), size=(n_boot, len(c)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
