"""Build the paper's tables and figures from saved results. Runs no experiments.

    python make_paper_assets.py --split val     # check everything on validation
    python make_paper_assets.py --split test    # final version, after the single test run

Writes paper/tables/*.tex, paper/figures/*.pdf and results/<split>_facts.txt (the numbers
quoted in the text). Needs results/<split>_summary.json and results/<split>_paired.json.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

import common as C
from analysis import GROUPS, members

WD_TEX = {0.0: "0", 1e-4: "$10^{-4}$", 1e-3: "$10^{-3}$", 1e-2: "$10^{-2}$"}
GROUP_TEX = {"lr": "Logistic regression"} | {f"mlp_wd{w:g}": f"MLP, $\\lambda = {WD_TEX[w].strip('$')}$" for w in C.WEIGHT_DECAYS}
GROUP_LABEL = {"lr": "Logistic reg."} | {f"mlp_wd{w:g}": f"MLP, wd {w:g}" for w in C.WEIGHT_DECAYS}
COLOR = {"lr": "#6b6b68", "mlp_wd0": "#86b6ef", "mlp_wd0.0001": "#3987e5",
         "mlp_wd0.001": "#1c5cab", "mlp_wd0.01": "#0d366b"}
MARKER = {"fp32": "o", "int8": "s", "int4": "^", "int4-row": "D"}
PRECISION_LABEL = {"fp32": "fp32", "int8": "int8", "int4": "int4 (per-tensor)", "int4-row": "int4 (per-row)"}
TABLE_EPS = [0.05, 0.1, 0.2]


def style_axes(ax):
    ax.grid(True, color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4af")
    ax.tick_params(length=2, color="#b5b4af")


def group_mean(summary, group, precision, key):
    return float(np.mean([summary["models"][m]["precisions"][precision][key] for m in members(group)]))


def group_sd(summary, group, precision, key):
    v = [summary["models"][m]["precisions"][precision][key] for m in members(group)]
    return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0


def pm(d):
    """Accuracy level as 'mean +/- half-width of the 95% interval', in percent."""
    return f"{100 * d['mean']:.1f} $\\pm$ {100 * (d['hi'] - d['lo']) / 2:.1f}"


def delta(d):
    """Paired difference in points with its 95% interval; bold if material, dagger if none."""
    s = f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]".replace("+", "$+$").replace("-", "$-$")
    return {"material": f"\\textbf{{{s}}}", "none": s + "$^{\\circ}$", "inconclusive": s}[d["verdict"]]


# --------------------------------------------------------------------------- tables
def comparison_table(summary, paired, val_summary, selected_wd):
    e = lambda x: summary["epsilons"].index(x)
    rows = []
    for g in GROUPS:
        L = paired["levels"][g]["fp32"]
        name = GROUP_TEX[g] + (r"$^{\star}$" if g == f"mlp_wd{selected_wd:g}" else "")
        cells = [name, pm(L["clean"]), pm(L["fgsm"][e(0.1)])] + [pm(L["pgd"][e(x)]) for x in TABLE_EPS]
        cells += [f"{group_mean(summary, g, 'fp32', 'spectral_bound'):.1f}",
                  f"{group_mean(val_summary, g, 'fp32', 'jacobian_lower_bound'):.1f}",
                  f"{group_mean(summary, g, 'fp32', 'linf_bound'):.0f}"]
        rows.append(" & ".join(cells) + r" \\")
        if g == "lr":
            rows.append(r"\addlinespace")
    return "\n".join([
        r"\begin{tabular}{lccccccccc}", r"\toprule",
        r" & & FGSM & \multicolumn{3}{c}{PGD accuracy (\%)} & \multicolumn{2}{c}{$\ell_2$ bound} & $\ell_\infty$ \\",
        r"\cmidrule(lr){4-6} \cmidrule(lr){7-8}",
        r"Model & Clean (\%) & $\epsilon{=}0.1$ & $\epsilon{=}0.05$ & $\epsilon{=}0.1$ & $\epsilon{=}0.2$ & upper & lower & bound \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def quantization_table(summary, paired):
    e = lambda x: summary["epsilons"].index(x)
    rel = lambda g, q, k: 100 * (group_mean(summary, g, q, k) / group_mean(summary, g, "fp32", k) - 1)
    rows = []
    for g in GROUPS:
        for j, q in enumerate(["int4", "int4-row"]):
            P = paired["paired"][g][q]
            cells = [GROUP_TEX[g] if j == 0 else "", "per-tensor" if q == "int4" else "per-row",
                     delta(P["clean"]), delta(P["pgd"][e(0.05)]), delta(P["pgd"][e(0.1)]),
                     f"{rel(g, q, 'spectral_bound'):+.1f}".replace("+", "$+$").replace("-", "$-$"),
                     f"{rel(g, q, 'first_layer_row_l1_mean'):+.0f}".replace("+", "$+$").replace("-", "$-$"),
                     f"{100 * group_mean(summary, g, q, 'zero_fraction'):.0f}"]
            rows.append(" & ".join(cells) + r" \\")
        if g != GROUPS[-1]:
            rows.append(r"\addlinespace")
    return "\n".join([
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{\texttt{int4} minus \texttt{fp32} accuracy (points) [95\% interval]} & \multicolumn{2}{c}{Change (\%)} & Zero \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-7}",
        r"Model & Scale & Clean & PGD, $\epsilon{=}0.05$ & PGD, $\epsilon{=}0.1$ & $\ell_2$ bd. & row $\ell_1$ & wts (\%) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def check_table(summary):
    lr = summary["models"]["lr"]["precisions"]["fp32"]
    rows = []
    for x in [0.025, 0.05, 0.1]:
        i = summary["epsilons"].index(x)
        rows.append(" & ".join([f"{x:g}"] + [f"{100 * lr[k][i]:.1f}" for k in (
            "certified_acc", "pgd_noclip_acc", "fgsm_noclip_acc", "pgd_acc", "fgsm_acc")]) + r" \\")
    return "\n".join([
        r"\begin{tabular}{cccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Without the $[0,1]$ clip} & \multicolumn{2}{c}{With the clip} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-6}",
        r"$\epsilon$ & Exact & PGD & FGSM & PGD & FGSM \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}"])


# -------------------------------------------------------------------------- figures
def key_figure(summary, paired, out):
    """PGD accuracy at eps = 0.1 against two Lipschitz bounds, one point per group x precision."""
    plt.rcParams.update({"font.size": 8})
    i = summary["epsilons"].index(0.1)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5), dpi=150, sharey=True)
    panels = [("spectral_bound", "$\\ell_2$ upper bound (product of spectral norms)", [4, 7, 10, 20, 30]),
              ("linf_bound", "$\\ell_\\infty$ upper bound (product of max row $\\ell_1$ norms)", [100, 250, 500, 1000, 2500])]
    for ax, (key, xlabel, ticks) in zip(axes, panels):
        for g in GROUPS:
            for q in C.PRECISIONS:
                L = paired["levels"][g][q]["pgd"][i]
                x, xs = group_mean(summary, g, q, key), group_sd(summary, g, q, key)
                hollow = q == "fp32"
                ax.errorbar(x, 100 * L["mean"], xerr=xs,
                            yerr=[[100 * (L["mean"] - L["lo"])], [100 * (L["hi"] - L["mean"])]],
                            fmt=MARKER[q], ms=9 if hollow else 5, color=COLOR[g], ecolor=COLOR[g],
                            mfc="none" if hollow else COLOR[g], mec=COLOR[g] if hollow else "white",
                            mew=1.3 if hollow else 0.7, elinewidth=0.8, zorder=2 if hollow else 3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(xlabel, fontsize=7)
        style_axes(ax)
    axes[0].set_ylabel("PGD accuracy at ε = 0.1 (%)")
    axes[0].set_ylim(0, 70)
    groups = [Line2D([], [], ls="", marker="o", ms=5, color=COLOR[g], label=GROUP_LABEL[g]) for g in GROUPS]
    precisions = [Line2D([], [], ls="", marker=MARKER[q], color="#3a3a38", label=PRECISION_LABEL[q],
                         ms=8 if q == "fp32" else 5, mfc="none" if q == "fp32" else "#3a3a38")
                  for q in C.PRECISIONS]
    kw = dict(fontsize=6.5, frameon=False, loc="lower center", columnspacing=1.2, handletextpad=0.3)
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=groups, ncol=5, bbox_to_anchor=(0.5, -0.06), **kw)
    fig.legend(handles=precisions, ncol=4, bbox_to_anchor=(0.5, -0.13), **kw)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def epsilon_figure(summary, paired, out):
    """Left: PGD accuracy against attack size (fp32). Right: int4 minus fp32, paired, with intervals."""
    plt.rcParams.update({"font.size": 8})
    eps = np.array(summary["epsilons"])
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), dpi=150)
    ax = axes[0]
    for g in GROUPS:
        L = paired["levels"][g]["fp32"]["pgd"]
        clean = paired["levels"][g]["fp32"]["clean"]
        x = np.concatenate([[0.0], eps])
        mean = 100 * np.array([clean["mean"]] + [d["mean"] for d in L])
        lo = 100 * np.array([clean["lo"]] + [d["lo"] for d in L])
        hi = 100 * np.array([clean["hi"]] + [d["hi"] for d in L])
        ax.fill_between(x, lo, hi, color=COLOR[g], alpha=0.18, lw=0)
        ax.plot(x, mean, color=COLOR[g], lw=1.5, marker="o", ms=2.5, label=GROUP_LABEL[g])
    ax.set_xlabel("Attack size ε (pixel units)")
    ax.set_ylabel("PGD accuracy, fp32 (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right", handlelength=1.5)
    style_axes(ax)

    ax = axes[1]
    ax.axhspan(-1, 1, color="#e4e3df", alpha=0.7, lw=0, zorder=0)
    ax.axhline(0, color="#b5b4af", lw=0.8, zorder=1)
    for g in GROUPS:
        P = paired["paired"][g]["int4"]["pgd"]
        ax.fill_between(eps, [100 * d["lo"] for d in P], [100 * d["hi"] for d in P],
                        color=COLOR[g], alpha=0.18, lw=0)
        ax.plot(eps, [100 * d["diff"] for d in P], color=COLOR[g], lw=1.5, marker="o", ms=2.5)
    ax.set_xlabel("Attack size ε (pixel units)")
    ax.set_ylabel("int4 − fp32 PGD accuracy (points)")
    lo_y = ax.get_ylim()[0]
    ax.text(0.2, -1.25, "shaded band: ±1 point margin", fontsize=6, color="#6b6b68", ha="right", va="top")
    style_axes(ax)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- facts
def facts(summary, paired, val_summary, selection, cv):
    """Plain-text dump of every number the paper's text quotes."""
    eps = summary["epsilons"]
    e = eps.index
    out = [f"split: {summary['split']}  n = {summary['n']}"]
    f = lambda d: f"{100 * d['mean']:.2f} [{100 * d['lo']:.2f}, {100 * d['hi']:.2f}]" + (f" sd {100 * d['sd']:.2f}" if d.get("sd") is not None else "")
    fd = lambda d: f"{100 * d['diff']:+.2f} [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}] {d['verdict']}"
    out.append("\nCV (mean over repeats of mean fold accuracy; mean fold SE):")
    for j, c in enumerate(cv["C_grid"]):
        out.append(f"  C={c:g}: {100 * np.mean([r['cv_mean'][j] for r in cv['repeats']]):.2f}  se {100 * np.mean([r['cv_se'][j] for r in cv['repeats']]):.2f}")
    out.append(f"  chosen C = {cv['chosen_C']:g}; per-repeat choices {[r['best_C'] for r in cv['repeats']]}")
    out.append("\nselection (validation): " + json.dumps(selection["candidates"]) + f" -> {selection['selected_weight_decay']:g}")
    out.append("\nLEVELS, fp32: clean | fgsm 0.05 0.1 0.2 | pgd 0.05 0.1 0.2")
    for g in GROUPS:
        L = paired["levels"][g]["fp32"]
        out.append(f"  {g}: {f(L['clean'])} | " + " ; ".join(f(L['fgsm'][e(x)]) for x in TABLE_EPS) + " | " + " ; ".join(f(L['pgd'][e(x)]) for x in TABLE_EPS))
    out.append("\nBOUNDS mean (sd): spectral | jacobian lower (val) | linf | first-layer row l1 mean | zero frac | median certified radius")
    for g in GROUPS:
        for q in C.PRECISIONS:
            ks = ["spectral_bound", "linf_bound", "first_layer_row_l1_mean", "zero_fraction", "median_certified_radius"]
            vals = [f"{group_mean(summary, g, q, k):.4g} ({group_sd(summary, g, q, k):.2g})" for k in ks]
            vals.insert(1, f"{group_mean(val_summary, g, q, 'jacobian_lower_bound'):.4g}")
            out.append(f"  {g} {q}: " + " | ".join(vals))
    out.append("\nPAIRED quantized - fp32: clean | fgsm 0.05 0.1 0.2 | pgd 0.05 0.1 0.2")
    for g in GROUPS:
        for q in ["int8", "int4", "int4-row"]:
            P = paired["paired"][g][q]
            out.append(f"  {g} {q}: {fd(P['clean'])} | " + " ; ".join(fd(P['fgsm'][e(x)]) for x in TABLE_EPS) + " | " + " ; ".join(fd(P['pgd'][e(x)]) for x in TABLE_EPS))
            out.append(f"      per-seed pgd@0.1: {[round(100 * v, 2) for v in P['pgd'][e(0.1)]['per_seed']]}")
    worst8 = max(abs(d["diff"]) for g in GROUPS for m in ("fgsm", "pgd") for d in paired["paired"][g]["int8"][m])
    v8 = {d["verdict"] for g in GROUPS for m in ("fgsm", "pgd") for d in paired["paired"][g]["int8"][m]} | {paired["paired"][g]["int8"]["clean"]["verdict"] for g in GROUPS}
    out.append(f"\nint8: largest |diff| over groups/attacks/eps = {100 * worst8:.2f} points; verdicts {v8}")
    n, viol = 0, []
    for mid, m in summary["models"].items():
        for q, en in m["precisions"].items():
            for i, x in enumerate(eps):
                n += 1
                if en["pgd_acc"][i] > en["fgsm_acc"][i] + 1e-9:
                    viol.append((mid, q, x, round((en["pgd_acc"][i] - en["fgsm_acc"][i]) * summary["n"])))
    out.append(f"\nPGD <= FGSM: {n - len(viol)} of {n} cases; exceptions (model, precision, eps, images): {viol}")
    out.append("\nLR check: eps: exact | pgd noclip | fgsm noclip | pgd | fgsm")
    for q in ("fp32", "int4"):
        lr = summary["models"]["lr"]["precisions"][q]
        for i, x in enumerate(eps):
            out.append(f"  {q} {x:g}: " + " | ".join(f"{100 * lr[k][i]:.2f}" for k in ("certified_acc", "pgd_noclip_acc", "fgsm_noclip_acc", "pgd_acc", "fgsm_acc")))
        out.append(f"  {q}: max (pgd noclip - exact) = {100 * max(np.array(lr['pgd_noclip_acc']) - np.array(lr['certified_acc'])):.2f}, min = {100 * min(np.array(lr['pgd_noclip_acc']) - np.array(lr['certified_acc'])):.2f}; max (fgsm noclip - exact) = {100 * max(np.array(lr['fgsm_noclip_acc']) - np.array(lr['certified_acc'])):.2f}")
        out.append(f"  {q} exact paired vs fp32: " + (" ; ".join(fd(paired['paired']['lr'][q]['cert'][e(x)]) for x in [0.025, 0.05, 0.1]) if q != "fp32" else "-"))
    out.append("\nCertified accuracy at eps 0.025 (fp32 | int4):")
    for g in GROUPS:
        out.append(f"  {g}: {f(paired['levels'][g]['fp32']['cert'][0])} | {f(paired['levels'][g]['int4']['cert'][0])}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    summary = json.load(open(f"results/{args.split}_summary.json"))
    paired = json.load(open(f"results/{args.split}_paired.json"))
    val_summary = json.load(open("results/val_summary.json"))
    selection = json.load(open("results/selection.json"))
    cv = json.load(open("results/cv.json"))
    os.makedirs("paper/tables", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    tables = {"comparison": comparison_table(summary, paired, val_summary, selection["selected_weight_decay"]),
              "quantization": quantization_table(summary, paired), "lr_check": check_table(summary)}
    for name, tex in tables.items():
        with open(f"paper/tables/{name}.tex", "w") as fh:
            fh.write(tex + "\n")
    key_figure(summary, paired, "paper/figures/key_figure.pdf")
    epsilon_figure(summary, paired, "paper/figures/epsilon.pdf")
    with open(f"results/{args.split}_facts.txt", "w") as fh:
        fh.write(facts(summary, paired, val_summary, selection, cv))
    print(f"wrote tables, figures and results/{args.split}_facts.txt from the {args.split} split")


if __name__ == "__main__":
    main()
