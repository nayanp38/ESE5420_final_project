"""Build the paper's tables and figures from saved results. Runs no experiments.

    python make_paper_assets.py --split val     # check everything on validation
    python make_paper_assets.py --split test    # final version, after the single test run

Writes final_paper/tables/*.tex, final_paper/figures/*.pdf and results/<split>_facts.txt (the numbers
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
GROUP_LABEL = {"lr": "Logistic regression"} | {f"mlp_wd{w:g}": f"MLP, λ = {WD_TEX[w]}" for w in C.WEIGHT_DECAYS}
INK = "#3a3a38"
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
    return "\n".join([
        r"\begin{tabular}{llcccccc}", r"\toprule",
        r" & & \multicolumn{3}{c}{\texttt{int4} minus \texttt{fp32} accuracy (points) [95\% interval]} & \multicolumn{2}{c}{Change (\%)} & Zero \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-7}",
        r"Model & Scale & Clean & PGD, $\epsilon{=}0.05$ & PGD, $\epsilon{=}0.1$ & $\ell_2$ bd. & row $\ell_1$ & wts (\%) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


def check_table(summary, paired):
    """Attack check on logistic regression; each accuracy with half the width of its 95% interval."""
    ck = paired["extra"]["lr_check"]["fp32"]
    rows = []
    for x in [0.025, 0.05, 0.1]:
        i = summary["epsilons"].index(x)
        rows.append(" & ".join([f"{x:g}"] + [pm(ck[k][i]) for k in (
            "certified_acc", "pgd_noclip_acc", "fgsm_noclip_acc", "pgd_acc", "fgsm_acc")]) + r" \\")
    return "\n".join([
        r"\begin{tabular}{cccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{Without the $[0,1]$ clip} & \multicolumn{2}{c}{With the clip} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-6}",
        r"$\epsilon$ & Worst case (exact) & PGD & FGSM & PGD & FGSM \\", r"\midrule", *rows,
        r"\bottomrule", r"\end{tabular}"])


def delta_pm(d):
    """Paired difference in points as 'diff +/- half-width'; bold if material, circle if absent."""
    s = f"{100 * d['diff']:+.1f}".replace("+", "$+$").replace("-", "$-$") + f" $\\pm$ {100 * (d['hi'] - d['lo']) / 2:.1f}"
    return {"material": f"\\textbf{{{s}}}", "none": s + "$^{\\circ}$", "inconclusive": s}[d["verdict"]]


def control_table(control):
    """Exploratory control (validation): prune-only, round-only and full int4 against fp32, PGD at 0.1."""
    i = control["epsilons"].index(0.1)
    rows = []
    for g in GROUPS:
        P = control["paired"][g]
        rows.append(" & ".join([GROUP_TEX[g]] + [delta_pm(P[v]["pgd"][i]) for v in (
            "prune", "round", "int4", "prune-row", "round-row", "int4-row")]) + r" \\")
        if g == "lr":
            rows.append(r"\addlinespace")
    return "\n".join([
        r"\begin{tabular}{lcccccc}", r"\toprule",
        r" & \multicolumn{3}{c}{One scale per matrix (per-tensor)} & \multicolumn{3}{c}{One scale per row (per-row)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Model & zero only & round only & both (\texttt{int4}) & zero only & round only & both (\texttt{int4}) \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"])


# -------------------------------------------------------------------------- figures
KEY_PRECISIONS = ["fp32", "int4", "int4-row"]      # int8 coincides with fp32 and is left out
# Offsets (points) and alignment of the direct group labels, per panel.
KEY_LABELS = {"spectral_bound": {"lr": (9, 0, "left"), "mlp_wd0": (0, -13, "center"), "mlp_wd0.0001": (-9, -2, "right"),
                                 "mlp_wd0.001": (9, -2, "left"), "mlp_wd0.01": (9, 0, "left")},
              "linf_bound": {"lr": (9, 0, "left"), "mlp_wd0": (0, -13, "center"), "mlp_wd0.0001": (-4, 13, "center"),
                             "mlp_wd0.001": (9, -2, "left"), "mlp_wd0.01": (9, -2, "left")}}


def key_figure(summary, paired, out):
    """PGD accuracy at eps = 0.1 against two Lipschitz bounds, one point per group x precision."""
    plt.rcParams.update({"font.size": 8})
    i = summary["epsilons"].index(0.1)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.62), dpi=150, sharey=True)
    panels = [("spectral_bound", "$\\ell_2$ upper bound (log scale)", [4, 7, 10, 20, 30]),
              ("linf_bound", "$\\ell_\\infty$ upper bound (log scale)", [100, 250, 500, 1000, 2500])]
    for ax, (key, xlabel, ticks) in zip(axes, panels):
        for g in GROUPS:
            pts = {}
            for q in KEY_PRECISIONS:
                L = paired["levels"][g][q]["pgd"][i]
                pts[q] = (group_mean(summary, g, q, key), 100 * L["mean"])
                ring = q == "fp32"
                ax.errorbar(pts[q][0], pts[q][1], xerr=group_sd(summary, g, q, key),
                            yerr=[[100 * (L["mean"] - L["lo"])], [100 * (L["hi"] - L["mean"])]],
                            fmt=MARKER[q], ms=8.5 if ring else 5, color=COLOR[g], ecolor=COLOR[g],
                            mfc="none" if ring else COLOR[g], mec=COLOR[g] if ring else "white",
                            mew=1.3 if ring else 0.6, elinewidth=0.7, zorder=2 if ring else 3)
            ax.plot(*zip(pts["fp32"], pts["int4"]), color=COLOR[g], lw=0.8, zorder=1)
            dx, dy, ha = KEY_LABELS[key][g]
            ax.annotate(GROUP_LABEL[g].replace("MLP, ", ""), pts["fp32"], xytext=(dx, dy), textcoords="offset points",
                        ha=ha, va="center", fontsize=6.5, color=INK)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(xlabel)
        style_axes(ax)
    axes[0].set_xlim(3.3, 40)
    axes[1].set_xlim(85, 3400)
    axes[0].set_ylabel("PGD accuracy\nat ε = 0.1 (%)", linespacing=1.0)
    axes[0].set_ylim(0, 70)
    handles = [Line2D([], [], ls="", marker=MARKER[q], color=INK, label=PRECISION_LABEL[q],
                      ms=8 if q == "fp32" else 5, mfc="none" if q == "fp32" else INK)
               for q in KEY_PRECISIONS]
    fig.tight_layout(w_pad=1.0)
    fig.legend(handles=handles, ncol=3, bbox_to_anchor=(0.5, -0.09), fontsize=6.5, frameon=False,
               loc="lower center", columnspacing=1.6, handletextpad=0.3)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def epsilon_figure(summary, paired, out):
    """Left: PGD accuracy against attack size (fp32). Middle, right: int4 minus fp32, paired, for
    the two scale choices, with intervals and the one-point margin."""
    plt.rcParams.update({"font.size": 8})
    eps = np.array(summary["epsilons"])
    fig = plt.figure(figsize=(5.5, 1.58), dpi=150)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.02, 1, 1])
    ax = fig.add_subplot(gs[0])
    for g in GROUPS:
        L = paired["levels"][g]["fp32"]["pgd"]
        clean = paired["levels"][g]["fp32"]["clean"]
        x = np.concatenate([[0.0], eps])
        mean = 100 * np.array([clean["mean"]] + [d["mean"] for d in L])
        lo = 100 * np.array([clean["lo"]] + [d["lo"] for d in L])
        hi = 100 * np.array([clean["hi"]] + [d["hi"] for d in L])
        ax.fill_between(x, lo, hi, color=COLOR[g], alpha=0.18, lw=0)
        ax.plot(x, mean, color=COLOR[g], lw=1.5, marker="o", ms=2.5, label=GROUP_LABEL[g])
    ax.set_xlabel("ε (pixel intensity)")
    ax.set_ylabel("PGD accuracy,\nfp32 (%)", fontsize=7.5, linespacing=1.0)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 0.1, 0.2], ["0", "0.1", "0.2"])
    ax.set_xticks([0.05, 0.15], minor=True)
    handles, labels = ax.get_legend_handles_labels()
    style_axes(ax)

    first = None
    for j, (q, title) in enumerate([("int4", "per-tensor int4 − fp32"), ("int4-row", "per-row int4 − fp32")]):
        ax = fig.add_subplot(gs[j + 2], sharey=first)
        first = first or ax
        ax.axhspan(-1, 1, color="#e4e3df", alpha=0.7, lw=0, zorder=0)
        ax.axhline(0, color="#b5b4af", lw=0.8, zorder=1)
        for g in GROUPS:
            P = paired["paired"][g][q]["pgd"]
            ax.fill_between(eps, [100 * d["lo"] for d in P], [100 * d["hi"] for d in P],
                            color=COLOR[g], alpha=0.18, lw=0)
            ax.plot(eps, [100 * d["diff"] for d in P], color=COLOR[g], lw=1.5, marker="o", ms=2.5)
        ax.set_title(title, fontsize=7, color=INK, pad=3)
        ax.set_xlabel("ε (pixel intensity)")
        ax.set_xticks([0.05, 0.1, 0.15, 0.2], ["0.05", "0.1", "0.15", "0.2"])
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_ylim(-4, 7.5)
        if j == 0:
            ax.set_ylabel("Change in PGD\naccuracy (points)", fontsize=7.5, linespacing=1.0)
        else:
            ax.tick_params(labelleft=False)
            ax.text(0.2, 6.9, "grey band: ±1 point margin", fontsize=5.8, color="#6b6b68", ha="right", va="top")
        style_axes(ax)
    fig.tight_layout(w_pad=0.5)
    fig.legend(handles, labels, ncol=5, bbox_to_anchor=(0.5, -0.08), fontsize=6.5, frameon=False,
               loc="lower center", columnspacing=1.4, handlelength=1.4, handletextpad=0.4)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- facts
def facts(summary, paired, val_summary, selection, cv, control=None):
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
    x = paired["extra"]
    fg = lambda d: f"{100 * d['diff']:+.2f} [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]" + (" exceeds" if d["exceeds"] else " TIE")
    out.append(f"\nGAPS between groups (images resampled jointly, seeds independently); selected = {x['selected']}")
    out.append("  selected MLP - LR: " + " ; ".join(f"{k} {fg(v)}" for k, v in x["selected_minus_lr"].items()))
    for q, v in x["wd0.01_minus_wd0"].items():
        out.append(f"  wd 1e-2 - wd 0, {q}: pgd@0.1 {fg(v['pgd@0.1'])} ; clean {fg(v['clean'])}")
    out.append("  wd 1e-2 - wd 1e-3 (fp32): " + " ; ".join(f"{k} {fg(v)}" for k, v in x["wd0.01_minus_wd0.001"].items()))
    out.append("  FGSM - PGD accuracy at 0.1 (fp32, paired): " + " ; ".join(f"{g} {fd(v)}" for g, v in x["fgsm_minus_pgd@0.1"].items()))
    out.append("\nPGD at eps 0.025, fp32: " + " ; ".join(f"{g} {f(paired['levels'][g]['fp32']['pgd'][0])}" for g in GROUPS))
    out.append("\nPAIRED per-tensor and per-row int4 - fp32, PGD and FGSM at every eps:")
    for g in GROUPS:
        for q in ["int4", "int4-row"]:
            for m in ("pgd", "fgsm"):
                out.append(f"  {g} {q} {m}: " + " ; ".join(f"{xx:g}: {fd(d)}" for xx, d in zip(eps, paired["paired"][g][q][m])))
    if control is not None:
        out.append("\nEXPLORATORY CONTROL (validation split only; run after the test results were seen)")
        out.append("variant - fp32, PGD: clean | eps 0.05 | 0.075 | 0.1 | 0.125 ; then row-l1 change %, zero %, linf-bound change %")
        ce = control["epsilons"].index
        W = control["weights"]
        for g in GROUPS:
            for v in control["variants"]:
                P = control["paired"][g][v]
                rel = lambda k: 100 * (np.mean([W[m][v][k] for m in members(g)]) / np.mean([W[m]["fp32"][k] for m in members(g)]) - 1)
                zero = 100 * np.mean([W[m][v]["zero_fraction"] for m in members(g)])
                out.append(f"  {g} {v}: {fd(P['clean'])} | " + " | ".join(fd(P['pgd'][ce(xx)]) for xx in (0.05, 0.075, 0.1, 0.125))
                           + f" ; l1 {rel('first_layer_row_l1_mean'):+.1f}%, zero {zero:.0f}%, linf {rel('linf_bound'):+.1f}%")
                out.append(f"      per-seed pgd@0.1: {[round(100 * s_, 2) for s_ in P['pgd'][ce(0.1)]['per_seed']]}"
                           f" ; per-seed zero %: {[round(100 * W[m][v]['zero_fraction']) for m in members(g)]}")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    args = ap.parse_args()
    summary = json.load(open(f"{C.RESULTS_DIR}/{args.split}_summary.json"))
    paired = json.load(open(f"{C.RESULTS_DIR}/{args.split}_paired.json"))
    val_summary = json.load(open(f"{C.RESULTS_DIR}/val_summary.json"))
    selection = json.load(open(f"{C.RESULTS_DIR}/selection.json"))
    cv = json.load(open(f"{C.RESULTS_DIR}/cv.json"))
    ctrl_path = f"{C.RESULTS_DIR}/val_control.json"
    control = json.load(open(ctrl_path)) if os.path.exists(ctrl_path) else None
    os.makedirs("final_paper/tables", exist_ok=True)
    os.makedirs("final_paper/figures", exist_ok=True)
    tables = {"comparison": comparison_table(summary, paired, val_summary, selection["selected_weight_decay"]),
              "quantization": quantization_table(summary, paired), "lr_check": check_table(summary, paired)}
    if control is not None:
        tables["control"] = control_table(control)
    for name, tex in tables.items():
        with open(f"final_paper/tables/{name}.tex", "w") as fh:
            fh.write(tex + "\n")
    key_figure(summary, paired, "final_paper/figures/key_figure.pdf")
    epsilon_figure(summary, paired, "final_paper/figures/epsilon.pdf")
    with open(f"{C.RESULTS_DIR}/{args.split}_facts.txt", "w") as fh:
        fh.write(facts(summary, paired, val_summary, selection, cv, control))
    print(f"wrote tables, figures and {C.RESULTS_DIR}/{args.split}_facts.txt from the {args.split} split")


if __name__ == "__main__":
    main()
