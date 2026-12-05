# Does quantization make a network easier to fool?

ESE 5420 final project. Post-training weight quantization (int8, int4) of a two-layer MLP on MNIST, measured by Lipschitz bounds and by accuracy under FGSM and PGD, with multinomial logistic regression as the course baseline. The paper is `final_paper/paper.pdf`, and the five-minute video is at https://www.youtube.com/watch?v=MZgaLeow3zs.

## Setup

Python 3.12 and the pinned packages in `requirements.txt`:

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

MNIST is downloaded into `data/` by torchvision on first use.

## Pipeline

Run from the repository root, in this order. Every seed is fixed in `common.py`.

| Step | Command | Writes |
|---|---|---|
| 1 | `python mlp.py` | 20 MLPs (4 weight decays x 5 seeds) in `results/models/` |
| 2 | `python baseline.py` | logistic regression, tuned by 5-fold CV; `results/cv.json` |
| 3 | `python evaluate.py --split val` | `results/val_summary.json`, `results/val_correct.npz` |
| 4 | `python analysis.py --split val` | `results/val_paired.json` |
| 5 | `python select_model.py` | `results/selection.json` (weight decay, margin, attack settings frozen) |
| 6 | `python evaluate.py --split test` | `results/test_summary.json`, `results/test_correct.npz` |
| 7 | `python analysis.py --split test` | `results/test_paired.json` |
| 8 | `python make_paper_assets.py --split test` | `final_paper/tables/`, `final_paper/figures/`, `results/test_facts.txt` |
| 9 | `cd final_paper && latexmk -pdf paper.tex` | `final_paper/paper.pdf` |

Steps 4, 7 and 8 read saved per-image outcomes only. They load no images and can be repeated freely.

## The test set was scored once

Step 6 was run a single time, on 2026-11-25, after step 5 had frozen every choice. `evaluate.py` refuses to score the test set if `results/test_summary.json` exists, and that file is committed, so a clone of this repository cannot score it again by accident. Do not delete it to get past the check.

## Reproducing the results without touching the test set

This reruns everything up to the test step into a separate folder and compares it with the committed results:

```
export RESULTS_DIR=rerun
python mlp.py
python baseline.py
python evaluate.py --split val
python analysis.py --split val
python select_model.py
python control.py && python analysis.py --split val
unset RESULTS_DIR
python verify_rerun.py rerun
```

`verify_rerun.py` reports, file by file, the largest difference between `rerun/` and `results/`. On the machine used for the paper (Apple silicon, CPU, 8 threads) the trained weights and every per-image validation outcome are bit-identical. It takes about 20 minutes. Different hardware or library versions can change floating-point results slightly.

The tables and figures can then be regenerated from the committed test outcomes with steps 7 to 9, which completes the check for everything except the single test-scoring run.

## Exploratory control

`python control.py` separates the two things int4 rounding does: zeroing small weights (prune-only) and moving the rest onto a coarse grid (round-only). It was added after the test results had been seen, so it runs on the validation split only and the paper labels it exploratory. Its statistics are written by `python analysis.py --split val` to `results/val_control.json`.

## Files

| File | Purpose |
|---|---|
| `common.py` | data split, models, quantization, bounds, attacks |
| `baseline.py`, `mlp.py` | training |
| `evaluate.py` | clean, FGSM, PGD and certified outcomes for every model and precision |
| `select_model.py` | the selection rule and the one-point margin, fixed before the test run |
| `analysis.py` | bootstrap intervals and paired comparisons |
| `control.py` | exploratory prune-only / round-only control (validation) |
| `make_paper_assets.py` | tables, figures and the numbers quoted in the text |
| `verify_rerun.py` | compares a rerun with the committed results |
| `video/make_slides.py` | builds `video/slides.html`, the click-through visual aid for the talk, from the saved results (open it in a browser; arrow keys advance) |
| `paper/` | the earlier paper draft (`draft.pdf`) as committed on 27 November; the scripts no longer write here |
| `make_figure.py`, `baseline.txt`, `baseline.png`, `results/baseline.json`, `results/mlp.json` | the 9 November baseline checkpoint, kept as submitted |
