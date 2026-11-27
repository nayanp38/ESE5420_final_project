"""Comparison: train two-layer MLPs at each weight decay x seed and save them.

The training recipe is fixed in advance (not tuned): SGD, momentum 0.9, lr 0.05, batch 128,
15 epochs, coupled L2 weight decay on all parameters. Scoring is done by evaluate.py.
"""
import os

import torch
import torch.nn.functional as F

import common as C

EPOCHS, LR, BATCH = 15, 0.05, 128


def train(wd, seed, Xtr, ytr):
    torch.manual_seed(seed)
    model = C.MLP()
    opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=wd)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(Xtr), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def main():
    torch.set_num_threads(8)
    os.makedirs(C.MODEL_DIR, exist_ok=True)
    Xtr, ytr, Xv, yv = (torch.tensor(a) for a in C.load_train_val())
    for wd in C.WEIGHT_DECAYS:
        for seed in C.SEEDS:
            model = train(wd, seed, Xtr, ytr)
            torch.save(model.state_dict(), f"{C.MODEL_DIR}/{C.mlp_id(wd, seed)}.pt")
            print(f"wd {wd:g} seed {seed}: validation accuracy {C.accuracy(model, Xv, yv):.4f}", flush=True)


if __name__ == "__main__":
    main()
