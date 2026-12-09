"""Evaluate a model: WER on Dr_test / Df_test / Dt and layer-wise representation-level MIA.

MIA protocol (paper Sec. 4.2 is brief, this is my reading of it):
  * attacker = StandardScaler + logistic regression on mean-pooled encoder features of ONE layer
  * train: members = utterances from Dr_train U Df_train (label 1), non-members = half of the
    unseen test-speaker utterances Dt (label 0)
  * eval (balanced): Df_test vs the other half of Dt  -> 'mia_forget'  (should drop to ~Gold)
                     Dr_test vs the other half of Dt  -> 'mia_retain'  (should stay ~Gold)
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import *


def balanced_acc(clf, sc, pos, neg, rng):
    m = min(len(pos), len(neg))
    if m == 0:
        return float("nan")
    pos = pos[rng.permutation(len(pos))[:m]]
    neg = neg[rng.permutation(len(neg))[:m]]
    X = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(m), np.zeros(m)])
    return float((clf.predict(sc.transform(X)) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--mia_n", type=int, default=1000)
    ap.add_argument("--mia_split", choices=["utterance", "speaker"], default="utterance",
                    help="how the non-member test speakers are divided between attacker train/eval")
    ap.add_argument("--skip_wer", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    device = get_device()
    rng = np.random.RandomState(a.seed)
    sp = load_splits()
    U = sp["utts"]
    model = build_model(a.model).to(device).eval()
    res = {"name": a.name}

    if not a.skip_wer:
        res["wer"] = {k: evaluate_wer(model, U[k], device, num_workers=a.workers)
                      for k in ["retain_test", "forget_test", "test"]}
        print(a.name, "WER", res["wer"], flush=True)

    def sample(items, n):
        return [items[i] for i in rng.permutation(len(items))[:n]]

    if a.mia_split == "speaker":
        ts = sorted(sp["test_spk"])
        A = [x for x in U["test"] if x["spk"] in ts[: len(ts) // 2]]
        B = [x for x in U["test"] if x["spk"] in ts[len(ts) // 2:]]
    else:
        perm = rng.permutation(len(U["test"]))
        h = len(perm) // 2
        A = [U["test"][i] for i in perm[:h]]
        B = [U["test"][i] for i in perm[h:]]
    n = a.mia_n
    layers = tuple(range(model.config.num_hidden_layers + 1))
    feats = lambda items: extract_pooled(model, items, device, layers=layers, bs=1, num_workers=a.workers)
    X_mem = feats(sample(U["retain_train"] + U["forget_train"], n))
    X_nmA = feats(sample(A, n))
    X_df = feats(sample(U["forget_test"], n))
    X_dr = feats(sample(U["retain_test"], n))
    X_nmB = feats(sample(B, n))

    mia_f, mia_r = [], []
    for L in range(len(layers)):
        Xtr = np.concatenate([X_mem[:, L], X_nmA[:, L]])
        ytr = np.concatenate([np.ones(len(X_mem)), np.zeros(len(X_nmA))])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        mia_f.append(balanced_acc(clf, sc, X_df[:, L], X_nmB[:, L], rng))
        mia_r.append(balanced_acc(clf, sc, X_dr[:, L], X_nmB[:, L], rng))
    res["mia_forget"], res["mia_retain"] = mia_f, mia_r
    print(a.name, f"MIA@layer{LAYER}: forget={mia_f[LAYER]:.3f} retain={mia_r[LAYER]:.3f}", flush=True)

    os.makedirs(P("results"), exist_ok=True)
    json.dump(res, open(P("results", a.name + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main()