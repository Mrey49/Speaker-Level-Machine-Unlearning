"""Train the auxiliary speaker head on layer-6 pooled features of the Original model (encoder frozen)."""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="default: runs/original")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--emb", type=int, default=256)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seed_all(a.seed)
    device = get_device()
    sp = load_splits()
    U = sp["utts"]
    spk2id = {s: i for i, s in enumerate(sorted(sp["retain_spk"] + sp["forget_spk"]))}
    model = build_model(a.model or P("runs", "original")).to(device)

    tr = U["retain_train"] + U["forget_train"]
    te = U["retain_test"] + U["forget_test"]
    Xtr = torch.from_numpy(extract_pooled(model, tr, device, num_workers=a.workers)[:, 0])
    Xte = torch.from_numpy(extract_pooled(model, te, device, num_workers=a.workers)[:, 0])
    ytr = torch.tensor([spk2id[i["spk"]] for i in tr])
    yte = torch.tensor([spk2id[i["spk"]] for i in te])

    head = SpeakerHead(Xtr.size(1), a.emb, len(spk2id)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    for ep in range(a.epochs):
        head.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), a.bs):
            idx = perm[i: i + a.bs]
            loss = F.cross_entropy(head(Xtr[idx].to(device))[1], ytr[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            acc = (head(Xte.to(device))[1].argmax(-1).cpu() == yte).float().mean().item()
        print(f"[head] epoch {ep + 1}/{a.epochs} loss={loss.item():.3f} held-out utt acc={acc:.3f}", flush=True)

    os.makedirs(P("runs"), exist_ok=True)
    torch.save({"state": head.state_dict(), "spk2id": spk2id, "in_dim": Xtr.size(1),
                "emb": a.emb, "n_spk": len(spk2id)}, P("runs", "head.pt"))


if __name__ == "__main__":
    main()