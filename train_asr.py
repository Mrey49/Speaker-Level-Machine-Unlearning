"""Fine-tune HuBERT-base + CTC. mode=original: Dr+Df train; mode=gold: Dr train only."""
import argparse
import json
import os
import sys
import time

import torch
from transformers import get_linear_schedule_with_warmup

from common import *


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["original", "gold"], required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after N steps")
    ap.add_argument("--stop_after_epoch", type=int, default=0, help="debug: exit after N epochs (tests resume)")
    a = ap.parse_args()
    seed_all(a.seed)
    device = get_device()
    U = load_splits()["utts"]
    items = U["retain_train"] + (U["forget_train"] if a.mode == "original" else [])
    out_dir = P("runs", a.mode)
    os.makedirs(out_dir, exist_ok=True)

    model = build_model().to(device)
    model.freeze_feature_encoder()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=0.01)
    loader = make_loader(items, None, a.bs, True, drop_last=True, num_workers=a.workers)
    total = a.epochs * len(loader)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    scaler = make_scaler(device)
    start_ep, state_path = 0, os.path.join(out_dir, "state.pt")
    if os.path.exists(state_path):  # resume after a crash / session timeout
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        start_ep = st["epoch"]
        print(f"[{a.mode}] resuming from epoch {start_ep}", flush=True)

    step, t0 = 0, time.time()
    for ep in range(start_ep, a.epochs):
        model.train()
        run = 0.0
        for i, b in enumerate(loader):
            out, fl = run_encoder(model, b, device)
            loss = ctc_loss_fn(out.logits, fl, b["text"])
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item()
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        print(f"[{a.mode}] epoch {ep + 1}/{a.epochs} ctc={run / max(1, i + 1):.3f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)  # atomic: a kill mid-save cannot corrupt it
        if a.stop_after_epoch and ep + 1 >= a.stop_after_epoch:
            print("debug stop (resume test)")
            sys.exit(0)
        if a.max_steps and step >= a.max_steps:
            break

    model.save_pretrained(out_dir)
    os.remove(state_path)  # training finished: drop the large resume file
    res = {k: evaluate_wer(model, U[k], device, num_workers=a.workers)
           for k in ["retain_test", "forget_test", "test"]}
    print(f"[{a.mode}] WER", res)
    json.dump(res, open(os.path.join(out_dir, "wer.json"), "w"))


if __name__ == "__main__":
    main()