"""Speaker-level unlearning on the Original model.

Total loss (paper Eq. 1-2):  L = CTC(Dr) + lam * (alpha * L_un(Dr) + beta * L_un(Df))
All objectives act on the speaker head outputs (embedding z / speaker logits) at encoder layer 6.
Methods: finetune, ga, random_label, bad_t, scrub, duck, said
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

from common import *

METHODS = ["finetune", "ga", "random_label", "bad_t", "scrub", "duck", "said"]


def kl(student_logits, teacher_probs):
    return F.kl_div(F.log_softmax(student_logits, -1), teacher_probs, reduction="batchmean")


@torch.no_grad()
def extract_z(model, head, items, device, bs=8, workers=0):
    pooled = torch.from_numpy(extract_pooled(model, items, device, bs=bs, num_workers=workers)[:, 0]).to(device)
    head.eval()
    return head(pooled)[0]


def cap_per_speaker(items, n):
    seen, out = {}, []
    for it in items:
        if seen.get(it["spk"], 0) < n:
            out.append(it)
            seen[it["spk"]] = seen.get(it["spk"], 0) + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.1, help="SAID temperature (unspecified in paper)")
    ap.add_argument("--margin", type=float, default=0.0, help="SAID margin m")
    ap.add_argument("--centroid_n", type=int, default=100, help="utts/speaker for DUCK/SAID retain centroids")
    ap.add_argument("--train_head", action="store_true", help="also update the speaker head (Fig. 1b shows it as trainable)")
    ap.add_argument("--train_ctc_head", action="store_true", help="also update the CTC head (Fig. 1b: frozen)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output name (default: method)")
    ap.add_argument("--stop_after_epoch", type=int, default=0, help="debug: exit after N epochs (tests resume)")
    a = ap.parse_args()
    seed_all(a.seed)
    device = get_device()
    sp = load_splits()
    U = sp["utts"]
    name = a.tag or a.method
    out_dir = P("runs", "unlearn", name)
    os.makedirs(out_dir, exist_ok=True)

    head, spk2id = load_head(P("runs", "head.pt"), device)
    n_spk = len(spk2id)
    retain_ids = torch.tensor([spk2id[s] for s in sp["retain_spk"]], device=device)
    orig_path = P("runs", "original")
    model = build_model(orig_path).to(device)
    model.freeze_feature_encoder()
    if not a.train_ctc_head:
        for p in model.lm_head.parameters():
            p.requires_grad = False

    # frozen copies of the original models (teachers)
    head_t = copy.deepcopy(head).eval()
    for p in head_t.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = a.train_head
    teacher, rand_head = None, None
    if a.method in ("bad_t", "scrub"):
        teacher = build_model(orig_path).to(device).eval()
        for p in teacher.parameters():
            p.requires_grad = False
    if a.method == "bad_t":  # incompetent teacher: randomly initialised speaker head
        rand_head = SpeakerHead(head.net[1].in_features, head.net[1].out_features, n_spk).to(device).eval()

    # ---- stage 1 for DUCK / SAID: speaker centroids from the *original* embedding space
    cent = None
    cluster_vec = {}
    if a.method in ("duck", "said"):
        items = cap_per_speaker(U["retain_train"] + U["forget_train"], a.centroid_n)
        z = F.normalize(extract_z(model, head, items, device, workers=a.workers), dim=-1)
        cent = torch.zeros(n_spk, z.size(1), device=device)
        for zi, it in zip(z, items):
            cent[spk2id[it["spk"]]] += zi
        cent = F.normalize(cent, dim=-1)
    if a.method == "said":
        # K-Means on forget-train embeddings (labels intentionally ignored, paper Sec. 3.4)
        zf = F.normalize(extract_z(model, head, U["forget_train"], device, workers=a.workers), dim=-1).cpu().numpy()
        km = KMeans(n_clusters=len(sp["forget_spk"]), n_init=10, random_state=a.seed).fit(zf)
        centers = torch.from_numpy(km.cluster_centers_).float().to(device)
        for it, c in zip(U["forget_train"], km.labels_):
            cluster_vec[it["id"]] = centers[c]
        spks = np.array([it["spk"] for it in U["forget_train"]])
        pur = sum(np.bincount(pd_for(spks, km.labels_, c)).max() for c in range(len(centers)) if (km.labels_ == c).any()) / len(spks)
        print(f"[said] K-Means purity w.r.t. true forget speakers: {pur:.3f}")

    # ---- losses ----------------------------------------------------------
    def unlearn_terms(zr, lr_, yr, zf, lf, yf, ids_f, tr_lg=None, tf_lg=None, rf_lg=None):
        zero = zr.new_zeros(())
        if a.method == "finetune":
            return zero, zero
        if a.method == "ga":
            return F.cross_entropy(lr_, yr), -F.cross_entropy(lf, yf)
        if a.method == "random_label":
            yrand = retain_ids[torch.randint(len(retain_ids), (len(yf),), device=device)]
            return F.cross_entropy(lr_, yr), F.cross_entropy(lf, yrand)
        if a.method == "bad_t":
            return kl(lr_, F.softmax(tr_lg, -1)), kl(lf, F.softmax(rf_lg, -1))
        if a.method == "scrub":
            return kl(lr_, F.softmax(tr_lg, -1)) + F.cross_entropy(lr_, yr), -kl(lf, F.softmax(tf_lg, -1))
        zr_n, zf_n = F.normalize(zr, dim=-1), F.normalize(zf, dim=-1)
        l_ret = (1 - (zr_n * cent[yr]).sum(-1)).mean()  # keep retain speakers on their centroid
        if a.method == "duck":
            sims = zf_n.detach() @ cent.T
            sims[torch.arange(len(yf)), yf] = -2  # nearest centroid of a *different* speaker
            tgt = cent[sims.argmax(-1)]
            return l_ret, (1 - (zf_n * tgt).sum(-1)).mean()
        if a.method == "said":
            c = torch.stack([cluster_vec[i] for i in ids_f])
            cos = (zf_n * F.normalize(c, dim=-1)).sum(-1)
            return l_ret, F.softplus((cos - a.margin) / a.tau).mean()
        raise ValueError(a.method)

    # ---- training --------------------------------------------------------
    params = [p for p in model.parameters() if p.requires_grad]
    if a.train_head:
        params += list(head.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    r_loader = make_loader(U["retain_train"], spk2id, a.bs, True, drop_last=True, num_workers=a.workers)
    f_iter = infinite(make_loader(U["forget_train"], spk2id, a.bs, True, drop_last=True, num_workers=a.workers))

    scaler = make_scaler(device)
    start_ep, log, state_path = 0, [], os.path.join(out_dir, "state.pt")
    if os.path.exists(state_path):  # resume after a crash / session timeout
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        head.load_state_dict(st["head"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        start_ep, log = st["epoch"], st["log"]
        print(f"[{name}] resuming from epoch {start_ep}", flush=True)

    step, t0 = 0, time.time()
    for ep in range(start_ep, a.epochs):
        model.train()
        agg = np.zeros(3)
        for i, rb in enumerate(r_loader):
            fb = next(f_iter)
            nr = len(rb["id"])
            batch = cat_batches(rb, fb)
            out, fl = run_encoder(model, batch, device)
            l_ctc = ctc_loss_fn(out.logits[:nr], fl[:nr], batch["text"][:nr])
            z, lg = head(pool(out.hidden_states[LAYER], fl))
            y = batch["spk"].to(device)
            kw = {}
            if teacher is not None:
                with torch.no_grad():
                    to, tfl = run_encoder(teacher, batch, device)
                    tp = pool(to.hidden_states[LAYER], tfl)
                    tlg = head_t(tp)[1]
                    kw = {"tr_lg": tlg[:nr], "tf_lg": tlg[nr:]}
                    if rand_head is not None:
                        kw["rf_lg"] = rand_head(tp)[1][nr:]
            l_r, l_f = unlearn_terms(z[:nr], lg[:nr], y[:nr], z[nr:], lg[nr:], y[nr:], batch["id"][nr:], **kw)
            l_un = a.alpha * l_r + a.beta * l_f
            loss = l_ctc + a.lam * l_un
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            agg += [l_ctc.item(), float(l_r.detach()), float(l_f.detach())]
            step += 1
            if a.max_steps and step >= a.max_steps:
                break
        agg /= max(1, i + 1)
        log.append({"epoch": ep + 1, "ctc": agg[0], "un_retain": agg[1], "un_forget": agg[2]})
        print(f"[{name}] epoch {ep + 1}/{a.epochs} ctc={agg[0]:.3f} un_r={agg[1]:.3f} un_f={agg[2]:.3f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": ep + 1, "log": log}, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)  # atomic
        if a.stop_after_epoch and ep + 1 >= a.stop_after_epoch:
            print("debug stop (resume test)")
            sys.exit(0)
        if a.max_steps and step >= a.max_steps:
            break

    model.save_pretrained(out_dir)
    os.remove(state_path)  # finished: drop the large resume file
    json.dump({"args": vars(a), "log": log}, open(os.path.join(out_dir, "train_log.json"), "w"), indent=1)


def pd_for(spks, labels, c):
    """integer-coded speaker ids of the utterances that K-Means put in cluster c"""
    sel = spks[labels == c]
    uniq = {s: i for i, s in enumerate(sorted(set(sel)))}
    return np.array([uniq[s] for s in sel])


if __name__ == "__main__":
    main()