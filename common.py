"""Shared utilities for the speaker-level ASR unlearning reproduction."""
import contextlib
import json
import os
import random
import re

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

WORK = os.environ.get("WORK", ".")


def P(*a):
    return os.path.join(WORK, *a)


VOCAB = ["<pad>", "|"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ'")
C2I = {c: i for i, c in enumerate(VOCAB)}
LAYER = 6  # encoder layer that gets the speaker head (paper, Sec. 3.2)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def use_fp16(device):
    """T4/P100-class GPUs have no bf16: use fp16 autocast (needs a GradScaler)."""
    return str(device).startswith("cuda") and not torch.cuda.is_bf16_supported()


def amp_ctx(device):
    if str(device).startswith("cuda"):
        dt = torch.float16 if use_fp16(device) else torch.bfloat16
        return torch.autocast("cuda", dtype=dt)
    return contextlib.nullcontext()


def make_scaler(device):
    on = use_fp16(device)
    return torch.amp.GradScaler("cuda" if on else "cpu", enabled=on)


# ---------------------------------------------------------------- text
def normalize_text(t):
    t = re.sub(r"[^A-Z' ]", " ", t.upper())
    return " ".join(t.split())


def encode(t):
    return [C2I["|"] if c == " " else C2I[c] for c in normalize_text(t)]


def decode(ids):
    out, prev = [], -1
    for i in ids:
        if i != prev and i != 0:
            out.append(VOCAB[i])
        prev = i
    return "".join(out).replace("|", " ").strip()


# ---------------------------------------------------------------- data
def load_splits(path=None):
    with open(path or P("data", "splits.json")) as f:
        return json.load(f)


class UttDataset(Dataset):
    def __init__(self, items, spk2id=None):
        self.items, self.spk2id = items, spk2id or {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        w, _ = sf.read(it["wav"], dtype="float32")
        if w.ndim > 1:
            w = w.mean(1)
        return {"wav": torch.from_numpy(w),
                "text": torch.tensor(encode(it["text"]), dtype=torch.long),
                "spk": self.spk2id.get(it["spk"], -1),
                "id": it["id"], "ref": normalize_text(it["text"])}


def collate(b):
    lens = torch.tensor([x["wav"].numel() for x in b])
    wav = torch.zeros(len(b), int(lens.max()))
    for i, x in enumerate(b):
        wav[i, : lens[i]] = x["wav"]
    return {"wav": wav, "lens": lens, "text": [x["text"] for x in b],
            "spk": torch.tensor([x["spk"] for x in b]),
            "id": [x["id"] for x in b], "ref": [x["ref"] for x in b]}


def make_loader(items, spk2id, bs, shuffle, drop_last=False, num_workers=0):
    return DataLoader(UttDataset(items, spk2id), batch_size=bs, shuffle=shuffle,
                      collate_fn=collate, num_workers=num_workers, drop_last=drop_last)


def infinite(loader):
    while True:
        for b in loader:
            yield b


def cat_batches(a, b):
    T = max(a["wav"].size(1), b["wav"].size(1))
    pad = lambda x: F.pad(x, (0, T - x.size(1)))
    return {"wav": torch.cat([pad(a["wav"]), pad(b["wav"])]),
            "lens": torch.cat([a["lens"], b["lens"]]),
            "text": a["text"] + b["text"],
            "spk": torch.cat([a["spk"], b["spk"]]),
            "id": a["id"] + b["id"], "ref": a["ref"] + b["ref"]}


# ---------------------------------------------------------------- model
def build_model(path=None):
    """HuBERT-base + CTC head. TINY=1 builds a small random model (smoke tests)."""
    from transformers import HubertConfig, HubertForCTC
    if path is not None:
        return HubertForCTC.from_pretrained(path)
    if os.environ.get("TINY") == "1":
        cfg = HubertConfig(
            hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
            intermediate_size=64, conv_dim=(16,) * 7, conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2), num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=2, vocab_size=len(VOCAB), pad_token_id=0,
            ctc_loss_reduction="mean", ctc_zero_infinity=True, apply_spec_augment=False,
            layerdrop=0.0)
        return HubertForCTC(cfg)
    return HubertForCTC.from_pretrained(
        "facebook/hubert-base-ls960", vocab_size=len(VOCAB), pad_token_id=0,
        ctc_loss_reduction="mean", ctc_zero_infinity=True, layerdrop=0.0,
        mask_time_prob=0.05)


def feat_lens(model, lens):
    L = lens.clone()
    for k, s in zip(model.config.conv_kernel, model.config.conv_stride):
        L = torch.div(L - k, s, rounding_mode="floor") + 1
    return L.long()


def run_encoder(model, batch, device):
    wav = batch["wav"].to(device)
    lens = batch["lens"].to(device)
    with amp_ctx(device):
        out = model(wav, output_hidden_states=True)
    fl = feat_lens(model, lens).clamp(max=out.logits.size(1))
    return out, fl


def ctc_loss_fn(logits, fl, texts):
    lp = F.log_softmax(logits.float(), -1).transpose(0, 1)
    tgt = torch.cat(texts).to(logits.device)
    tl = torch.tensor([len(t) for t in texts], device=logits.device)
    return F.ctc_loss(lp, tgt, fl, tl, blank=0, reduction="mean", zero_infinity=True)


def pool(h, fl):
    h = h.float()
    mask = (torch.arange(h.size(1), device=h.device)[None, :] < fl[:, None]).unsqueeze(-1).float()
    return (h * mask).sum(1) / mask.sum(1).clamp(min=1)


class SpeakerHead(nn.Module):
    """pooled layer-6 features -> speaker embedding z -> speaker logits."""

    def __init__(self, in_dim, emb, n_spk):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, emb),
                                 nn.ReLU(), nn.Linear(emb, emb))
        self.cls = nn.Linear(emb, n_spk)

    def forward(self, x):
        z = self.net(x)
        return z, self.cls(z)


def load_head(path, device):
    ck = torch.load(path, map_location="cpu")
    head = SpeakerHead(ck["in_dim"], ck["emb"], ck["n_spk"])
    head.load_state_dict(ck["state"])
    return head.to(device), ck["spk2id"]


# ---------------------------------------------------------------- eval helpers
@torch.no_grad()
def extract_pooled(model, items, device, layers=(LAYER,), bs=8, num_workers=0):
    """Mean-pooled hidden states, shape [N, len(layers), D], in the input order."""
    model.eval()
    if len(items) == 0:
        return np.zeros((0, len(layers), model.config.hidden_size), dtype=np.float32)
    order = np.argsort([it["dur"] for it in items])
    loader = make_loader([items[i] for i in order], None, bs, False, num_workers=num_workers)
    chunks = []
    for b in loader:
        out, fl = run_encoder(model, b, device)
        chunks.append(torch.stack([pool(out.hidden_states[l], fl) for l in layers], 1).cpu())
    X = torch.cat(chunks).numpy()
    res = np.empty_like(X)
    res[order] = X
    return res


@torch.no_grad()
def evaluate_wer(model, items, device, bs=8, num_workers=0):
    import jiwer
    model.eval()
    items = sorted(items, key=lambda x: x["dur"])
    refs, hyps = [], []
    for b in make_loader(items, None, bs, False, num_workers=num_workers):
        out, fl = run_encoder(model, b, device)
        ids = out.logits.argmax(-1).cpu()
        for j in range(len(ids)):
            hyps.append(decode(ids[j, : fl[j]].tolist()) or "<EMPTY>")
            refs.append(b["ref"][j])
    return 100.0 * jiwer.wer(refs, hyps)