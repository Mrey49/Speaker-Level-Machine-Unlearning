"""Build 16 kHz VCTK (mic2) data and the speaker-disjoint splits from the paper.

Splits: 95 retain / 5 forget / 8 test speakers (gender+accent balanced);
retain and forget utterances are split 9:1 into train/test.
"""
import argparse
import glob
import json
import os
import random
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import soundfile as sf
import torch
import torchaudio

EXCLUDE = {"p280", "p315"}


def read_info(root):
    info = {}
    with open(os.path.join(root, "speaker-info.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and p[0].startswith("p") and p[0][1:].isdigit():
                info[p[0]] = {"gender": p[2], "accent": p[3]}
    return info


def convert(job):
    src, dst = job
    w, sr = sf.read(src, dtype="float32")
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 16000:
        w = torchaudio.functional.resample(torch.from_numpy(w), sr, 16000).numpy()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sf.write(dst, w, 16000, subtype="PCM_16")
    return len(w) / 16000.0


def stratified_pick(spks, info, k, rng):
    groups = defaultdict(list)
    for s in spks:
        groups[(info[s]["gender"], info[s]["accent"])].append(s)
    order = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        order += groups[key]
    idx = np.linspace(0, len(order) - 1, k).round().astype(int)
    return [order[i] for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vctk", required=True, help="path to VCTK-Corpus-0.92")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_utts_per_spk", type=int, default=0, help="0 = all (use e.g. 150 for fast runs)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    rng = random.Random(a.seed)

    info = read_info(a.vctk)
    audio_root = os.path.join(a.vctk, "wav48_silence_trimmed")
    per_spk, jobs = {}, []
    for spk in sorted(os.listdir(audio_root)):
        if spk in EXCLUDE or spk not in info:
            continue
        files = sorted(glob.glob(os.path.join(audio_root, spk, "*_mic2.flac")))
        recs = []
        for f in files:
            base = os.path.basename(f)[: -len("_mic2.flac")]
            tp = os.path.join(a.vctk, "txt", spk, base + ".txt")
            if not os.path.exists(tp):
                continue
            text = open(tp).read().strip()
            if text:
                recs.append((base, f, text))
        if not recs:
            continue
        if a.max_utts_per_spk and len(recs) > a.max_utts_per_spk:
            recs = rng.sample(recs, a.max_utts_per_spk)
        per_spk[spk] = recs
    print(f"{len(per_spk)} speakers with mic2 audio (paper: 108)")

    for spk, recs in per_spk.items():
        for base, f, _ in recs:
            jobs.append((f, os.path.abspath(os.path.join(a.out, "wav16k", spk, base + ".wav"))))
    with Pool(a.workers) as p:
        durs = p.map(convert, jobs, chunksize=64)
    dur = {j[1]: d for j, d in zip(jobs, durs)}

    spks = sorted(per_spk)
    test_spk = stratified_pick(spks, info, 8, rng)
    rest = [s for s in spks if s not in test_spk]
    forget_spk = stratified_pick(rest, info, 5, rng)
    retain_spk = [s for s in rest if s not in forget_spk]
    print(f"retain={len(retain_spk)} forget={len(forget_spk)} test={len(test_spk)}")
    print("forget speakers:", [(s, info[s]["gender"], info[s]["accent"]) for s in forget_spk])

    def items_of(spk):
        out = []
        for base, f, text in per_spk[spk]:
            w = os.path.abspath(os.path.join(a.out, "wav16k", spk, base + ".wav"))
            out.append({"id": base, "spk": spk, "wav": w, "text": text, "dur": dur[w]})
        return out

    utts = {k: [] for k in ["retain_train", "retain_test", "forget_train", "forget_test", "test"]}
    for spk in spks:
        its = items_of(spk)
        if spk in test_spk:
            utts["test"] += its
            continue
        rng.shuffle(its)
        n_te = max(1, int(round(0.1 * len(its))))
        grp = "forget" if spk in forget_spk else "retain"
        utts[grp + "_test"] += its[:n_te]
        utts[grp + "_train"] += its[n_te:]
    for k, v in utts.items():
        print(f"{k}: {len(v)} utts, {sum(x['dur'] for x in v) / 3600:.2f} h")

    with open(os.path.join(a.out, "splits.json"), "w") as f:
        json.dump({"speakers": {s: info[s] for s in spks}, "retain_spk": retain_spk,
                   "forget_spk": forget_spk, "test_spk": test_spk, "utts": utts}, f)


if __name__ == "__main__":
    main()