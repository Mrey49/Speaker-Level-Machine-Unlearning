"""End-to-end smoke test: tiny random HuBERT + synthetic audio. Checks the code runs, not the science.
Usage: python smoke_test.py
"""
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

W = os.path.abspath("smoke_work")
os.makedirs(os.path.join(W, "data", "wav16k"), exist_ok=True)
rng = np.random.RandomState(0)
words = ["hello", "world", "speech", "model", "forget", "speaker", "data", "learn"]
retain = [f"p{100 + i}" for i in range(8)]
forget = [f"p{200 + i}" for i in range(2)]
test = [f"p{300 + i}" for i in range(3)]
utts = {k: [] for k in ["retain_train", "retain_test", "forget_train", "forget_test", "test"]}


def make(spk, k, freq):
    t = np.arange(24000) / 16000.0
    w = 0.3 * np.sin(2 * np.pi * freq * t) + 0.05 * rng.randn(len(t))
    path = os.path.join(W, "data", "wav16k", f"{spk}_{k}.wav")
    sf.write(path, w.astype("float32"), 16000)
    text = " ".join(rng.choice(words, 3))
    return {"id": f"{spk}_{k}", "spk": spk, "wav": path, "text": text, "dur": 1.5}


for si, spk in enumerate(retain + forget + test):
    freq = 150 + 40 * si
    its = [make(spk, k, freq) for k in range(20)]
    if spk in test:
        utts["test"] += its
    else:
        g = "forget" if spk in forget else "retain"
        utts[g + "_test"] += its[:2]
        utts[g + "_train"] += its[2:]
json.dump({"speakers": {}, "retain_spk": retain, "forget_spk": forget, "test_spk": test, "utts": utts},
          open(os.path.join(W, "data", "splits.json"), "w"))

env = dict(os.environ, WORK=W, TINY="1")


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, env=env)


# resume test: stop after epoch 1 of 2, then rerun -> must print "resuming from epoch 1"
run("train_asr.py", "--mode", "original", "--epochs", "2", "--bs", "4", "--workers", "0", "--stop_after_epoch", "1")
run("train_asr.py", "--mode", "original", "--epochs", "2", "--bs", "4", "--workers", "0")
run("train_asr.py", "--mode", "gold", "--epochs", "1", "--bs", "4", "--workers", "0")
run("train_speaker_head.py", "--epochs", "2", "--workers", "0")
run("eval.py", "--model", f"{W}/runs/original", "--name", "original", "--workers", "0", "--mia_n", "30")
run("eval.py", "--model", f"{W}/runs/gold", "--name", "gold", "--workers", "0", "--mia_n", "30")
run("unlearn.py", "--method", "said", "--tag", "said_resume", "--epochs", "2", "--bs", "4", "--workers", "0", "--stop_after_epoch", "1")
run("unlearn.py", "--method", "said", "--tag", "said_resume", "--epochs", "2", "--bs", "4", "--workers", "0")
for m in ["finetune", "ga", "random_label", "bad_t", "scrub", "duck", "said"]:
    run("unlearn.py", "--method", m, "--epochs", "1", "--bs", "4", "--workers", "0", "--max_steps", "5")
    run("eval.py", "--model", f"{W}/runs/unlearn/{m}", "--name", m, "--workers", "0", "--mia_n", "30")
run("make_report.py")
print("SMOKE TEST PASSED")