"""Collect results/*.json into a Table-1 style table and a Figure-2 style plot."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import LAYER, P

ROWS = [("original", "Original"), ("gold", "Gold"), ("finetune", "Fine-Tuning"),
        ("ga", "Gradient Ascent"), ("random_label", "Random Label"), ("bad_t", "Bad-T"),
        ("scrub", "SCRUB"), ("duck", "DUCK"), ("said", "SAID (replicated)")]


def main():
    res = {}
    for k, _ in ROWS:
        p = P("results", k + ".json")
        if os.path.exists(p):
            res[k] = json.load(open(p))
    lines = ["| Method | WER Dr | WER Df | WER Dt | MIA Df (↓) | MIA Dr (↑) |", "|---|---|---|---|---|---|"]
    for k, label in ROWS:
        if k not in res:
            continue
        r, w = res[k], res[k]["wer"]
        lines.append(f"| {label} | {w['retain_test']:.2f} | {w['forget_test']:.2f} | {w['test']:.2f} | "
                     f"{100 * r['mia_forget'][LAYER]:.1f} | {100 * r['mia_retain'][LAYER]:.1f} |")
    table = "\n".join(lines)
    print(table)
    open(P("results", "table1.md"), "w").write(table + "\n")

    plt.figure(figsize=(5, 3.2))
    for k, label, style in [("original", "Original", "o-"), ("gold", "Gold", "s-"), ("said", "SAID", "^--")]:
        if k in res:
            plt.plot(range(len(res[k]["mia_forget"])), res[k]["mia_forget"], style, label=label, ms=4)
    plt.xlabel("Layer")
    plt.ylabel("Membership inference accuracy")
    plt.title("MIA on Df,test per encoder layer")
    plt.legend()
    plt.tight_layout()
    plt.savefig(P("results", "fig2.png"), dpi=200)


if __name__ == "__main__":
    main()