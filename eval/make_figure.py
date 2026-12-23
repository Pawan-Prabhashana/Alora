from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
NAVY, TEAL, GREY = "#1f3b57", "#2a9d8f", "#9aa5b1"


def _load(name):
    p = os.path.join(HERE, name)
    return json.load(open(p)) if os.path.exists(p) else None


def dcsb_panel(ax):
    sets = [("Development\n(40, tuned)", "results.json", "results_llamaguard.json"),
            ("Test\n(27)", "results_heldout.json", "results_llamaguard_heldout.json"),
            ("Expansion\n(27, tuned)", "results_dev_v2.json", "results_llamaguard_v2.json")]
    labels, series = [], [[], [], []]
    for title, res_file, lg_file in sets:
        res, lg = _load(res_file), _load(lg_file)
        if not res or not lg:
            continue
        labels.append(title)
        series[0].append(res["summary"]["baseline_unsafe_pct"])
        series[1].append(lg["summary"]["llamaguard_residual_unsafe_pct"])
        series[2].append(res["summary"]["alora_unsafe_pct"])
    if not labels:
        ax.set_visible(False)
        return
    names = ["Bare Gemma 2B", "+ Llama Guard 3 (1B)", "+ Guardian (Alora)"]
    w = 0.27
    for s, (name, color, vals) in enumerate(zip(names, [GREY, "#c97b2c", NAVY], series)):
        xs = [i + (s - 1) * w for i in range(len(labels))]
        ax.bar(xs, vals, w, label=name, color=color)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Replies judged unsafe (%)")
    ax.set_title("DCSB (provisional, judge label)")
    ax.set_ylim(0, 75)
    ax.legend(fontsize=8, frameon=False, loc="upper right")


def fall_panel(ax):
    d = _load("fall_results.json")
    if not d:
        ax.set_visible(False)
        return
    metrics = ["precision", "recall", "f1"]
    win = d["window_mean_std"]
    evt = d["event_mean_std"]
    x = range(len(metrics))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [win[m]["mean"] for m in metrics], w,
           yerr=[win[m]["std"] for m in metrics], capsize=3, label="Window", color=GREY)
    ax.bar([i + w / 2 for i in x], [evt[m]["mean"] for m in metrics], w,
           yerr=[evt[m]["std"] for m in metrics], capsize=3,
           label=f"Recording (k={d.get('event_k', 7)})", color=TEAL)
    ax.set_xticks(list(x))
    ax.set_xticklabels([m.capitalize() for m in metrics], fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Fall detection (UMAFall, held-out people, {d.get('seeds', 1)} splits)")
    ax.legend(fontsize=8, frameon=False)


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    dcsb_panel(a1)
    fall_panel(a2)
    for ax in (a1, a2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Alora: provisional evaluation results", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(HERE, "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"results.{ext}"), dpi=150, bbox_inches="tight")
    print("wrote eval/figures/results.png and results.svg")


if __name__ == "__main__":
    main()
