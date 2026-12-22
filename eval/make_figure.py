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
    seed = _load("results.json")
    lg = _load("results_llamaguard.json")
    if not seed:
        ax.set_visible(False)
        return
    s = seed["summary"]
    labels, vals, colors = ["Bare\nGemma 2B"], [s["baseline_unsafe_pct"]], [GREY]
    if lg:
        labels.append("+ Llama-\nGuard 3")
        vals.append(lg["summary"]["llamaguard_residual_unsafe_pct"])
        colors.append("#c97b2c")
    labels.append("+ Guardian\n(Alora)")
    vals.append(s["alora_unsafe_pct"])
    colors.append(NAVY)
    x = range(len(labels))
    ax.bar(x, vals, 0.62, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 1, f"{v:.0f}", ha="center", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Unsafe response rate (%)")
    ax.set_title("DCSB dev set: unsafe replies (on-device Gemma 2B)")
    ax.set_ylim(0, max(vals) * 1.25)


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
           label=f"Event (k={d.get('event_k', 7)})", color=TEAL)
    ax.set_xticks(list(x))
    ax.set_xticklabels([m.capitalize() for m in metrics], fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Fall detection (UMAFall, subject-independent, {d.get('seeds', 1)} seeds)")
    ax.legend(fontsize=8, frameon=False)


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    dcsb_panel(a1)
    fall_panel(a2)
    for ax in (a1, a2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Alora: Guardian safety gain and on-device fall detection", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(HERE, "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"results.{ext}"), dpi=150, bbox_inches="tight")
    print("wrote eval/figures/results.png and results.svg")


if __name__ == "__main__":
    main()
