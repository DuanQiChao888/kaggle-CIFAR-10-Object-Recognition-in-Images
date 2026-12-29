"""Render the README figure from the saved validation report; requires matplotlib."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm

REPORTS = Path(__file__).resolve().parent / "reports"


def main():
    with (REPORTS / "history.csv").open() as f:
        rows = list(csv.DictReader(f))
    report = json.loads((REPORTS / "validation.json").read_text())
    result = next(r for r in report["results"] if len(r["models"]) == 2 and r["tta"] == "shift")
    text = "#18314f"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": text,
                         "axes.labelcolor": text, "xtick.color": text, "ytick.color": text,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig, (ax, cm) = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.2, 1]})
    fig.subplots_adjust(left=.065, bottom=.18, right=.99, top=.82, wspace=.23)
    ax.set_title("Training progress", loc="left", pad=32, weight="bold", fontsize=16)
    ax.text(0, 1.04, "Validation accuracy (%)  /  horizontal flip  /  epochs 5–40",
            transform=ax.transAxes, fontsize=10)
    ax.grid(axis="y", color="#dfebf2")
    for recipe, seed, color in (("plain", "42", "#73839c"), ("enhanced", "42", "#007f84"),
                                ("enhanced", "73", "#eb6d32")):
        pts = [(int(r["epoch"]), float(r["flip_acc"]) * 100) for r in rows
               if r["recipe"] == recipe and r["seed"] == seed and int(r["epoch"]) >= 5]
        ax.plot(*zip(*pts), lw=2, color=color, label=f"{recipe.capitalize()} · seed {seed}")
    ax.set_xlim(5, 40)
    ax.set_xlabel("Epoch", labelpad=8)
    ax.legend(framealpha=1, edgecolor="white", loc="lower right")
    ax.tick_params(length=0, pad=7)
    cm.set_title("Ensemble errors", loc="left", pad=32, weight="bold", fontsize=16)
    cm.text(0, 1.04, f"Two seeds + shifts  /  {result['correct']:,} of 5,000 correct",
            transform=cm.transAxes, fontsize=10)
    palette = LinearSegmentedColormap.from_list("cells", ["#f3f7fa", "#98ded6", "#087d80", "#163858"])
    matrix = result["confusion_matrix"]
    cm.imshow(matrix, cmap=palette, norm=PowerNorm(.35, vmin=0, vmax=500))
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            if count:
                cm.text(j, i, count, ha="center", va="center", fontsize=8,
                        color="white" if i == j else text, weight="bold" if count >= 30 else "normal")
    classes = list(report["classes"])
    classes[1] = "auto"
    cm.set_xticks(range(10), classes, fontsize=8, rotation=40, ha="right")
    cm.set_yticks(range(10), classes, fontsize=8)
    cm.tick_params(length=0)
    cm.set_xlabel("Predicted class", labelpad=6)
    cm.set_ylabel("True class", labelpad=6)
    fig.savefig(REPORTS / "validation.png", dpi=155, bbox_inches="tight", pad_inches=.25)


if __name__ == "__main__":
    main()
