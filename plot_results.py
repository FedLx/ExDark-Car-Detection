"""按课程报告的通栏宽度输出 ExDark 验证集和测试集对照图。"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

TEXT = ["Times New Roman", "SimHei"]
LABEL = ["Arial", "SimHei"]
RAW = "#486D93"
SELECTED = "#E3A35A"
OTHER = "#CFD8E2"
EDGE = "#263747"


def configure_fonts():
    for family in ("Times New Roman", "Arial", "SimHei"):
        font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
    plt.rcParams.update({
        "font.family": TEXT,
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.size": 0,
        "ytick.major.size": 3,
        "ytick.direction": "in",
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "hatch.linewidth": 0.45,
        "text.color": "#151515",
    })


def draw_bars(ax, positions, values, colors, width, *, hatch=None, label=None):
    bars = ax.bar(positions, values, color=colors, width=width, label=label,
                  edgecolor=EDGE, linewidth=0.55, hatch=hatch)
    ax.bar_label(bars, fmt="%.2f", fontsize=8.3, padding=3.2, family="Times New Roman",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65})
    return bars


def plot(folder):
    with (folder / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if float(r["threshold"]) == 0.25]
    val = sorted((r for r in rows if r["split"] == "val"),
                 key=lambda r: float(r["gamma"]), reverse=True)
    raw, enhanced = sorted((r for r in rows if r["split"] == "test"),
                           key=lambda r: float(r["gamma"]), reverse=True)
    selected = float(enhanced["gamma"])
    configure_fonts()
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.95),
                                     gridspec_kw={"width_ratios": [1, 1.22]})
    fig.subplots_adjust(left=0.076, right=0.988, wspace=0.245, top=0.849, bottom=0.218)
    for ax, title in [(left, "(a)  验证集上的提亮强度比较"), (right, "(b)  测试集上的汽车检测性能")]:
        ax.set_title(title, fontfamily=LABEL, fontsize=10.5, pad=8)
        ax.set_ylim(0, 90)
        ax.set_yticks(range(0, 81, 20))
        ax.set_axisbelow(True)
        ax.grid(axis="y", linewidth=0.45, linestyle=(0, (3, 3)), color="#B9C1C8")
        ax.tick_params(axis="x", pad=5)
        ax.margins(x=0.055)

    gammas = [float(row["gamma"]) for row in val]
    bars = draw_bars(left, np.arange(len(val)), [100 * float(r["F1"]) for r in val],
                     [RAW if g == 1 else OTHER for g in gammas], width=0.62)
    chosen_bar = bars[gammas.index(selected)]
    chosen_bar.set_facecolor(SELECTED)
    chosen_bar.set_hatch("///")
    left.set_ylabel("F₁ (%)", fontsize=10, labelpad=4)
    left.set_xticks(range(len(val)), ["原图" if g == 1 else f"γ = {g:.2f}" for g in gammas])

    positions = np.arange(3)
    for row, offset, color, pattern, label in [
        (raw, -0.205, RAW, None, "原图"),
        (enhanced, 0.205, SELECTED, "///", f"γ = {selected:.2f}"),
    ]:
        scores = [100 * float(row[key]) for key in ("precision", "recall", "F1")]
        draw_bars(right, positions + offset, scores, color, 0.37, hatch=pattern, label=label)
    right.set_ylabel("得分 (%)", fontsize=10, labelpad=4)
    right.set_xticks(positions, ["精确率", "召回率", "F₁"], fontsize=9.5)
    right.legend(loc="upper center", frameon=False, ncol=2, borderaxespad=0.1,
                 handlelength=1.45, handletextpad=0.5, columnspacing=1.6)
    fig.text(0.5, 0.036, "ExDark    ·    YOLOv8n      置信度 ≥ 0.25      匹配 IoU ≥ 0.50",
             ha="center", family=LABEL, fontsize=8.5)
    fig.savefig(folder / "检测结果.pdf", metadata={"Title": "Gamma 提亮对低光汽车检测的影响"})
    fig.savefig(folder / "检测结果.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "results")
