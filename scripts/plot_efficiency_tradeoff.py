"""Accuracy-efficiency trade-off figure: outage MAE against batch-eight throughput.

Reads the stored efficiency benchmarks and deployment summary; writes
paper/figures/efficiency_tradeoff.pdf.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SUMMARY = Path("artifacts/summary")
OUT = Path("paper/figures/efficiency_tradeoff.pdf")
MODELS = {  # efficiency key -> (label, color)
    "shiftguard_noreliability": ("ShiftGuard", "#2a78d6"),
    "staeformer": ("STAEformer", "#eb6834"),
    "stid": ("STID", "#1baf7a"),
    "dcrnn": ("DCRNN", "#eda100"),
    "graphwavenet": ("Graph WaveNet", "#6b6b66"),
}
plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.edgecolor": "#6b6b66", "xtick.color": "#6b6b66", "ytick.color": "#6b6b66", "pdf.fonttype": 42,
})


def main() -> None:
    eff = pd.concat([pd.read_csv(SUMMARY / "efficiency.csv"), pd.read_csv(SUMMARY / "efficiency_reference.csv")])
    eff = eff[(eff.batch_size == 8) & eff.model.isin(MODELS)].drop_duplicates(["dataset", "model"], keep="last")
    acc = pd.read_csv(SUMMARY / "deployment_main.csv").set_index(["Dataset", "Model"])["Outage MAE"]
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 2.3))
    for axis, dataset in zip(axes, ("METR-LA", "PEMS-BAY")):
        for _, row in eff[eff.dataset == dataset].iterrows():
            label, color = MODELS[row.model]
            x, y = row.throughput_samples_per_second, acc[(dataset, label)]
            axis.scatter(x, y, s=34, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            axis.annotate(f"{label}\n{row.parameters / 1e3:.0f}k params", (x, y), xytext=(5, 0),
                          textcoords="offset points", fontsize=6.3, va="center")
        axis.set_xscale("log")
        axis.margins(y=0.18)
        axis.set_xlim(150, 60000)
        axis.set_title(dataset, fontsize=8)
        axis.set_xlabel("Batch-eight throughput (samples/s)")
    axes[0].set_ylabel("Outage MAE (mph)")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
