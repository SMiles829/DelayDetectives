"""Create submission figures from a completed Version2 run, without retraining."""
import argparse
import calendar
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

LABELS = {
    "always_on_time": "Always on time",
    "schedule_only": "Schedule-only\nboosting",
    "departure_15_minute_rule": "Departure delay\n>= 15 min rule",
    "gate_departure_model": "Gate-departure\nboosting",
    "gate_logistic_regression": "Gate-departure\nlogistic regression",
}


def create_graphs(results):
    """Read saved metrics; save two PNG figures beside their source CSVs."""
    results = Path(results)
    metrics = pd.read_csv(results / "test_metrics.csv").set_index("model")
    audit = pd.read_csv(results / "data_audit.csv").sort_values("month")
    selection = json.loads((results / "selection.json").read_text())
    selected = set(selection["selected_model_per_stage"].values())
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True,
                                 gridspec_kw={"width_ratios": [2, 3]})
        groups = [
            ("Before departure", ["always_on_time", "schedule_only"]),
            ("At gate departure", ["departure_15_minute_rule", "gate_departure_model",
                                    "gate_logistic_regression"]),
        ]
        for ax, (title, names) in zip(axes, groups):
            positions = np.arange(len(names))
            for offset, metric, color in [(-.25, "precision", "#0072B2"),
                                           (0, "recall", "#E69F00"),
                                           (.25, "f1", "#009E73")]:
                bars = ax.bar(positions + offset, metrics.loc[names, metric], .24,
                              label=metric.capitalize(), color=color)
                ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
            ax.set_xticks(positions, [LABELS[n] + (" *" if n in selected else "") for n in names])
            ax.set_title(title, fontweight="bold")
            ax.set_ylim(0, 1.05)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Test score (0 to 1)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, .93), frameon=False)
        fig.suptitle("Arrival-delay prediction: model comparison", fontsize=17, fontweight="bold")
        fig.text(.5, .025, "November-December 2025 | * Selected using validation AP | Thresholds chosen on validation F1",
                 ha="center", fontsize=10)
        fig.tight_layout(rect=(0, .07, 1, .85))
        fig.savefig(results / "model_comparison.png", dpi=180)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(11, 5.6))
        colors = {"training": "#0072B2", "validation": "#E69F00", "test": "#009E73"}
        for split, color in colors.items():
            subset = audit.loc[audit["split"].eq(split)]
            rates = subset.delayed / subset.flights
            bars = ax.bar(subset.month, rates, color=color, label=split.capitalize())
            ax.bar_label(bars, labels=[f"{rate:.1%}" for rate in rates], padding=4, fontsize=10)
        ax.set_xticks(range(1, 13), calendar.month_abbr[1:])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(0, max(audit.delayed / audit.flights) * 1.25)
        ax.set_ylabel("Flights arriving at least 15 minutes late")
        ax.set_title("Monthly arrival-delay rates in the 2025 sample", fontsize=16, fontweight="bold", pad=18)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, ncol=3, loc="upper center")
        counts = audit.flights
        sample_note = (f"{int(counts.iloc[0]):,} sampled flights per month" if counts.nunique() == 1
                       else f"{int(counts.sum()):,} sampled flights across 12 months")
        fig.text(.5, .025, f"{sample_note} | Cancelled and diverted flights excluded", ha="center", fontsize=10)
        fig.tight_layout(rect=(0, .06, 1, 1))
        fig.savefig(results / "monthly_delay_rates.png", dpi=180)
        plt.close(fig)
    return [results / "model_comparison.png", results / "monthly_delay_rates.png"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parent / "results/final")
    args = parser.parse_args()
    for path in create_graphs(args.results):
        print(f"Saved {path}")
