"""Create figures from existing experiment and validation results."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from model_config import MODELS, TEMPERATURES

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

LABELS = {
    "phi4-mini:3.8b": "Phi-4 Mini",
    "qwen3:4b-instruct": "Qwen3 Instruct",
}


def plot_comparison(metrics):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")

    panels = [
        ("BLEU", "BLEU (0-100)"),
        ("METEOR", "METEOR (0-100)"),
        ("chrF", "chrF (0-100)"),
        ("mean_duration", "Mean request latency (s)"),
    ]

    for ax, (column, label) in zip(axes.flat, panels):
        for model in MODELS:
            group = metrics[metrics["model"] == model].sort_values(
                "temperature"
            )
            ax.plot(group["temperature"], group[column], marker="o",
                    label=LABELS.get(model, model))

        ax.set_xlabel("Temperature")
        ax.set_ylabel(label)
        ax.set_xticks(TEMPERATURES)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("English-to-Turkish Translation: Main Experiment")
    fig.savefig(FIGURE_DIR / "main_comparison.png", dpi=300)
    plt.close(fig)


def plot_anomalies(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")

    for model in MODELS:
        group = summary[summary["model"] == model].sort_values("temperature")
        label = LABELS.get(model, model)

        axes[0].plot(group["temperature"], group["mean_word_count"],
                     marker="o", label=label)
        rate = group["long_outputs"] / group["samples"] * 100
        axes[1].plot(group["temperature"], rate, marker="o", label=label)

    axes[0].set_ylabel("Mean output word count")
    axes[1].set_ylabel("Outputs longer than 3x reference (%)")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0, 100)

    for ax in axes:
        ax.set_xlabel("Temperature")
        ax.set_xticks(TEMPERATURES)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle("Output Length and Length-Based Anomalies")
    fig.savefig(FIGURE_DIR / "output_anomalies.png", dpi=300)
    plt.close(fig)


def main():
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(OUTPUT_DIR / "main_metrics.csv")
    plot_comparison(metrics)

    validation_path = OUTPUT_DIR / "validation_summary.csv"
    if validation_path.exists():
        plot_anomalies(pd.read_csv(validation_path))
    else:
        print("Run validation.py first to create the anomaly figure.")

    print(f"Figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()