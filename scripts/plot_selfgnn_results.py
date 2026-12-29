"""Render the completed SelfGNN comparisons and graph-noise results."""

import argparse
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from run_selfgnn_experiments import DATASETS, MODELS


DATASET_LABELS = ("Amazon Grocery", "MovieLens-1M")
MODEL_LABELS = ("GRU4Rec", "SASRec", "SelfGNN", "SelfGNN w/o SAL")
COLORS = ("#63758b", "#5b95bc", "#28504b", "#c17a4a")


def comparison(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for axis, dataset, title in zip(axes, DATASETS, DATASET_LABELS):
        rows = summary.loc[summary.dataset.eq(dataset)].set_index("model").loc[list(MODELS)]
        axis.bar(
            MODEL_LABELS, rows["NDCG@10_mean"], yerr=rows["NDCG@10_sd"].fillna(0),
            color=COLORS, capsize=3,
        )
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=18)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Test NDCG@10")
    fig.savefig(output / "ndcg10_comparison.png", dpi=180)
    plt.close(fig)


def learning_curves(output):
    pattern = re.compile(r"Epoch\s+(\d+)\s+loss=.*?dev=\([^\n]*?NDCG@10:([0-9.]+)")
    records = []
    for path in sorted((output / "runs").glob("*/*/*/train.log")):
        dataset, model, _ = path.parts[-4:-1]
        for epoch, score in pattern.findall(path.read_text()):
            records.append((dataset, model, int(epoch), float(score)))
    curves = pd.DataFrame(records, columns=["dataset", "model", "epoch", "ndcg"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    for axis, dataset, title in zip(axes, DATASETS, DATASET_LABELS):
        for model, label, color in zip(MODELS, MODEL_LABELS, COLORS):
            rows = curves.loc[curves.dataset.eq(dataset) & curves.model.eq(model)]
            combined = rows.groupby("epoch")["ndcg"].agg(["mean", "std"])
            mean = combined["mean"]
            spread = combined["std"].fillna(0)
            axis.plot(mean.index, mean, color=color, marker="o", label=label)
            axis.fill_between(mean.index, mean - spread, mean + spread, color=color, alpha=0.15)
        axis.set(title=title, xlabel="Epoch", ylabel="Validation NDCG@10")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(output / "validation_learning_curves.png", dpi=180)
    plt.close(fig)


def noise_comparison(clean, noise_root):
    frame = clean.loc[clean.dataset.eq(DATASETS[0]) & clean.model.isin(MODELS[2:])].assign(noise_pct=0)
    pieces = [frame]
    for fraction in (5, 10, 20):
        path = noise_root / f"{fraction:02d}" / "summary.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        pieces.append(pd.read_csv(path).assign(noise_pct=fraction))
    combined = pd.concat(pieces, ignore_index=True)
    combined.to_csv(noise_root / "noise_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for axis, metric in zip(axes, ("HR@10", "NDCG@10")):
        for model, label, color in zip(MODELS[2:], MODEL_LABELS[2:], COLORS[2:]):
            rows = combined.loc[combined.model.eq(model)].sort_values("noise_pct")
            axis.errorbar(
                rows.noise_pct, rows[f"{metric}_mean"], yerr=rows[f"{metric}_sd"].fillna(0),
                color=color, label=label, marker="o", capsize=3,
            )
        axis.set(xlabel="Added graph edges (%)", ylabel=f"Test {metric}", xticks=[0, 5, 10, 20])
        axis.grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.suptitle("Amazon Grocery graph noise")
    fig.savefig(noise_root / "noise_comparison.png", dpi=180)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, default=root / "selfgnn")
    parser.add_argument("--noise", type=Path, default=root / "selfgnn_noise")
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    summary = pd.read_csv(args.main / "summary.csv")
    comparison(summary, args.main)
    learning_curves(args.main)
    if not args.main_only:
        noise_comparison(summary, args.noise)


if __name__ == "__main__":
    main()
