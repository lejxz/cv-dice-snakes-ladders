"""Publication-ready evaluation plots for Step 8."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.evaluation.benchmark import RollPrediction


def save_confusion_matrix(
    predictions: Sequence["RollPrediction"],
    output_path: Path,
) -> Path:
    """Save a 6x7 confusion matrix (GT 1-6 vs. Predicted 1-6 + Rejected)."""
    matrix = np.zeros((6, 7), dtype=int)
    for pred in predictions:
        if not (1 <= pred.ground_truth <= 6):
            continue
        r = pred.ground_truth - 1
        c = (pred.predicted - 1) if (pred.accepted and pred.predicted is not None) else 6
        matrix[r, c] += 1

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    x_labels = ["1", "2", "3", "4", "5", "6", "Rejected"]
    y_labels = ["1", "2", "3", "4", "5", "6"]
    ax.set_xticks(range(7), labels=x_labels)
    ax.set_yticks(range(6), labels=y_labels)
    ax.set_xlabel("Predicted Face")
    ax.set_ylabel("Ground Truth Face")
    ax.set_title("Dice Pip Recognition Confusion Matrix")

    thresh = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(6):
        for j in range(7):
            val = matrix[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, str(val), ha="center", va="center", color=color, fontsize=10)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_accuracy_rejection_curve(curve_df: pd.DataFrame, output_path: Path) -> Path:
    """Save Accuracy vs. Rejection Rate curve across confidence thresholds."""
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    if not curve_df.empty:
        rej_pct = curve_df["rejection_rate"] * 100.0
        acc_pct = curve_df["accepted_accuracy"] * 100.0
        ax.plot(rej_pct, acc_pct, marker="o", linewidth=2, color="#1f77b4")
        for _, row in curve_df.iterrows():
            ax.annotate(
                f"{row['min_confidence']:.2f}",
                (row["rejection_rate"] * 100.0, row["accepted_accuracy"] * 100.0),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=8,
            )

    ax.set_xlabel("Rejection Rate (%)")
    ax.set_ylabel("Accepted Roll Accuracy (%)")
    ax.set_title("Accuracy–Rejection Trade-Off Curve")
    ax.set_xlim(-2, 102)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_ablation_chart(ablation_df: pd.DataFrame, output_path: Path) -> Path:
    """Save grouped bar chart comparing Accepted Accuracy and Rejection Rate."""
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    if not ablation_df.empty:
        x = np.arange(len(ablation_df))
        width = 0.36
        acc = ablation_df["accepted_accuracy"] * 100.0
        rej = ablation_df["rejection_rate"] * 100.0

        ax.bar(x - width / 2, acc, width, label="Accepted Accuracy (%)", color="#2ca02c")
        ax.bar(x + width / 2, rej, width, label="Rejection Rate (%)", color="#d62728")
        ax.set_xticks(x, labels=ablation_df["name"], rotation=18, ha="right", fontsize=9)
        ax.set_ylim(0, 110)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.set_ylabel("Percentage (%)")
    ax.set_title("Pipeline Ablation Comparison")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def save_failure_gallery(
    predictions: Sequence["RollPrediction"],
    output_path: Path,
    max_items: int = 16,
) -> Path:
    """Save a grid of annotated face crops for rejected or misclassified rolls."""
    failures = [
        p
        for p in predictions
        if p.face_crop is not None and (not p.accepted or p.predicted != p.ground_truth)
    ][:max_items]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not failures:
        fig, ax = plt.subplots(figsize=(5.0, 2.5))
        ax.text(0.5, 0.5, "No failure cases recorded", ha="center", va="center", fontsize=12)
        ax.axis("off")
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path

    cols = min(4, len(failures))
    rows = int(np.ceil(len(failures) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax in axes_flat:
        ax.axis("off")

    for ax, pred in zip(axes_flat, failures):
        ax.imshow(pred.face_crop, cmap="gray", vmin=0, vmax=255)
        pred_str = str(pred.predicted) if pred.accepted else "REJ"
        ax.set_title(
            f"GT:{pred.ground_truth} Pred:{pred_str}\n{pred.failure_reason}",
            fontsize=8,
        )

    fig.suptitle("Failure Mode Gallery", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
