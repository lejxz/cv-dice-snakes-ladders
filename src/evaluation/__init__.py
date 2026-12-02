"""Comprehensive evaluation, ablation suite, and report plot generators."""

from src.evaluation.benchmark import (
    EvalConfig,
    EvalSummary,
    RollPrediction,
    evaluate_video_rolls,
    generate_synthetic_eval_dataset,
    load_ground_truth,
    run_ablation_suite,
    summarize_predictions,
)
from src.evaluation.plots import (
    save_ablation_chart,
    save_accuracy_rejection_curve,
    save_confusion_matrix,
    save_failure_gallery,
)

__all__ = [
    "EvalConfig",
    "EvalSummary",
    "RollPrediction",
    "evaluate_video_rolls",
    "generate_synthetic_eval_dataset",
    "load_ground_truth",
    "run_ablation_suite",
    "save_ablation_chart",
    "save_accuracy_rejection_curve",
    "save_confusion_matrix",
    "save_failure_gallery",
    "summarize_predictions",
]
