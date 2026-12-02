"""Unit and end-to-end tests for Step 8: Evaluation & Ablation Suite."""

from __future__ import annotations

from pathlib import Path

from src.evaluation.benchmark import (
    EvalConfig,
    RollPrediction,
    evaluate_video_rolls,
    generate_synthetic_eval_dataset,
    load_ground_truth,
    run_ablation_suite,
    summarize_predictions,
)


def test_summarize_predictions_metrics() -> None:
    preds = [
        RollPrediction("clip.mp4", 1, 3, 3, True, 0.92, 20, False, False, "VALID"),
        RollPrediction("clip.mp4", 2, 5, 5, True, 1.00, 50, False, False, "VALID"),
        RollPrediction("clip.mp4", 3, 4, None, False, 0.40, 80, False, False, "INVALID_LAYOUT"),
        RollPrediction("clip.mp4", 4, 2, None, False, 0.00, None, False, True, "MISSED_SETTLE"),
    ]
    summary = summarize_predictions("Test", preds, frame_times_ms=[10.0, 20.0, 25.0])

    assert summary.total_rolls == 4
    assert summary.detected_rolls == 3
    assert summary.accepted_rolls == 2
    assert summary.rejected_rolls == 2
    assert summary.correct_rolls == 2
    assert summary.accepted_accuracy == 1.0
    assert summary.overall_accuracy == 0.5
    assert summary.rejection_rate == 0.5
    assert summary.missed_rate == 0.25
    assert summary.premature_rate == 0.0
    assert summary.median_fps == 50.0


def test_evaluate_synthetic_roll_clip(tmp_path: Path) -> None:
    csv_path, rec_dir, app_cfg = generate_synthetic_eval_dataset(
        tmp_path, faces=(1, 2, 3, 4, 5, 6), include_glare_roll=False
    )
    gt_by_video = load_ground_truth(csv_path)
    video_name, rows = next(iter(gt_by_video.items()))

    preds, times = evaluate_video_rolls(
        rec_dir / video_name, rows, app_cfg, EvalConfig(settle_frames=8, window_size=10)
    )
    summary = summarize_predictions("Synthetic", preds, times)

    assert summary.total_rolls == 6
    assert summary.accepted_rolls == 6
    assert summary.correct_rolls == 6
    assert summary.accepted_accuracy == 1.0
    assert summary.missed_rate == 0.0
    assert summary.premature_rate == 0.0


def test_ablation_and_plots_end_to_end(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    reports_dir = tmp_path / "reports"
    csv_path, rec_dir, app_cfg = generate_synthetic_eval_dataset(
        dataset_dir, faces=(1, 2, 3, 4, 5, 6), include_glare_roll=True
    )

    ablation_df, full_preds = run_ablation_suite(
        csv_path,
        rec_dir,
        app_cfg,
        reports_dir=reports_dir,
        settle_frames=8,
        window_size=10,
    )

    assert len(ablation_df) == 5
    full_row = ablation_df.loc[ablation_df["name"] == "Full Pipeline"].iloc[0]
    no_grid_row = ablation_df.loc[ablation_df["name"] == "No 3x3 Grid"].iloc[0]

    # Full pipeline rejects the glare-corrupted 4 (100% accepted accuracy),
    # whereas disabling 3x3 grid accepts it as a false 5!
    assert full_row["accepted_accuracy"] == 1.0
    assert full_row["rejected_rolls"] == 1
    assert no_grid_row["accepted_accuracy"] < 1.0

    assert (reports_dir / "ablation_table.csv").exists()
    assert (reports_dir / "confusion_matrix.png").exists()
    assert (reports_dir / "accuracy_rejection_curve.png").exists()
    assert (reports_dir / "ablation_comparison.png").exists()
    assert (reports_dir / "failure_gallery.png").exists()
    assert any(not p.accepted and p.face_crop is not None for p in full_preds)
