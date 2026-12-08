"""Step 8: Automated evaluation, ablation suite, and synthetic demo runner."""

from __future__ import annotations

import argparse
import csv
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from src.acquisition.camera import VideoStream
from src.acquisition.recorder import GroundTruthLogger
from src.config import DEFAULT_CALIBRATION_PATH, AppConfig, ROIConfig, load_config
from src.evaluation.plots import (
    save_ablation_chart,
    save_accuracy_rejection_curve,
    save_confusion_matrix,
    save_failure_gallery,
)
from src.vision.die_detector import DieDetection, detect_die
from src.vision.pip_detector import detect_pips
from src.vision.preprocessing import preprocess_frame
from src.vision.roll_tracker import RollTracker
from src.vision.verifier import RollVoter, verify_frame


@dataclass
class EvalConfig:
    """Pipeline toggles for ablation experiments."""

    name: str = "Full Pipeline"
    use_blob_detector: bool = True
    use_cc_detector: bool = True
    use_grid_check: bool = True
    use_majority_vote: bool = True
    min_confidence: float = 0.70
    settle_frames: int = 10
    window_size: int = 12


@dataclass
class RollPrediction:
    """Evaluation outcome for a single ground-truth roll."""

    video_file: str
    roll_index: int
    ground_truth: int
    predicted: Optional[int]
    accepted: bool
    confidence: float
    settle_frame_idx: Optional[int]
    premature: bool
    missed: bool
    failure_reason: str
    face_crop: Optional[np.ndarray] = None


@dataclass
class EvalSummary:
    """Aggregate metrics for a single EvalConfig run."""

    name: str
    total_rolls: int
    detected_rolls: int
    accepted_rolls: int
    rejected_rolls: int
    correct_rolls: int
    accepted_accuracy: float
    overall_accuracy: float
    rejection_rate: float
    premature_rate: float
    missed_rate: float
    mean_fps: float
    median_fps: float
    p5_fps: float


def load_ground_truth(csv_path: Path) -> Dict[str, List[dict]]:
    """Load ground_truth.csv rows grouped by video_file and sorted by roll_index."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Ground truth CSV not found: {csv_path}")

    grouped: Dict[str, List[dict]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped[row["video_file"]].append(
                {
                    "video_file": row["video_file"],
                    "roll_index": int(row["roll_index"]),
                    "ground_truth": int(row["ground_truth"]),
                    "frame_idx": int(row.get("frame_idx", -1)),
                }
            )
    for rows in grouped.values():
        rows.sort(key=lambda r: r["roll_index"])
    return dict(grouped)


def _match_emitted_to_gt(
    video_name: str,
    gt_rows: Sequence[dict],
    emitted: Sequence[dict],
    eval_cfg: EvalConfig,
) -> List[RollPrediction]:
    """Match ground-truth rolls to emitted roll events by timestamp (or sequentially if unindexed)."""
    predictions: List[RollPrediction] = []
    used: set[int] = set()
    prev_gt_frame = -1
    post_grace = eval_cfg.settle_frames + eval_cfg.window_size

    for idx, gt in enumerate(gt_rows):
        gt_frame = gt.get("frame_idx", -1)
        matched_idx: Optional[int] = None

        if gt_frame >= 0:
            # Prefer emitted rolls occurring after the previous GT roll and before/around this GT keypress
            candidates = [
                i
                for i, em in enumerate(emitted)
                if i not in used and prev_gt_frame < em["settle_frame_idx"] <= gt_frame + post_grace
            ]
            if candidates:
                matched_idx = min(candidates, key=lambda i: abs(gt_frame - emitted[i]["settle_frame_idx"]))
            prev_gt_frame = gt_frame
        elif idx < len(emitted) and idx not in used:
            matched_idx = idx

        if matched_idx is not None:
            used.add(matched_idx)
            em = emitted[matched_idx]
            # Flag premature only if settled more than 5s (150 frames) before the human keypress
            premature = gt_frame >= 0 and em["settle_frame_idx"] < (gt_frame - 150)
            predictions.append(
                RollPrediction(
                    video_file=gt["video_file"],
                    roll_index=gt["roll_index"],
                    ground_truth=gt["ground_truth"],
                    predicted=em["predicted"],
                    accepted=em["accepted"],
                    confidence=em["confidence"],
                    settle_frame_idx=em["settle_frame_idx"],
                    premature=premature,
                    missed=False,
                    failure_reason=em["reason"],
                    face_crop=em["face_crop"],
                )
            )
        else:
            predictions.append(
                RollPrediction(
                    video_file=gt["video_file"],
                    roll_index=gt["roll_index"],
                    ground_truth=gt["ground_truth"],
                    predicted=None,
                    accepted=False,
                    confidence=0.0,
                    settle_frame_idx=None,
                    premature=False,
                    missed=True,
                    failure_reason="MISSED_SETTLE",
                    face_crop=None,
                )
            )

    return predictions


def _extract_video_detections(
    video_path: Path,
    app_cfg: AppConfig,
) -> Tuple[List[Optional[DieDetection]], List[float]]:
    """Decode a video once and run Steps 2-3 (preprocess + die detection) per frame."""
    cfg = AppConfig(
        source=str(video_path),
        preferred_width=app_cfg.preferred_width,
        preferred_height=app_cfg.preferred_height,
        fallback_width=app_cfg.fallback_width,
        fallback_height=app_cfg.fallback_height,
        target_fps=app_cfg.target_fps,
        lock_camera=False,
        detection_scale=app_cfg.detection_scale,
        roi=app_cfg.roi,
    )

    detections: List[Optional[DieDetection]] = []
    det_times_ms: List[float] = []
    with VideoStream(cfg) as stream:
        while True:
            item = stream.read()
            if item is None:
                break
            frame, _ = item
            t0 = time.perf_counter()
            prep = preprocess_frame(frame, roi=cfg.roi, scale=cfg.detection_scale)
            det = detect_die(prep)
            det_times_ms.append((time.perf_counter() - t0) * 1000.0)
            detections.append(det)
    return detections, det_times_ms


def _evaluate_detections(
    video_name: str,
    detections: Sequence[Optional[DieDetection]],
    det_times_ms: Sequence[float],
    gt_rows: Sequence[dict],
    eval_cfg: EvalConfig,
) -> Tuple[List[RollPrediction], List[float]]:
    """Run Steps 4-6 (RollTracker + pip detection + verification) on pre-extracted detections."""
    eff_window = eval_cfg.window_size if eval_cfg.use_majority_vote else 1
    tracker = RollTracker(settle_frames=eval_cfg.settle_frames)
    voter = RollVoter(window_size=eff_window, min_confidence=eval_cfg.min_confidence)

    emitted: List[dict] = []
    frame_times_ms: List[float] = []
    last_face: Optional[np.ndarray] = None
    last_reason: str = "NONE"

    for frame_idx, (det, base_ms) in enumerate(zip(detections, det_times_ms)):
        t0 = time.perf_counter()
        prev_state = tracker.state
        state = tracker.update(det)

        if prev_state == "SETTLED" and state != "SETTLED":
            voter.reset()

        if state == "SETTLED" and det is not None:
            last_face = det.face_gray.copy()
            pip_det = detect_pips(det.face_gray)
            verdict = verify_frame(
                pip_det,
                use_blob=eval_cfg.use_blob_detector,
                use_cc=eval_cfg.use_cc_detector,
                use_grid_check=eval_cfg.use_grid_check,
            )
            last_reason = verdict.reason
            result = voter.add(verdict)
            if result is not None:
                tracker.mark_done()
                voter.reset()
                emitted.append(
                    {
                        "predicted": result.value,
                        "accepted": result.accepted,
                        "confidence": result.confidence,
                        "settle_frame_idx": frame_idx,
                        "reason": "VALID" if result.accepted else last_reason,
                        "face_crop": last_face,
                    }
                )

        frame_times_ms.append(base_ms + (time.perf_counter() - t0) * 1000.0)

    predictions = _match_emitted_to_gt(video_name, gt_rows, emitted, eval_cfg)
    return predictions, frame_times_ms


def evaluate_video_rolls(
    video_path: Path,
    gt_rows: Sequence[dict],
    app_cfg: AppConfig,
    eval_cfg: EvalConfig,
) -> Tuple[List[RollPrediction], List[float]]:
    """Replay a recorded roll clip through the configured vision pipeline."""
    detections, det_times_ms = _extract_video_detections(video_path, app_cfg)
    return _evaluate_detections(video_path.name, detections, det_times_ms, gt_rows, eval_cfg)


def summarize_predictions(
    name: str,
    predictions: Sequence[RollPrediction],
    frame_times_ms: Sequence[float],
) -> EvalSummary:
    """Compute accuracy, rejection, roll-event reliability, and FPS statistics."""
    total = len(predictions)
    detected = sum(1 for p in predictions if not p.missed)
    accepted = sum(1 for p in predictions if p.accepted)
    rejected = total - accepted
    correct = sum(1 for p in predictions if p.accepted and p.predicted == p.ground_truth)
    premature = sum(1 for p in predictions if p.premature)
    missed = sum(1 for p in predictions if p.missed)

    accepted_acc = (correct / accepted) if accepted > 0 else 0.0
    overall_acc = (correct / total) if total > 0 else 0.0
    rejection_rate = (rejected / total) if total > 0 else 0.0
    premature_rate = (premature / total) if total > 0 else 0.0
    missed_rate = (missed / total) if total > 0 else 0.0

    fps_vals = [1000.0 / max(t, 1e-3) for t in frame_times_ms]
    mean_fps = float(np.mean(fps_vals)) if fps_vals else 0.0
    median_fps = float(np.median(fps_vals)) if fps_vals else 0.0
    p5_fps = float(np.percentile(fps_vals, 5)) if fps_vals else 0.0

    return EvalSummary(
        name=name,
        total_rolls=total,
        detected_rolls=detected,
        accepted_rolls=accepted,
        rejected_rolls=rejected,
        correct_rolls=correct,
        accepted_accuracy=accepted_acc,
        overall_accuracy=overall_acc,
        rejection_rate=rejection_rate,
        premature_rate=premature_rate,
        missed_rate=missed_rate,
        mean_fps=mean_fps,
        median_fps=median_fps,
        p5_fps=p5_fps,
    )


def _evaluate_dataset(
    gt_by_video: Dict[str, List[dict]],
    recordings_dir: Path,
    app_cfg: AppConfig,
    eval_cfg: EvalConfig,
) -> Tuple[List[RollPrediction], List[float]]:
    all_preds: List[RollPrediction] = []
    all_times: List[float] = []
    for video_name, rows in sorted(gt_by_video.items()):
        video_path = recordings_dir / video_name
        preds, times = evaluate_video_rolls(video_path, rows, app_cfg, eval_cfg)
        all_preds.extend(preds)
        all_times.extend(times)
    return all_preds, all_times


def run_ablation_suite(
    csv_path: Path,
    recordings_dir: Path,
    app_cfg: AppConfig,
    reports_dir: Path = Path("reports"),
    settle_frames: int = 10,
    window_size: int = 12,
) -> Tuple[pd.DataFrame, List[RollPrediction]]:
    """Run all ablation configs, sweep confidence thresholds, and export reports."""
    gt_by_video = load_ground_truth(csv_path)
    reports_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        EvalConfig(name="Full Pipeline", settle_frames=settle_frames, window_size=window_size),
        EvalConfig(name="No 3x3 Grid", use_grid_check=False, settle_frames=settle_frames, window_size=window_size),
        EvalConfig(name="Single-Frame", use_majority_vote=False, settle_frames=settle_frames, window_size=window_size),
        EvalConfig(name="Blob Only", use_cc_detector=False, settle_frames=settle_frames, window_size=window_size),
        EvalConfig(name="CC Only", use_blob_detector=False, settle_frames=settle_frames, window_size=window_size),
    ]

    taus = (0.0, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0)
    sweep_configs = [
        EvalConfig(
            name=f"tau={tau:.2f}",
            min_confidence=tau,
            settle_frames=settle_frames,
            window_size=window_size,
        )
        for tau in taus
    ]

    ablation_preds: List[List[RollPrediction]] = [[] for _ in configs]
    ablation_times: List[List[float]] = [[] for _ in configs]
    sweep_preds: List[List[RollPrediction]] = [[] for _ in sweep_configs]
    sweep_times: List[List[float]] = [[] for _ in sweep_configs]

    for video_name, rows in sorted(gt_by_video.items()):
        detections, det_times_ms = _extract_video_detections(recordings_dir / video_name, app_cfg)
        for i, eval_cfg in enumerate(configs):
            preds, times = _evaluate_detections(video_name, detections, det_times_ms, rows, eval_cfg)
            ablation_preds[i].extend(preds)
            ablation_times[i].extend(times)
        for i, sweep_cfg in enumerate(sweep_configs):
            preds, times = _evaluate_detections(video_name, detections, det_times_ms, rows, sweep_cfg)
            sweep_preds[i].extend(preds)
            sweep_times[i].extend(times)

    summaries = [
        asdict(summarize_predictions(eval_cfg.name, ablation_preds[i], ablation_times[i]))
        for i, eval_cfg in enumerate(configs)
    ]
    full_predictions = ablation_preds[0]

    ablation_df = pd.DataFrame(summaries)
    ablation_df.to_csv(reports_dir / "ablation_table.csv", index=False)

    # Confidence threshold sweep for Accuracy-Rejection curve
    curve_rows = []
    for i, tau in enumerate(taus):
        s = summarize_predictions(sweep_configs[i].name, sweep_preds[i], sweep_times[i])
        curve_rows.append(
            {
                "min_confidence": tau,
                "accepted_accuracy": s.accepted_accuracy,
                "rejection_rate": s.rejection_rate,
            }
        )
    curve_df = pd.DataFrame(curve_rows)

    save_confusion_matrix(full_predictions, reports_dir / "confusion_matrix.png")
    save_accuracy_rejection_curve(curve_df, reports_dir / "accuracy_rejection_curve.png")
    save_ablation_chart(ablation_df, reports_dir / "ablation_comparison.png")
    save_failure_gallery(full_predictions, reports_dir / "failure_gallery.png")

    return ablation_df, full_predictions


def generate_synthetic_eval_dataset(
    output_dir: Path,
    faces: Sequence[int] = (1, 2, 3, 4, 5, 6),
    include_glare_roll: bool = True,
) -> Tuple[Path, Path, AppConfig]:
    """Create a synthetic multi-roll .mp4 clip and matching ground_truth.csv."""
    recordings_dir = output_dir / "recordings"
    recordings_dir.mkdir(parents=True, exist_ok=True)
    video_path = recordings_dir / "synthetic_eval.mp4"
    csv_path = output_dir / "ground_truth.csv"

    w, h, fps = 1280, 720, 30.0
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    logger = GroundTruthLogger(csv_path)

    pip_layouts = {
        1: [(0, 0)],
        2: [(-22, -22), (22, 22)],
        3: [(-22, -22), (0, 0), (22, 22)],
        4: [(-22, -22), (22, -22), (-22, 22), (22, 22)],
        5: [(-22, -22), (22, -22), (0, 0), (-22, 22), (22, 22)],
        6: [(-22, -24), (-22, 0), (-22, 24), (22, -24), (22, 0), (22, 24)],
    }

    def draw_die(cx: int, cy: int, face: int, extra_glare: bool = False) -> np.ndarray:
        frame = np.full((h, w, 3), 28, dtype=np.uint8)
        half = 45
        cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), (238, 238, 238), -1)
        for dx, dy in pip_layouts[face]:
            cv2.circle(frame, (cx + dx, cy + dy), 6, (25, 25, 25), -1)
        if extra_glare:
            cv2.circle(frame, (cx, cy - 24), 6, (25, 25, 25), -1)
        return frame

    frame_idx = 0
    roll_list = list(faces) + ([4] if include_glare_roll else [])
    for r_idx, face in enumerate(roll_list, start=1):
        is_glare = include_glare_roll and (r_idx == len(roll_list))
        # Moving phase (8 frames)
        for step in range(8):
            writer.write(draw_die(420 + step * 24, 350, face, extra_glare=is_glare))
            frame_idx += 1
        # Settled phase (26 frames)
        for _ in range(26):
            writer.write(draw_die(612, 350, face, extra_glare=is_glare))
            frame_idx += 1
        logger.log_roll(video_path, face, frame_idx=frame_idx - 1, roll_index=r_idx)
        # Pickup / blank tray gap (6 frames)
        for _ in range(6):
            writer.write(np.full((h, w, 3), 28, dtype=np.uint8))
            frame_idx += 1

    writer.release()
    cfg = AppConfig(roi=ROIConfig(x=200, y=100, width=800, height=500), detection_scale=0.5)
    return csv_path, recordings_dir, cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Step 8 Evaluation & Ablation Benchmark")
    parser.add_argument("--csv", type=Path, default=Path("data/ground_truth.csv"))
    parser.add_argument("--recordings", type=Path, default=Path("data/recordings"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CALIBRATION_PATH)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--settle-frames", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=12)
    parser.add_argument("--demo-synthetic", action="store_true", help="Run on a generated synthetic dataset")
    args = parser.parse_args()

    if args.demo_synthetic:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, rec_dir, app_cfg = generate_synthetic_eval_dataset(Path(tmp))
            df, _ = run_ablation_suite(
                csv_path,
                rec_dir,
                app_cfg,
                reports_dir=args.reports,
                settle_frames=args.settle_frames,
                window_size=args.window_size,
            )
    else:
        app_cfg = load_config(args.config)
        df, _ = run_ablation_suite(
            args.csv,
            args.recordings,
            app_cfg,
            reports_dir=args.reports,
            settle_frames=args.settle_frames,
            window_size=args.window_size,
        )

    print(df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
