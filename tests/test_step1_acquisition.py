"""Unit and integration tests for Step 1: Configuration, VideoStream, VideoRecorder, and Calibration CLI."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.acquisition.camera import VideoStream, _is_stream_url
from src.acquisition.recorder import GroundTruthLogger, VideoRecorder
from src.config import AppConfig, ROIConfig, load_config, save_config


def test_roi_clamp_and_crop() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi = ROIConfig(x=-50, y=600, width=2000, height=500)
    clamped = roi.clamp(1280, 720)
    assert (clamped.x, clamped.y, clamped.width, clamped.height) == (0, 600, 1280, 120)
    assert roi.crop(frame).shape == (120, 1280, 3)


def test_config_save_and_load(tmp_path: Path) -> None:
    cfg_path = tmp_path / "calibration.json"
    original = AppConfig(
        source="synthetic",
        preferred_width=1920,
        preferred_height=1080,
        target_fps=30,
        roi=ROIConfig(x=100, y=80, width=640, height=480),
    )
    save_config(original, cfg_path)
    assert load_config(cfg_path) == original


def test_synthetic_video_stream_and_fps() -> None:
    cfg = AppConfig(source="synthetic", fallback_width=1280, fallback_height=720, target_fps=30)
    with VideoStream(cfg) as stream:
        assert (stream.width, stream.height) == (1280, 720)
        items = [stream.read() for _ in range(15)]

    assert all(item is not None for item in items)
    first_frame, _ = items[0]  # type: ignore[misc]
    _, last_fps = items[-1]    # type: ignore[misc]
    assert first_frame.shape == (720, 1280, 3)
    assert last_fps > 0.0


def test_recorder_and_video_file_playback(tmp_path: Path) -> None:
    rec = VideoRecorder(output_dir=tmp_path, fps=30.0)
    cfg = AppConfig(source="synthetic", fallback_width=1280, fallback_height=720, target_fps=30)

    with VideoStream(cfg) as stream:
        rec.start(stream.width, stream.height, prefix="test_clip")
        for _ in range(25):
            item = stream.read()
            assert item is not None
            frame, _ = item
            rec.write(frame)
        saved_video = rec.stop()

    assert saved_video is not None and saved_video.exists()
    assert rec.frame_count == 25

    replay_frames = 0
    with VideoStream(AppConfig(source=str(saved_video))) as replay_stream:
        assert (replay_stream.width, replay_stream.height) == (1280, 720)
        while replay_stream.read() is not None:
            replay_frames += 1

    assert replay_frames == 25


def test_calibrate_headless_cli(tmp_path: Path) -> None:
    cmd = [
        sys.executable,
        "-m",
        "src.acquisition.calibrate",
        "--source",
        "synthetic",
        "--headless",
        "--frames",
        "30",
        "--record",
        "--output-dir",
        str(tmp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"CLI failed:\n{result.stderr}"
    assert "Processed 30 frames" in result.stdout
    assert len(list(tmp_path.glob("*.mp4"))) == 1


def test_ground_truth_logger_and_undo(tmp_path: Path) -> None:
    csv_path = tmp_path / "ground_truth.csv"
    clip_a = tmp_path / "roll_01.mp4"
    clip_b = tmp_path / "roll_02.mp4"

    logger = GroundTruthLogger(csv_path)
    assert logger.total_count == 0

    logger.log_roll(clip_a, value=4, frame_idx=45, roll_index=1)
    logger.log_roll(clip_a, value=6, frame_idx=120, roll_index=2)
    logger.log_roll(clip_b, value=2, frame_idx=30, roll_index=1)
    assert logger.total_count == 3

    # Undoing restricted to clip_a should not delete clip_b's latest row
    assert logger.undo_last(clip_a) is None
    assert logger.total_count == 3

    # Undoing clip_b removes its row
    assert logger.undo_last(clip_b) == 2
    assert logger.total_count == 2

    # Re-instantiating counts existing rows accurately
    reloaded = GroundTruthLogger(csv_path)
    assert reloaded.total_count == 2

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["video_file"], r["roll_index"], r["ground_truth"]) for r in rows] == [
        ("roll_01.mp4", "1", "4"),
        ("roll_01.mp4", "2", "6"),
    ]


def test_stream_url_detection_and_missing_file() -> None:
    assert _is_stream_url("http://192.168.1.50:4747/video") is True
    assert _is_stream_url("https://example.com/stream") is True
    assert _is_stream_url("rtsp://127.0.0.1:8554/live") is True
    assert _is_stream_url("data/recordings/clip.mp4") is False

    with pytest.raises(FileNotFoundError):
        VideoStream(AppConfig(source="nonexistent_local_clip.mp4")).open()


def test_video_stream_opens_http_url() -> None:
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.get.side_effect = [1280, 720]
    fake_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))

    with patch("src.acquisition.camera.cv2.VideoCapture", return_value=fake_cap) as mock_vc:
        with VideoStream(AppConfig(source="http://127.0.0.1:4747/video")) as stream:
            assert (stream.width, stream.height) == (1280, 720)
            item = stream.read()
            assert item is not None
            frame, _ = item
            assert frame.shape == (720, 1280, 3)
            assert stream.lock_camera_controls() == {}

    mock_vc.assert_called_once_with("http://127.0.0.1:4747/video")


def test_config_loads_legacy_json_without_backend_or_fourcc(tmp_path: Path) -> None:
    cfg_path = tmp_path / "legacy_calibration.json"
    cfg_path.write_text(
        json.dumps({"source": 1, "roi": {"x": 10, "y": 20, "width": 300, "height": 200}}),
        encoding="utf-8",
    )
    loaded = load_config(cfg_path)
    assert loaded.source == 1
    assert loaded.backend == "auto"
    assert loaded.fourcc is None
    assert loaded.roi == ROIConfig(x=10, y=20, width=300, height=200)
