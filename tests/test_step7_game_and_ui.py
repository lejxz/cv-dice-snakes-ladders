"""Unit and headless integration tests for Step 7: Game Engine & Unified UI."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.config import AppConfig, ROIConfig
from src.game.board import SnakesAndLaddersGame, square_to_grid
from src.ui.app import VisionDiceController, annotate_camera_frame, run_app


def _make_static_die_frame(pips: int = 5) -> np.ndarray:
    frame = np.full((720, 1280, 3), 28, dtype=np.uint8)
    cx, cy, half = 600, 350, 45
    cv2.rectangle(frame, (cx - half, cy - half), (cx + half, cy + half), (238, 238, 238), -1)
    offsets = {
        1: [(0, 0)],
        2: [(-22, -22), (22, 22)],
        3: [(-22, -22), (0, 0), (22, 22)],
        4: [(-22, -22), (22, -22), (-22, 22), (22, 22)],
        5: [(-22, -22), (22, -22), (0, 0), (-22, 22), (22, 22)],
        6: [(-22, -24), (-22, 0), (-22, 24), (22, -24), (22, 0), (22, 24)],
    }[pips]
    for dx, dy in offsets:
        cv2.circle(frame, (cx + dx, cy + dy), 6, (25, 25, 25), -1)
    return frame


def test_square_to_grid_serpentine_corners() -> None:
    assert square_to_grid(1) == (9, 0)
    assert square_to_grid(10) == (9, 9)
    assert square_to_grid(11) == (8, 9)
    assert square_to_grid(20) == (8, 0)
    assert square_to_grid(91) == (0, 9)
    assert square_to_grid(100) == (0, 0)

    with pytest.raises(ValueError):
        square_to_grid(0)


def test_game_ladders_snakes_bonus_and_undo() -> None:
    game = SnakesAndLaddersGame(num_players=2)

    # Player 1 rolls 3 -> 1+3=4 -> ladder to 14
    m1 = game.roll(3)
    assert m1.event == "ladder"
    assert game.positions[0] == 14
    assert game.current_player == 1

    # Player 2 rolls 6 -> 1+6=7, bonus turn stays on Player 2
    m2 = game.roll(6)
    assert m2.bonus_turn is True
    assert game.positions[1] == 7
    assert game.current_player == 1

    # Player 2 rolls 3 -> 7+3=10, turn passes to Player 1
    game.roll(3)
    assert game.current_player == 0

    # Player 1 rolls 3 -> 14+3=17 -> snake to 7
    m4 = game.roll(3)
    assert m4.event == "snake"
    assert game.positions[0] == 7

    # Undo restores Player 1 back to 14
    game.undo()
    assert game.positions[0] == 14
    assert game.current_player == 0


def test_exact_100_bounce_and_win() -> None:
    game = SnakesAndLaddersGame(num_players=1)
    game.positions[0] = 98

    # 98 + 5 = 103 -> bounces to 97
    bounce = game.roll(5)
    assert bounce.event == "bounce"
    assert game.positions[0] == 97
    assert game.winner is None

    # 97 + 3 = 100 -> win
    win = game.roll(3)
    assert win.event == "win"
    assert game.positions[0] == 100
    assert game.winner == 0


def test_vision_controller_advances_game_and_annotates() -> None:
    cfg = AppConfig(roi=ROIConfig(x=200, y=100, width=800, height=500), detection_scale=0.5)
    controller = VisionDiceController(
        config=cfg,
        game=SnakesAndLaddersGame(num_players=2),
        settle_frames=3,
        window_size=4,
        min_confidence=0.75,
    )
    frame = _make_static_die_frame(pips=5)

    ctx = None
    for _ in range(7):
        ctx = controller.process_frame(frame)

    assert ctx is not None
    assert controller.game.positions[0] == 6  # 1 + 5
    assert controller.game.current_player == 1
    assert controller.tracker.state == "DONE"

    vis = annotate_camera_frame(frame, ctx, fps=30.0)
    assert vis.shape == frame.shape


def test_headless_pygame_app_smoke() -> None:
    rc = run_app(source="synthetic", num_players=2, headless=True, max_frames=20)
    assert rc == 0
