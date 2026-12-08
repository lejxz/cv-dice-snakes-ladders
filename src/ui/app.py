"""Unified OpenCV + PyGame Snakes and Ladders application."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.acquisition.camera import VideoStream
from src.config import DEFAULT_CALIBRATION_PATH, AppConfig, ROIConfig, load_config
from src.game.board import LADDERS, SNAKES, SnakesAndLaddersGame, square_to_grid
from src.vision.die_detector import DieDetection, detect_die
from src.vision.pip_detector import PipDetection, detect_pips
from src.vision.preprocessing import preprocess_frame
from src.vision.roll_tracker import RollTracker
from src.vision.verifier import FrameVerdict, RollResult, RollVoter, verify_frame

PLAYER_COLORS: Tuple[Tuple[int, int, int], ...] = (
    (66, 135, 245),   # Blue
    (235, 87, 87),    # Red
    (46, 204, 113),   # Green
    (242, 180, 50),   # Amber
)

PLAYER_COLOR_NAMES: Tuple[str, ...] = ("Blue", "Red", "Green", "Amber")


@dataclass
class FrameContext:
    """Per-frame vision + game state used for HUD annotation."""

    roi: ROIConfig
    tracker_state: str
    stable_count: int
    detection: Optional[DieDetection]
    pip_detection: Optional[PipDetection]
    verdict: Optional[FrameVerdict]
    last_result: Optional[RollResult]
    status_text: str
    paused: bool


class VisionDiceController:
    """Coordinates Steps 2–6 vision pipeline with SnakesAndLaddersGame."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        game: Optional[SnakesAndLaddersGame] = None,
        settle_frames: int = 10,
        window_size: int = 12,
        min_confidence: float = 0.70,
    ) -> None:
        self.config = config or AppConfig()
        self.game = game or SnakesAndLaddersGame(num_players=2)
        self.tracker = RollTracker(settle_frames=settle_frames)
        self.voter = RollVoter(window_size=window_size, min_confidence=min_confidence)
        self.paused: bool = False
        self.last_result: Optional[RollResult] = None
        self.status_text: str = f"Player {self.game.current_player + 1}: Roll the die"

    def manual_roll(self, value: int) -> None:
        """Apply a manual roll override (keys 1-6)."""
        if self.game.winner is not None:
            return
        move = self.game.roll(value, source="manual")
        self.tracker.mark_done()
        self.voter.reset()
        self.last_result = RollResult(value=value, confidence=1.0, accepted=True, total_frames=1, support_frames=1)
        self.status_text = self._format_move_status(move, prefix=f"Manual {value}")

    def undo(self) -> None:
        """Undo the last game move."""
        undone = self.game.undo()
        self.status_text = (
            f"Undid P{undone.player_idx + 1} roll {undone.roll} -> P{self.game.current_player + 1}'s turn"
            if undone is not None
            else "Nothing to undo"
        )

    def reset_game(self) -> None:
        """Reset board and vision roll latch."""
        self.game.reset()
        self.tracker.reset()
        self.voter.reset()
        self.last_result = None
        self.status_text = "Game reset -> Player 1: Roll the die"

    def toggle_pause(self) -> None:
        """Pause or resume automatic vision reading."""
        self.paused = not self.paused
        self.status_text = "PAUSED (SPACE to resume)" if self.paused else f"Player {self.game.current_player + 1}: Roll the die"

    def _format_move_status(self, move, prefix: str) -> str:
        p = move.player_idx + 1
        if move.event == "win":
            return f"{prefix} -> Player {p} WINS at 100!"
        if move.event == "ladder":
            return f"{prefix} -> P{p} ladder {move.landed_pos}->{move.end_pos}"
        if move.event == "snake":
            return f"{prefix} -> P{p} snake {move.landed_pos}->{move.end_pos}"
        if move.bonus_turn:
            return f"{prefix} -> P{p} to {move.end_pos} (Bonus roll!)"
        return f"{prefix} -> P{p} to {move.end_pos}"

    def process_frame(self, frame: np.ndarray) -> FrameContext:
        """Run Steps 2–6 on a BGR frame and advance the game on verified rolls."""
        h, w = frame.shape[:2]
        roi = self.config.roi.clamp(w, h)

        if self.paused or self.game.winner is not None:
            return FrameContext(
                roi=roi,
                tracker_state=self.tracker.state,
                stable_count=self.tracker.stable_count,
                detection=None,
                pip_detection=None,
                verdict=None,
                last_result=self.last_result,
                status_text=self.status_text,
                paused=self.paused,
            )

        prep = preprocess_frame(frame, roi=roi, scale=self.config.detection_scale)
        detection = detect_die(prep)
        prev_state = self.tracker.state
        state = self.tracker.update(detection)

        if prev_state == "SETTLED" and state != "SETTLED":
            self.voter.reset()
        if state in ("IDLE", "MOVING"):
            self.last_result = None

        pip_det: Optional[PipDetection] = None
        verdict: Optional[FrameVerdict] = None

        if state == "SETTLED" and detection is not None:
            pip_det = detect_pips(detection.face_gray)
            verdict = verify_frame(pip_det)
            result = self.voter.add(verdict)
            if result is not None:
                self.last_result = result
                self.tracker.mark_done()
                self.voter.reset()
                if result.accepted and result.value is not None:
                    move = self.game.roll(result.value, source="vision")
                    conf_pct = int(round(result.confidence * 100))
                    self.status_text = self._format_move_status(
                        move, prefix=f"Die: {result.value} ({conf_pct}%)"
                    )
                else:
                    self.status_text = "Uncertain Read -> Please Re-Roll"

        return FrameContext(
            roi=roi,
            tracker_state=state,
            stable_count=self.tracker.stable_count,
            detection=detection,
            pip_detection=pip_det,
            verdict=verdict,
            last_result=self.last_result,
            status_text=self.status_text,
            paused=self.paused,
        )


def _box_color(ctx: FrameContext) -> Tuple[int, int, int]:
    """BGR color for rotated die box: Yellow=Moving, Cyan=Settling, Green=Verified, Red=Uncertain."""
    if ctx.tracker_state == "DONE":
        if ctx.last_result is not None and ctx.last_result.accepted:
            return (0, 220, 0)
        return (0, 0, 230)
    if ctx.tracker_state == "SETTLED" or (ctx.tracker_state == "MOVING" and ctx.stable_count > 0):
        return (230, 220, 0)
    return (0, 220, 255)


def annotate_camera_frame(frame: np.ndarray, ctx: FrameContext, fps: float) -> np.ndarray:
    """Overlay ROI, color-coded die box, 120x120 face inset, status banner, and FPS."""
    vis = frame.copy()
    h, w = vis.shape[:2]
    c = ctx.roi
    cv2.rectangle(vis, (c.x, c.y), (c.x + c.width, c.y + c.height), (90, 180, 110), 2)

    if ctx.detection is not None:
        pts_full = ctx.detection.box_points_roi.copy()
        pts_full[:, 0] += c.x
        pts_full[:, 1] += c.y
        cv2.polylines(vis, [pts_full], True, _box_color(ctx), 3, cv2.LINE_AA)

        # 120x120 upright face inset in top-right corner
        face = cv2.cvtColor(ctx.detection.face_gray, cv2.COLOR_GRAY2BGR)
        fh, fw = face.shape[:2]
        for k in (1, 2):
            cv2.line(face, (fw * k // 3, 0), (fw * k // 3, fh), (110, 110, 110), 1)
            cv2.line(face, (0, fh * k // 3), (fw, fh * k // 3), (110, 110, 110), 1)
        if ctx.pip_detection is not None:
            for px, py in ctx.pip_detection.blob_centers:
                cv2.circle(face, (int(round(px)), int(round(py))), 4, (0, 220, 0), 2)

        pad = 12
        if w >= fw + pad and h >= fh + 60:
            x0, y0 = w - fw - pad, 56
            vis[y0 : y0 + fh, x0 : x0 + fw] = face
            cv2.rectangle(vis, (x0, y0), (x0 + fw, y0 + fh), (230, 230, 230), 1)

    cv2.rectangle(vis, (0, 0), (w, 46), (25, 25, 30), -1)
    cv2.putText(vis, ctx.status_text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f"FPS: {fps:4.1f} | {ctx.tracker_state}", (w - 230, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(vis, "[1-6] Override | [U] Undo | [R] Reset | [SPACE] Pause | [Q] Quit", (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
    return vis


def draw_board_panel(surface, game: SnakesAndLaddersGame, rect) -> None:
    """Render the 10x10 Snakes and Ladders board, snakes/ladders, tokens, and roll log."""
    import pygame

    bx, by, bw, bh = rect
    board_size = min(bw - 24, bh - 120)
    ox = bx + (bw - board_size) // 2
    oy = by + 16
    cell = board_size / 10.0

    font_num = pygame.font.SysFont("sans", max(11, int(cell * 0.28)))
    font_ui = pygame.font.SysFont("sans", 16)

    def cell_center(sq: int) -> Tuple[int, int]:
        r, c = square_to_grid(sq)
        return int(ox + (c + 0.5) * cell), int(oy + (r + 0.5) * cell)

    for sq in range(1, 101):
        r, c = square_to_grid(sq)
        x0, y0 = int(ox + c * cell), int(oy + r * cell)
        fill = (242, 240, 232) if (r + c) % 2 == 0 else (218, 226, 232)
        if sq in LADDERS:
            fill = (205, 238, 210)
        elif sq in SNAKES:
            fill = (245, 210, 210)
        pygame.draw.rect(surface, fill, (x0, y0, int(cell) + 1, int(cell) + 1))
        pygame.draw.rect(surface, (160, 165, 170), (x0, y0, int(cell) + 1, int(cell) + 1), 1)
        txt = font_num.render(str(sq), True, (60, 65, 70))
        surface.blit(txt, (x0 + 3, y0 + 2))

    for start, end in LADDERS.items():
        pygame.draw.line(surface, (34, 150, 74), cell_center(start), cell_center(end), 4)
    for start, end in SNAKES.items():
        pygame.draw.line(surface, (200, 60, 60), cell_center(start), cell_center(end), 4)

    offsets = [(-7, -7), (7, -7), (-7, 7), (7, 7)]
    radius = max(7, int(cell * 0.22))
    for idx, pos in enumerate(game.positions):
        cx, cy = cell_center(pos)
        dx, dy = offsets[idx % len(offsets)] if game.num_players > 1 else (0, 0)
        color = PLAYER_COLORS[idx % len(PLAYER_COLORS)]
        pygame.draw.circle(surface, color, (cx + dx, cy + dy), radius)
        pygame.draw.circle(surface, (20, 20, 20), (cx + dx, cy + dy), radius, 2)

    info_y = oy + board_size + 14
    active_idx = game.winner if game.winner is not None else game.current_player
    active_color_name = PLAYER_COLOR_NAMES[active_idx % len(PLAYER_COLOR_NAMES)]
    turn_msg = (
        f"Winner: Player {game.winner + 1} ({active_color_name})!"
        if game.winner is not None
        else f"Turn: Player {game.current_player + 1} ({active_color_name})"
    )
    surface.blit(font_ui.render(turn_msg, True, (240, 240, 240)), (ox, info_y))

    recent = game.history[-3:]
    log_str = " | ".join(f"P{m.player_idx + 1}:{m.roll}->{m.end_pos}" for m in recent) or "No rolls yet"
    surface.blit(font_ui.render(f"History: {log_str}", True, (190, 200, 210)), (ox, info_y + 26))


def run_app(
    source: Optional[str] = None,
    config_path: Path = DEFAULT_CALIBRATION_PATH,
    num_players: int = 2,
    headless: bool = False,
    max_frames: int = 0,
) -> int:
    """Run the unified PyGame Snakes & Ladders + OpenCV camera loop."""
    if headless:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

    import pygame

    cfg = load_config(config_path)
    if source is not None:
        cfg.source = int(source) if source.isdigit() else source

    controller = VisionDiceController(config=cfg, game=SnakesAndLaddersGame(num_players=num_players))

    pygame.init()
    win_w, win_h = 1280, 720
    screen = pygame.display.set_mode((win_w, win_h))
    pygame.display.set_caption("CV Dice Snakes & Ladders")
    clock = pygame.time.Clock()

    frames_seen = 0
    running = True
    try:
        with VideoStream(cfg) as stream:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False
                        elif event.key == pygame.K_SPACE:
                            controller.toggle_pause()
                        elif event.key == pygame.K_u:
                            controller.undo()
                        elif event.key == pygame.K_r:
                            controller.reset_game()
                        elif pygame.K_1 <= event.key <= pygame.K_6:
                            controller.manual_roll(event.key - pygame.K_0)

                item = stream.read()
                if item is None:
                    break
                frame, fps = item
                ctx = controller.process_frame(frame)
                vis = annotate_camera_frame(frame, ctx, fps)

                panel_w = win_w // 2
                vis_resized = cv2.resize(vis, (panel_w, win_h))
                vis_rgb = cv2.cvtColor(vis_resized, cv2.COLOR_BGR2RGB)
                cam_surf = pygame.surfarray.make_surface(np.transpose(vis_rgb, (1, 0, 2)))

                screen.fill((30, 34, 40))
                draw_board_panel(screen, controller.game, (0, 0, panel_w, win_h))
                screen.blit(cam_surf, (panel_w, 0))
                pygame.display.flip()
                clock.tick(cfg.target_fps)

                frames_seen += 1
                if max_frames > 0 and frames_seen >= max_frames:
                    break
    finally:
        pygame.quit()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CV Dice Snakes & Ladders Unified App")
    parser.add_argument("--source", type=str, default=None, help="Camera index, video path, or 'synthetic'")
    parser.add_argument("--config", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Calibration JSON path")
    parser.add_argument("--players", type=int, default=2, help="Number of players (1-4)")
    parser.add_argument("--headless", action="store_true", help="Run with dummy SDL video driver")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)")
    args = parser.parse_args()
    return run_app(
        source=args.source,
        config_path=args.config,
        num_players=args.players,
        headless=args.headless,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    raise SystemExit(main())
