"""Unified UI package for live camera HUD and Snakes and Ladders board."""

from src.ui.app import FrameContext, VisionDiceController, annotate_camera_frame, run_app

__all__ = [
    "FrameContext",
    "VisionDiceController",
    "annotate_camera_frame",
    "run_app",
]
