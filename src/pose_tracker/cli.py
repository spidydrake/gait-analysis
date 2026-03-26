from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .app import PoseTrackerApp
from .config import DEFAULT_CONFIG_PATH, build_runtime_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track a human pose from a webcam or video with MediaPipe.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to a JSON camera config file. Default: config/camera.json",
    )
    parser.add_argument("--source", default=None, help="Camera index or video path.")
    parser.add_argument("--width", type=int, default=None, help="Requested capture width for webcam input.")
    parser.add_argument("--height", type=int, default=None, help="Requested capture height for webcam input.")
    parser.add_argument("--fps", type=int, default=None, help="Requested capture FPS for webcam input.")
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="MediaPipe pose model complexity.",
    )
    parser.add_argument(
        "--min-detection-confidence",
        type=float,
        default=None,
        help="Minimum confidence for initial pose detection.",
    )
    parser.add_argument(
        "--min-tracking-confidence",
        type=float,
        default=None,
        help="Minimum confidence for pose tracking across frames.",
    )
    parser.add_argument(
        "--flip-camera",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mirror the camera horizontally before tracking and drawing.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save an annotated MP4 video.")
    parser.add_argument(
        "--no-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run without opening a preview window.",
    )
    parser.add_argument("--circle-radius", type=int, default=None, help="Physics circle radius in pixels.")
    parser.add_argument("--circle-weight", type=float, default=None, help="Physics circle weight or mass.")
    parser.add_argument("--circle-gravity", type=float, default=None, help="Downward gravity force for the circle.")
    parser.add_argument("--circle-bounciness", type=float, default=None, help="Bounce factor for frame collisions.")
    parser.add_argument("--hand-interaction-radius", type=int, default=None, help="Hand collider radius in pixels.")
    parser.add_argument("--hand-push-strength", type=float, default=None, help="Impulse strength applied by hands.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = build_runtime_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    app = PoseTrackerApp(config)
    try:
        return app.run()
    finally:
        app.close()
