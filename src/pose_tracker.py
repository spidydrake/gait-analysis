from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TextIO, Union

import cv2
import mediapipe as mp


POSE_LANDMARK_NAMES = tuple(mp.solutions.pose.PoseLandmark.__members__.keys())
DEFAULT_CONFIG_PATH = Path("config/camera.json")
DEFAULTS = {
    "source": 0,
    "width": 1280,
    "height": 720,
    "fps": 30,
    "model_complexity": 1,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "no_display": False,
    "output": None,
    "log_csv": None,
}


def parse_source(value: str) -> Union[int, str]:
    return int(value) if value.isdigit() else value


def normalize_source(value: Union[int, str]) -> Union[int, str]:
    return parse_source(value) if isinstance(value, str) else value


def normalize_path(value: Optional[Union[str, Path]]) -> Optional[Path]:
    if value in (None, ""):
        return None
    return Path(value)


def load_config_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")

    return data


def build_runtime_config(args: argparse.Namespace) -> TrackerConfig:
    config_path = Path(args.config)
    file_config = load_config_file(config_path)
    merged = DEFAULTS | file_config

    overrides = {
        "source": args.source,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "model_complexity": args.model_complexity,
        "min_detection_confidence": args.min_detection_confidence,
        "min_tracking_confidence": args.min_tracking_confidence,
        "no_display": args.no_display,
        "output": args.output,
        "log_csv": args.log_csv,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    return TrackerConfig(
        source=normalize_source(merged["source"]),
        width=int(merged["width"]),
        height=int(merged["height"]),
        fps=int(merged["fps"]),
        model_complexity=int(merged["model_complexity"]),
        min_detection_confidence=float(merged["min_detection_confidence"]),
        min_tracking_confidence=float(merged["min_tracking_confidence"]),
        no_display=bool(merged["no_display"]),
        output=normalize_path(merged["output"]),
        log_csv=normalize_path(merged["log_csv"]),
    )


def build_csv_header() -> list[str]:
    header = ["timestamp", "frame", "fps"]
    for name in POSE_LANDMARK_NAMES:
        key = name.lower()
        header.extend(
            [
                f"{key}_x",
                f"{key}_y",
                f"{key}_z",
                f"{key}_visibility",
            ]
        )
    return header


@dataclass
class TrackerConfig:
    source: Union[int, str]
    width: int
    height: int
    fps: int
    model_complexity: int
    min_detection_confidence: float
    min_tracking_confidence: float
    no_display: bool
    output: Optional[Path]
    log_csv: Optional[Path]


class CsvLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=build_csv_header())
        self._writer.writeheader()

    def write(self, frame_index: int, fps: float, timestamp: float, landmarks) -> None:
        row = {
            "timestamp": timestamp,
            "frame": frame_index,
            "fps": fps,
        }
        for name, landmark in zip(POSE_LANDMARK_NAMES, landmarks):
            key = name.lower()
            row[f"{key}_x"] = landmark.x
            row[f"{key}_y"] = landmark.y
            row[f"{key}_z"] = landmark.z
            row[f"{key}_visibility"] = landmark.visibility
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()


class PoseTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=config.model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._drawing = mp.solutions.drawing_utils
        self._drawing_styles = mp.solutions.drawing_styles
        self._capture = self._open_capture()
        self._video_writer = self._open_writer()
        self._csv_logger = CsvLogger(config.log_csv) if config.log_csv else None
        self._frame_index = 0
        self._last_frame_time: Optional[float] = None
        self._fps = 0.0
        self._target_radius = 14
        self._target_center: Optional[tuple[int, int]] = None
        self._target_grabbed = False

    def _open_capture(self) -> cv2.VideoCapture:
        capture = cv2.VideoCapture(self.config.source)
        if isinstance(self.config.source, int):
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open source: {self.config.source}")
        return capture

    def _open_writer(self) -> Optional[cv2.VideoWriter]:
        if not self.config.output:
            return None

        self.config.output.parent.mkdir(parents=True, exist_ok=True)
        frame_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.width
        frame_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.height
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = float(self.config.fps)

        writer = cv2.VideoWriter(
            str(self.config.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Unable to create output video: {self.config.output}")
        return writer

    def _update_fps(self, now: float) -> None:
        if self._last_frame_time is not None:
            elapsed = now - self._last_frame_time
            if elapsed > 0:
                self._fps = 1.0 / elapsed
        self._last_frame_time = now

    def _get_right_hand_position(self, landmarks, frame_shape) -> Optional[tuple[int, int]]:
        frame_height, frame_width = frame_shape[:2]
        landmark_order = (
            self._mp_pose.PoseLandmark.RIGHT_INDEX,
            self._mp_pose.PoseLandmark.RIGHT_WRIST,
        )
        for landmark_id in landmark_order:
            landmark = landmarks[landmark_id]
            if getattr(landmark, "visibility", 1.0) < 0.5:
                continue
            x = int(landmark.x * frame_width)
            y = int(landmark.y * frame_height)
            if 0 <= x < frame_width and 0 <= y < frame_height:
                return x, y
        return None

    def _update_target_circle(self, hand_position: Optional[tuple[int, int]], frame_shape) -> None:
        frame_height, frame_width = frame_shape[:2]
        if self._target_center is None:
            self._target_center = (frame_width // 2, frame_height // 2)

        if hand_position is None:
            self._target_grabbed = False
            return

        if not self._target_grabbed:
            distance = math.dist(hand_position, self._target_center)
            if distance <= self._target_radius + 18:
                self._target_grabbed = True

        if self._target_grabbed:
            x = max(self._target_radius, min(frame_width - self._target_radius, hand_position[0]))
            y = max(self._target_radius, min(frame_height - self._target_radius, hand_position[1]))
            self._target_center = (x, y)

    def _draw_target_circle(self, frame) -> None:
        if self._target_center is None:
            return
        cv2.circle(frame, self._target_center, self._target_radius, (0, 255, 0), -1)
        cv2.circle(frame, self._target_center, self._target_radius + 2, (255, 255, 255), 1)

    def _draw_overlay(self, frame, tracked: bool) -> None:
        status = "Tracking" if tracked else "No pose detected"
        color = (0, 220, 0) if tracked else (0, 0, 255)
        lines = [
            f"FPS: {self._fps:.1f}",
            f"Frame: {self._frame_index}",
            f"Status: {status}",
        ]
        y = 28
        for line in lines:
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 28

    def run(self) -> int:
        window_name = "MediaPipe Pose Tracker"
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break

            self._frame_index += 1
            now = time.time()
            self._update_fps(now)

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self._pose.process(rgb_frame)
            tracked = result.pose_landmarks is not None

            if tracked:
                hand_position = self._get_right_hand_position(result.pose_landmarks.landmark, frame.shape)
                self._update_target_circle(hand_position, frame.shape)
                self._drawing.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    self._mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self._drawing_styles.get_default_pose_landmarks_style(),
                )
                if self._csv_logger is not None:
                    self._csv_logger.write(
                        frame_index=self._frame_index,
                        fps=self._fps,
                        timestamp=now,
                        landmarks=result.pose_landmarks.landmark,
                    )
            else:
                self._update_target_circle(None, frame.shape)

            self._draw_target_circle(frame)
            self._draw_overlay(frame, tracked=tracked)

            if self._video_writer is not None:
                self._video_writer.write(frame)

            if not self.config.no_display:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

        return 0

    def close(self) -> None:
        self._pose.close()
        self._capture.release()
        if self._video_writer is not None:
            self._video_writer.release()
        if self._csv_logger is not None:
            self._csv_logger.close()
        cv2.destroyAllWindows()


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
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save an annotated MP4 video.")
    parser.add_argument("--log-csv", type=Path, default=None, help="Optional path to save per-frame landmarks as CSV.")
    parser.add_argument("--no-display", action="store_true", default=None, help="Run without opening a preview window.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = build_runtime_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    tracker = PoseTracker(config)
    try:
        return tracker.run()
    finally:
        tracker.close()


if __name__ == "__main__":
    raise SystemExit(main())
