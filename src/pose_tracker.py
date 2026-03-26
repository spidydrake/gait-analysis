from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TextIO

import cv2
import mediapipe as mp


VideoSource = int | str
POSE_LANDMARK_NAMES = tuple(mp.solutions.pose.PoseLandmark.__members__.keys())
CSV_FIELDNAMES = [
    "timestamp",
    "frame",
    "fps",
    *[
        field
        for name in POSE_LANDMARK_NAMES
        for field in (
            f"{name.lower()}_x",
            f"{name.lower()}_y",
            f"{name.lower()}_z",
            f"{name.lower()}_visibility",
        )
    ],
]
DEFAULT_CONFIG_PATH = Path("config/camera.json")
DEFAULTS = {
    "source": 0,
    "width": 1280,
    "height": 720,
    "fps": 30,
    "model_complexity": 1,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "flip_camera": False,
    "no_display": False,
    "output": None,
    "log_csv": None,
    "circle_radius": 14,
    "circle_weight": 1.5,
    "circle_gravity": 900.0,
    "circle_bounciness": 0.72,
    "hand_interaction_radius": 36,
    "hand_push_strength": 1650.0,
}


def coerce_source(value: object) -> VideoSource:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value) if value.isdigit() else value
    raise ValueError(f"Unsupported source value: {value!r}")


def coerce_path(value: object) -> Optional[Path]:
    if value in (None, ""):
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str):
        return Path(value)
    raise ValueError(f"Unsupported path value: {value!r}")


def load_config_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")

    return data


@dataclass
class TrackerConfig:
    source: VideoSource
    width: int
    height: int
    fps: int
    model_complexity: int
    min_detection_confidence: float
    min_tracking_confidence: float
    flip_camera: bool
    no_display: bool
    output: Optional[Path]
    log_csv: Optional[Path]
    circle_radius: int
    circle_weight: float
    circle_gravity: float
    circle_bounciness: float
    hand_interaction_radius: int
    hand_push_strength: float


def build_runtime_config(args: argparse.Namespace) -> TrackerConfig:
    merged = DEFAULTS | load_config_file(args.config)

    overrides = {
        "source": args.source,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "model_complexity": args.model_complexity,
        "min_detection_confidence": args.min_detection_confidence,
        "min_tracking_confidence": args.min_tracking_confidence,
        "flip_camera": args.flip_camera,
        "no_display": args.no_display,
        "output": args.output,
        "log_csv": args.log_csv,
        "circle_radius": args.circle_radius,
        "circle_weight": args.circle_weight,
        "circle_gravity": args.circle_gravity,
        "circle_bounciness": args.circle_bounciness,
        "hand_interaction_radius": args.hand_interaction_radius,
        "hand_push_strength": args.hand_push_strength,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    return TrackerConfig(
        source=coerce_source(merged["source"]),
        width=int(merged["width"]),
        height=int(merged["height"]),
        fps=int(merged["fps"]),
        model_complexity=int(merged["model_complexity"]),
        min_detection_confidence=float(merged["min_detection_confidence"]),
        min_tracking_confidence=float(merged["min_tracking_confidence"]),
        flip_camera=bool(merged["flip_camera"]),
        no_display=bool(merged["no_display"]),
        output=coerce_path(merged["output"]),
        log_csv=coerce_path(merged["log_csv"]),
        circle_radius=int(merged["circle_radius"]),
        circle_weight=float(merged["circle_weight"]),
        circle_gravity=float(merged["circle_gravity"]),
        circle_bounciness=float(merged["circle_bounciness"]),
        hand_interaction_radius=int(merged["hand_interaction_radius"]),
        hand_push_strength=float(merged["hand_push_strength"]),
    )


@dataclass
class TargetCircle:
    radius: int
    weight: float
    gravity: float
    bounciness: float
    hand_interaction_radius: int
    hand_push_strength: float
    center: Optional[tuple[float, float]] = None
    velocity: tuple[float, float] = (0.0, 0.0)

    def update(self, hand_positions: list[tuple[int, int]], frame_shape, dt: float) -> None:
        frame_height, frame_width = frame_shape[:2]
        if self.center is None:
            self.center = (frame_width / 2.0, frame_height / 2.0)

        cx, cy = self.center
        vx, vy = self.velocity
        dt = max(1.0 / 240.0, min(dt, 0.05))

        vy += (self.gravity / max(self.weight, 0.1)) * dt

        for hand_x, hand_y in hand_positions:
            dx = cx - hand_x
            dy = cy - hand_y
            distance = math.hypot(dx, dy)
            min_distance = self.radius + self.hand_interaction_radius
            if distance == 0:
                dx, dy, distance = 1.0, 0.0, 1.0
            if distance > min_distance:
                continue

            nx = dx / distance
            ny = dy / distance
            penetration = min_distance - distance
            cx += nx * penetration
            cy += ny * penetration

            impulse = (penetration * self.hand_push_strength) / max(self.weight, 0.1)
            vx += nx * impulse * dt
            vy += ny * impulse * dt

        cx += vx * dt
        cy += vy * dt

        min_x = float(self.radius)
        max_x = float(frame_width - self.radius)
        min_y = float(self.radius)
        max_y = float(frame_height - self.radius)

        if cx < min_x:
            cx = min_x
            vx = abs(vx) * self.bounciness
        elif cx > max_x:
            cx = max_x
            vx = -abs(vx) * self.bounciness

        if cy < min_y:
            cy = min_y
            vy = abs(vy) * self.bounciness
        elif cy > max_y:
            cy = max_y
            vy = -abs(vy) * self.bounciness

        vx *= 0.995
        vy *= 0.995
        self.center = (cx, cy)
        self.velocity = (vx, vy)

    def draw(self, frame) -> None:
        if self.center is None:
            return
        center = (int(round(self.center[0])), int(round(self.center[1])))
        cv2.circle(frame, center, self.radius, (0, 255, 0), -1)
        cv2.circle(frame, center, self.radius + 2, (255, 255, 255), 1)


class CsvLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file: TextIO = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDNAMES)
        self._writer.writeheader()

    def write(self, frame_index: int, fps: float, timestamp: float, landmarks) -> None:
        row = {"timestamp": timestamp, "frame": frame_index, "fps": fps}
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
        self._target_circle = TargetCircle(
            radius=config.circle_radius,
            weight=config.circle_weight,
            gravity=config.circle_gravity,
            bounciness=config.circle_bounciness,
            hand_interaction_radius=config.hand_interaction_radius,
            hand_push_strength=config.hand_push_strength,
        )
        self._frame_index = 0
        self._last_frame_time: Optional[float] = None
        self._fps = 0.0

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
        if self.config.output is None:
            return None

        self.config.output.parent.mkdir(parents=True, exist_ok=True)
        frame_width = int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or self.config.width
        frame_height = int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or self.config.height
        fps = self._capture.get(cv2.CAP_PROP_FPS) or float(self.config.fps)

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
        self._dt = 1.0 / 60.0
        if self._last_frame_time is not None:
            elapsed = now - self._last_frame_time
            if elapsed > 0:
                self._fps = 1.0 / elapsed
                self._dt = elapsed
        self._last_frame_time = now

    def _get_hand_position(self, landmarks, frame_shape, primary_landmark, fallback_landmark) -> Optional[tuple[int, int]]:
        frame_height, frame_width = frame_shape[:2]
        for landmark_id in (primary_landmark, fallback_landmark):
            landmark = landmarks[landmark_id]
            if getattr(landmark, "visibility", 1.0) < 0.5:
                continue
            x = int(landmark.x * frame_width)
            y = int(landmark.y * frame_height)
            if 0 <= x < frame_width and 0 <= y < frame_height:
                return x, y
        return None

    def _get_hand_positions(self, landmarks, frame_shape) -> list[tuple[int, int]]:
        hands: list[tuple[int, int]] = []
        for primary, fallback in (
            (self._mp_pose.PoseLandmark.LEFT_INDEX, self._mp_pose.PoseLandmark.LEFT_WRIST),
            (self._mp_pose.PoseLandmark.RIGHT_INDEX, self._mp_pose.PoseLandmark.RIGHT_WRIST),
        ):
            hand = self._get_hand_position(landmarks, frame_shape, primary, fallback)
            if hand is not None:
                hands.append(hand)
        return hands

    def _draw_overlay(self, frame, tracked: bool) -> None:
        color = (0, 220, 0) if tracked else (0, 0, 255)
        lines = [
            f"FPS: {self._fps:.1f}",
            f"Frame: {self._frame_index}",
            f"Status: {'Tracking' if tracked else 'No pose detected'}",
            f"Circle weight: {self.config.circle_weight:.1f}",
        ]
        y = 28
        for line in lines:
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 28

    def _process_frame(self, frame, timestamp: float) -> None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb_frame)
        landmarks = result.pose_landmarks.landmark if result.pose_landmarks else None

        hand_positions = self._get_hand_positions(landmarks, frame.shape) if landmarks else []
        self._target_circle.update(hand_positions, frame.shape, self._dt)

        if landmarks is not None:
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
                    timestamp=timestamp,
                    landmarks=landmarks,
                )

        self._target_circle.draw(frame)
        self._draw_overlay(frame, tracked=landmarks is not None)

    def run(self) -> int:
        window_name = "MediaPipe Pose Tracker"
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break

            self._frame_index += 1
            now = time.time()
            self._update_fps(now)
            if self.config.flip_camera:
                frame = cv2.flip(frame, 1)
            self._process_frame(frame, now)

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
    parser.add_argument(
        "--flip-camera",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Mirror the camera horizontally before tracking and drawing.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional path to save an annotated MP4 video.")
    parser.add_argument("--log-csv", type=Path, default=None, help="Optional path to save per-frame landmarks as CSV.")
    parser.add_argument("--no-display", action="store_true", default=None, help="Run without opening a preview window.")
    parser.add_argument("--circle-radius", type=int, default=None, help="Physics circle radius in pixels.")
    parser.add_argument("--circle-weight", type=float, default=None, help="Physics circle weight/mass.")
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

    tracker = PoseTracker(config)
    try:
        return tracker.run()
    finally:
        tracker.close()


if __name__ == "__main__":
    raise SystemExit(main())
