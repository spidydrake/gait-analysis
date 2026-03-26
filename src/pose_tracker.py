from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TextIO, Union

import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2


POSE_LANDMARK_NAMES = tuple(mp.solutions.pose.PoseLandmark.__members__.keys())
DEFAULT_CONFIG_PATH = Path("config/camera.json")
DEFAULTS = {
    "source": 0,
    "width": 1280,
    "height": 720,
    "fps": 30,
    "compute_device": "cpu",
    "backend": "solutions",
    "delegate": "cpu",
    "model_path": None,
    "gpu_fallback_to_cpu": True,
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
    compute_device: str
    backend: str
    delegate: str
    model_path: Optional[Path]
    gpu_fallback_to_cpu: bool
    model_complexity: int
    min_detection_confidence: float
    min_tracking_confidence: float
    no_display: bool
    output: Optional[Path]
    log_csv: Optional[Path]


def build_runtime_config(args: argparse.Namespace) -> TrackerConfig:
    config_path = Path(args.config)
    file_config = load_config_file(config_path)
    merged = DEFAULTS | file_config

    overrides = {
        "source": args.source,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "compute_device": args.compute_device,
        "backend": args.backend,
        "delegate": args.delegate,
        "model_path": args.model_path,
        "model_complexity": args.model_complexity,
        "min_detection_confidence": args.min_detection_confidence,
        "min_tracking_confidence": args.min_tracking_confidence,
        "output": args.output,
        "log_csv": args.log_csv,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    if args.no_display is not None:
        merged["no_display"] = args.no_display
    if args.gpu_fallback_to_cpu is not None:
        merged["gpu_fallback_to_cpu"] = args.gpu_fallback_to_cpu

    compute_device = str(merged["compute_device"]).lower()
    if compute_device not in {"cpu", "gpu"}:
        raise ValueError("compute_device must be 'cpu' or 'gpu'")

    if args.backend is None and args.delegate is None:
        if compute_device == "gpu":
            merged["backend"] = "tasks"
            merged["delegate"] = "gpu"
        else:
            merged["backend"] = "solutions"
            merged["delegate"] = "cpu"

    return TrackerConfig(
        source=normalize_source(merged["source"]),
        width=int(merged["width"]),
        height=int(merged["height"]),
        fps=int(merged["fps"]),
        compute_device=compute_device,
        backend=str(merged["backend"]).lower(),
        delegate=str(merged["delegate"]).lower(),
        model_path=normalize_path(merged["model_path"]),
        gpu_fallback_to_cpu=bool(merged["gpu_fallback_to_cpu"]),
        model_complexity=int(merged["model_complexity"]),
        min_detection_confidence=float(merged["min_detection_confidence"]),
        min_tracking_confidence=float(merged["min_tracking_confidence"]),
        no_display=bool(merged["no_display"]),
        output=normalize_path(merged["output"]),
        log_csv=normalize_path(merged["log_csv"]),
    )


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
            row[f"{key}_visibility"] = getattr(landmark, "visibility", 0.0)
        self._writer.writerow(row)

    def close(self) -> None:
        self._file.close()


class PoseBackend:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self.backend = config.backend
        self.delegate = config.delegate
        self.actual_backend = self.backend
        self.actual_delegate = self.delegate
        self._solutions_pose = None
        self._tasks_landmarker = None
        self._mp_pose = mp.solutions.pose

        if self.backend == "tasks":
            self._init_tasks_backend()
        elif self.backend == "solutions":
            self._init_solutions_backend()
        else:
            raise ValueError("backend must be 'solutions' or 'tasks'")

    def _init_solutions_backend(self) -> None:
        self.actual_backend = "solutions"
        self.actual_delegate = "cpu"
        self._solutions_pose = self._mp_pose.Pose(
            static_image_mode=False,
            model_complexity=self.config.model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )

    def _init_tasks_backend(self) -> None:
        if not self.config.model_path:
            raise ValueError("model_path is required when backend='tasks'")
        if not self.config.model_path.exists():
            raise ValueError(f"MediaPipe task model not found: {self.config.model_path}")

        from mediapipe.tasks.python import vision
        from mediapipe.tasks.python.core import base_options

        requested_delegate = self.delegate
        actual_delegate = requested_delegate
        if requested_delegate == "gpu" and platform.system() == "Windows":
            if self.config.gpu_fallback_to_cpu:
                actual_delegate = "cpu"
            else:
                raise RuntimeError("MediaPipe GPU delegate is not supported on Windows.")

        delegate_map = {
            "cpu": base_options.BaseOptions.Delegate.CPU,
            "gpu": base_options.BaseOptions.Delegate.GPU,
        }
        if actual_delegate not in delegate_map:
            raise ValueError("delegate must be 'cpu' or 'gpu'")

        base_opts = base_options.BaseOptions(
            model_asset_path=str(self.config.model_path),
            delegate=delegate_map[actual_delegate],
        )
        options = vision.PoseLandmarkerOptions(
            base_options=base_opts,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.config.min_detection_confidence,
            min_pose_presence_confidence=self.config.min_tracking_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self._tasks_landmarker = vision.PoseLandmarker.create_from_options(options)
        self.actual_backend = "tasks"
        self.actual_delegate = actual_delegate

    def process(self, frame, timestamp_ms: int):
        if self.actual_backend == "tasks":
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._tasks_landmarker.detect_for_video(mp_image, timestamp_ms)
            if not result.pose_landmarks:
                return None, None
            landmarks = result.pose_landmarks[0]
            draw_landmarks = landmark_pb2.NormalizedLandmarkList()
            for landmark in landmarks:
                draw_landmarks.landmark.add(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                    visibility=getattr(landmark, "visibility", 0.0),
                    presence=getattr(landmark, "presence", 0.0),
                )
            return landmarks, draw_landmarks

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._solutions_pose.process(rgb)
        if not result.pose_landmarks:
            return None, None
        return result.pose_landmarks.landmark, result.pose_landmarks

    def close(self) -> None:
        if self._tasks_landmarker is not None:
            self._tasks_landmarker.close()
        if self._solutions_pose is not None:
            self._solutions_pose.close()


class PoseTracker:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._backend = PoseBackend(config)
        self._mp_pose = mp.solutions.pose
        self._drawing = mp.solutions.drawing_utils
        self._drawing_styles = mp.solutions.drawing_styles
        self._capture = self._open_capture()
        self._video_writer = self._open_writer()
        self._csv_logger = CsvLogger(config.log_csv) if config.log_csv else None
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

    def _draw_overlay(self, frame, tracked: bool) -> None:
        status = "Tracking" if tracked else "No pose detected"
        color = (0, 220, 0) if tracked else (0, 0, 255)
        lines = [
            f"FPS: {self._fps:.1f}",
            f"Frame: {self._frame_index}",
            f"Backend: {self._backend.actual_backend}",
            f"Compute: {self._backend.actual_delegate.upper()}",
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

            landmarks, draw_landmarks = self._backend.process(frame, int(now * 1000))
            tracked = landmarks is not None

            if tracked:
                self._drawing.draw_landmarks(
                    frame,
                    draw_landmarks,
                    self._mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self._drawing_styles.get_default_pose_landmarks_style(),
                )
                if self._csv_logger is not None:
                    self._csv_logger.write(
                        frame_index=self._frame_index,
                        fps=self._fps,
                        timestamp=now,
                        landmarks=landmarks,
                    )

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
        self._backend.close()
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
        "--compute-device",
        choices=("cpu", "gpu"),
        default=None,
        help="High-level compute selection. Maps to CPU or GPU tracking defaults.",
    )
    parser.add_argument("--backend", choices=("solutions", "tasks"), default=None, help="MediaPipe backend.")
    parser.add_argument("--delegate", choices=("cpu", "gpu"), default=None, help="Compute device for the backend.")
    parser.add_argument("--model-path", type=Path, default=None, help="MediaPipe .task model path for tasks backend.")
    parser.add_argument(
        "--gpu-fallback-to-cpu",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Fallback to CPU if GPU is unavailable for the selected backend.",
    )
    parser.add_argument(
        "--model-complexity",
        type=int,
        choices=(0, 1, 2),
        default=None,
        help="MediaPipe pose model complexity for the solutions backend.",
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
    parser.add_argument(
        "--no-display",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run without opening a preview window.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        config = build_runtime_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    try:
        tracker = PoseTracker(config)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 3

    try:
        return tracker.run()
    finally:
        tracker.close()


if __name__ == "__main__":
    raise SystemExit(main())
