from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


VideoSource = int | str
DelegateName = str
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
    "delegate": "cpu",
    "pose_model_path": "models/pose_landmarker_full.task",
    "hand_model_path": "models/hand_landmarker.task",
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


def coerce_required_path(value: object, *, field_name: str) -> Path:
    path = coerce_path(value)
    if path is None:
        raise ValueError(f"Missing required path for {field_name}.")
    return path


def coerce_delegate(value: object) -> DelegateName:
    if isinstance(value, str):
        delegate = value.strip().lower()
        if delegate in {"cpu", "gpu"}:
            return delegate
    raise ValueError(f"Unsupported delegate value: {value!r}")


def load_config_file(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Config file must contain a JSON object: {path}")

    return data


@dataclass(frozen=True)
class PhysicsCircleConfig:
    radius: int
    weight: float
    gravity: float
    bounciness: float
    hand_interaction_radius: int
    hand_push_strength: float


@dataclass(frozen=True)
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
    delegate: DelegateName
    pose_model_path: Path
    hand_model_path: Path
    physics_circle: PhysicsCircleConfig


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
        "delegate": args.delegate,
        "pose_model_path": args.pose_model_path,
        "hand_model_path": args.hand_model_path,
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

    physics_circle = PhysicsCircleConfig(
        radius=int(merged["circle_radius"]),
        weight=float(merged["circle_weight"]),
        gravity=float(merged["circle_gravity"]),
        bounciness=float(merged["circle_bounciness"]),
        hand_interaction_radius=int(merged["hand_interaction_radius"]),
        hand_push_strength=float(merged["hand_push_strength"]),
    )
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
        delegate=coerce_delegate(merged["delegate"]),
        pose_model_path=coerce_required_path(merged["pose_model_path"], field_name="pose_model_path"),
        hand_model_path=coerce_required_path(merged["hand_model_path"], field_name="hand_model_path"),
        physics_circle=physics_circle,
    )
