from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import platform
from typing import Optional
import warnings

import cv2
import mediapipe as mp

from .config import TrackerConfig


Point = tuple[int, int]

POSE_LEFT_WRIST = 15
POSE_RIGHT_WRIST = 16
POSE_LEFT_INDEX = 19
POSE_RIGHT_INDEX = 20

HAND_WRIST = 0
HAND_THUMB_TIP = 4
HAND_INDEX_FINGER_MCP = 5
HAND_INDEX_FINGER_TIP = 8
HAND_MIDDLE_FINGER_MCP = 9
HAND_MIDDLE_FINGER_TIP = 12
HAND_RING_FINGER_MCP = 13
HAND_RING_FINGER_TIP = 16
HAND_PINKY_MCP = 17
HAND_PINKY_TIP = 20


@dataclass
class HandFrame:
    label: str
    landmarks: list[Point]
    normalized_landmarks: list[object]
    fingertips: list[Point]
    palm_position: Point
    pointer_position: Point


@dataclass
class PoseFrame:
    tracked: bool
    pose_tracked: bool
    hand_tracked: bool
    landmarks: object | None
    raw_landmarks: list[Point] | None
    hand_positions: list[Point] = field(default_factory=list)
    all_hand_positions: list[Point] = field(default_factory=list)
    left_hand_position: Optional[Point] = None
    right_hand_position: Optional[Point] = None
    left_hand: Optional[HandFrame] = None
    right_hand: Optional[HandFrame] = None


class PoseEstimator:
    def __init__(self, config: TrackerConfig) -> None:
        self._config = config
        self._mp = mp
        self._base_options = mp.tasks.BaseOptions
        self._delegate_enum = mp.tasks.BaseOptions.Delegate
        self._vision = mp.tasks.vision
        self._running_mode = self._vision.RunningMode
        self._pose_connections = list(self._vision.PoseLandmarksConnections.POSE_LANDMARKS)
        self._hand_connections = list(self._vision.HandLandmarksConnections.HAND_CONNECTIONS)
        self._effective_delegate = self._resolve_delegate_name(config.delegate)

        self._pose = self._create_pose_landmarker()
        self._hands = self._create_hand_landmarker()

    def process(self, frame, timestamp_ms: int) -> PoseFrame:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)

        pose_result = self._pose.detect_for_video(mp_image, timestamp_ms)
        hand_result = self._hands.detect_for_video(mp_image, timestamp_ms)

        pose_landmarks = pose_result.pose_landmarks[0] if pose_result.pose_landmarks else None
        raw_pose_landmarks = self._to_pixel_landmarks(pose_landmarks, frame.shape) if pose_landmarks else None

        left_pose_hand = None
        right_pose_hand = None
        if raw_pose_landmarks is not None:
            left_pose_hand = self._extract_pose_hand_position(
                pose_landmarks,
                raw_pose_landmarks,
                primary_index=POSE_LEFT_INDEX,
                fallback_index=POSE_LEFT_WRIST,
            )
            right_pose_hand = self._extract_pose_hand_position(
                pose_landmarks,
                raw_pose_landmarks,
                primary_index=POSE_RIGHT_INDEX,
                fallback_index=POSE_RIGHT_WRIST,
            )

        left_hand, right_hand = self._extract_detected_hands(
            hand_result,
            frame.shape,
            left_pose_hand=left_pose_hand,
            right_pose_hand=right_pose_hand,
        )
        left_hand_position = left_hand.palm_position if left_hand is not None else left_pose_hand
        right_hand_position = right_hand.palm_position if right_hand is not None else right_pose_hand

        hand_positions: list[Point] = []
        all_hand_positions: list[Point] = []
        for hand_frame, fallback_position in (
            (left_hand, left_pose_hand),
            (right_hand, right_pose_hand),
        ):
            if hand_frame is not None:
                hand_positions.extend([hand_frame.palm_position, *hand_frame.fingertips])
                all_hand_positions.extend(hand_frame.landmarks)
            elif fallback_position is not None:
                hand_positions.append(fallback_position)
                all_hand_positions.append(fallback_position)

        return PoseFrame(
            tracked=raw_pose_landmarks is not None or left_hand is not None or right_hand is not None,
            pose_tracked=raw_pose_landmarks is not None,
            hand_tracked=left_hand is not None or right_hand is not None,
            landmarks=pose_landmarks,
            raw_landmarks=raw_pose_landmarks,
            hand_positions=hand_positions,
            all_hand_positions=all_hand_positions,
            left_hand_position=left_hand_position,
            right_hand_position=right_hand_position,
            left_hand=left_hand,
            right_hand=right_hand,
        )

    def draw(self, frame, pose_frame: PoseFrame) -> None:
        if pose_frame.raw_landmarks is not None:
            self._draw_landmark_set(
                frame,
                pose_frame.raw_landmarks,
                self._pose_connections,
                point_color=(0, 220, 0),
                line_color=(255, 255, 255),
                point_radius=3,
            )

        for hand in (pose_frame.left_hand, pose_frame.right_hand):
            if hand is None:
                continue
            self._draw_landmark_set(
                frame,
                hand.landmarks,
                self._hand_connections,
                point_color=(0, 220, 255),
                line_color=(255, 255, 255),
                point_radius=4,
            )
            label_position = (hand.palm_position[0] - 35, max(24, hand.palm_position[1] - 18))
            cv2.putText(
                frame,
                hand.label,
                label_position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                2,
            )

    def _create_pose_landmarker(self):
        model_path = self._resolve_model_path(self._config.pose_model_path)

        def build_options(delegate):
            return self._vision.PoseLandmarkerOptions(
                base_options=self._build_base_options(model_path, delegate),
                running_mode=self._running_mode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self._config.min_detection_confidence,
                min_pose_presence_confidence=self._config.min_detection_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
                output_segmentation_masks=False,
            )

        return self._create_with_fallback(
            create_fn=self._vision.PoseLandmarker.create_from_options,
            build_options=build_options,
            task_name="PoseLandmarker",
        )

    def _create_hand_landmarker(self):
        model_path = self._resolve_model_path(self._config.hand_model_path)

        def build_options(delegate):
            return self._vision.HandLandmarkerOptions(
                base_options=self._build_base_options(model_path, delegate),
                running_mode=self._running_mode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=self._config.min_detection_confidence,
                min_hand_presence_confidence=self._config.min_detection_confidence,
                min_tracking_confidence=self._config.min_tracking_confidence,
            )

        return self._create_with_fallback(
            create_fn=self._vision.HandLandmarker.create_from_options,
            build_options=build_options,
            task_name="HandLandmarker",
        )

    def _create_with_fallback(self, create_fn, build_options, task_name: str):
        requested_delegate = self._delegate_enum.GPU if self._effective_delegate == "gpu" else self._delegate_enum.CPU
        try:
            return create_fn(build_options(requested_delegate))
        except RuntimeError as exc:
            if requested_delegate != self._delegate_enum.GPU:
                raise
            warnings.warn(
                f"{task_name} could not start with Delegate.GPU ({exc}). Falling back to Delegate.CPU.",
                RuntimeWarning,
                stacklevel=2,
            )
            return create_fn(build_options(self._delegate_enum.CPU))

    def _resolve_delegate_name(self, delegate_name: str) -> str:
        if delegate_name != "gpu":
            return "cpu"
        if platform.system().lower() == "windows":
            return "cpu"
        return "gpu"

    def _build_base_options(self, model_path: Path, delegate) -> object:
        return self._base_options(model_asset_path=str(model_path), delegate=delegate)

    def _resolve_model_path(self, path: Path) -> Path:
        resolved = path.expanduser()
        if not resolved.is_absolute():
            resolved = Path.cwd() / resolved
        if not resolved.exists():
            raise FileNotFoundError(
                f"Missing model file: {resolved}. Download the MediaPipe Tasks .task model and update the config."
            )
        return resolved

    def _extract_pose_hand_position(
        self,
        landmarks,
        pixel_landmarks: list[Point],
        primary_index: int,
        fallback_index: int,
    ) -> Optional[Point]:
        for landmark_index in (primary_index, fallback_index):
            landmark = landmarks[landmark_index]
            if getattr(landmark, "visibility", 1.0) < 0.5:
                continue
            return pixel_landmarks[landmark_index]
        return None

    def _extract_detected_hands(
        self,
        result,
        frame_shape,
        left_pose_hand: Optional[Point],
        right_pose_hand: Optional[Point],
    ) -> tuple[Optional[HandFrame], Optional[HandFrame]]:
        if not result.hand_landmarks:
            return None, None

        detected_hands: list[tuple[str, HandFrame]] = []
        handedness_items = list(result.handedness or [])
        for index, normalized_landmarks in enumerate(result.hand_landmarks):
            points = self._to_pixel_landmarks(normalized_landmarks, frame_shape)
            if points is None:
                continue

            label = ""
            if index < len(handedness_items) and handedness_items[index]:
                label = handedness_items[index][0].category_name
            hand_frame = self._build_hand_frame(label=label or "Hand", normalized_landmarks=normalized_landmarks, landmarks=points)
            detected_hands.append((label, hand_frame))

        left_hand: Optional[HandFrame] = None
        right_hand: Optional[HandFrame] = None
        remaining_hands = detected_hands.copy()

        if left_pose_hand is not None and remaining_hands:
            left_index = min(
                range(len(remaining_hands)),
                key=lambda index: self._distance_squared(remaining_hands[index][1].palm_position, left_pose_hand),
            )
            _, left_hand = remaining_hands.pop(left_index)
        if right_pose_hand is not None and remaining_hands:
            right_index = min(
                range(len(remaining_hands)),
                key=lambda index: self._distance_squared(remaining_hands[index][1].palm_position, right_pose_hand),
            )
            _, right_hand = remaining_hands.pop(right_index)

        if left_hand is None:
            left_hand = self._pop_labeled_hand(remaining_hands, "Left")
        if right_hand is None:
            right_hand = self._pop_labeled_hand(remaining_hands, "Right")

        unlabeled_hands = [hand for _, hand in remaining_hands]
        if left_hand is None and unlabeled_hands:
            unlabeled_hands.sort(key=lambda hand: hand.palm_position[0])
            left_hand = unlabeled_hands.pop(0)
        if right_hand is None and unlabeled_hands:
            unlabeled_hands.sort(key=lambda hand: hand.palm_position[0])
            right_hand = unlabeled_hands.pop(-1)

        if left_hand is not None:
            left_hand.label = "Left Hand"
        if right_hand is not None:
            right_hand.label = "Right Hand"
        return left_hand, right_hand

    def _build_hand_frame(self, label: str, normalized_landmarks, landmarks: list[Point]) -> HandFrame:
        fingertips = [
            landmarks[HAND_THUMB_TIP],
            landmarks[HAND_INDEX_FINGER_TIP],
            landmarks[HAND_MIDDLE_FINGER_TIP],
            landmarks[HAND_RING_FINGER_TIP],
            landmarks[HAND_PINKY_TIP],
        ]
        palm_indices = (
            HAND_WRIST,
            HAND_INDEX_FINGER_MCP,
            HAND_MIDDLE_FINGER_MCP,
            HAND_RING_FINGER_MCP,
            HAND_PINKY_MCP,
        )
        palm_x = sum(landmarks[index][0] for index in palm_indices) / len(palm_indices)
        palm_y = sum(landmarks[index][1] for index in palm_indices) / len(palm_indices)
        palm_position = (int(round(palm_x)), int(round(palm_y)))
        pointer_position = landmarks[HAND_INDEX_FINGER_TIP]
        return HandFrame(
            label=label,
            landmarks=landmarks,
            normalized_landmarks=list(normalized_landmarks),
            fingertips=fingertips,
            palm_position=palm_position,
            pointer_position=pointer_position,
        )

    def _to_pixel_landmarks(self, landmarks, frame_shape) -> Optional[list[Point]]:
        frame_height, frame_width = frame_shape[:2]
        points: list[Point] = []
        for landmark in landmarks:
            point = self._normalized_to_pixel(landmark.x, landmark.y, frame_width, frame_height)
            if point is None:
                return None
            points.append(point)
        return points

    def _normalized_to_pixel(
        self,
        x: float,
        y: float,
        frame_width: int,
        frame_height: int,
    ) -> Optional[Point]:
        if frame_width <= 0 or frame_height <= 0:
            return None
        px = min(frame_width - 1, max(0, int(round(x * (frame_width - 1)))))
        py = min(frame_height - 1, max(0, int(round(y * (frame_height - 1)))))
        return px, py

    def _draw_landmark_set(
        self,
        frame,
        landmarks: list[Point],
        connections,
        *,
        point_color: tuple[int, int, int],
        line_color: tuple[int, int, int],
        point_radius: int,
    ) -> None:
        for connection in connections:
            start = connection.start
            end = connection.end
            if start >= len(landmarks) or end >= len(landmarks):
                continue
            cv2.line(frame, landmarks[start], landmarks[end], line_color, 2)
        for point in landmarks:
            cv2.circle(frame, point, point_radius, point_color, -1)

    def _pop_labeled_hand(
        self,
        hands: list[tuple[str, HandFrame]],
        label: str,
    ) -> Optional[HandFrame]:
        for index, (hand_label, hand) in enumerate(hands):
            if hand_label == label:
                hands.pop(index)
                return hand
        return None

    def _distance_squared(self, first: Point, second: Point) -> int:
        dx = first[0] - second[0]
        dy = first[1] - second[1]
        return dx * dx + dy * dy

    def close(self) -> None:
        self._pose.close()
        self._hands.close()
