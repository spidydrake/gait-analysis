from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp

from .config import TrackerConfig


@dataclass
class PoseFrame:
    tracked: bool
    landmarks: object | None
    raw_landmarks: object | None
    hand_positions: list[tuple[int, int]]
    left_hand_position: Optional[tuple[int, int]]
    right_hand_position: Optional[tuple[int, int]]


class PoseEstimator:
    def __init__(self, config: TrackerConfig) -> None:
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

    def process(self, frame) -> PoseFrame:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._pose.process(rgb_frame)
        if not result.pose_landmarks:
            return PoseFrame(
                tracked=False,
                landmarks=None,
                raw_landmarks=None,
                hand_positions=[],
                left_hand_position=None,
                right_hand_position=None,
            )

        landmarks = result.pose_landmarks.landmark
        left_hand_position = self._extract_hand_position(
            landmarks,
            frame.shape,
            self._mp_pose.PoseLandmark.LEFT_INDEX,
            self._mp_pose.PoseLandmark.LEFT_WRIST,
        )
        right_hand_position = self._extract_hand_position(
            landmarks,
            frame.shape,
            self._mp_pose.PoseLandmark.RIGHT_INDEX,
            self._mp_pose.PoseLandmark.RIGHT_WRIST,
        )
        hand_positions = [hand for hand in (left_hand_position, right_hand_position) if hand is not None]
        return PoseFrame(
            tracked=True,
            landmarks=landmarks,
            raw_landmarks=result.pose_landmarks,
            hand_positions=hand_positions,
            left_hand_position=left_hand_position,
            right_hand_position=right_hand_position,
        )

    def draw(self, frame, pose_frame: PoseFrame) -> None:
        if not pose_frame.tracked:
            return
        self._drawing.draw_landmarks(
            frame,
            pose_frame.raw_landmarks,
            self._mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self._drawing_styles.get_default_pose_landmarks_style(),
        )

    def _extract_hand_position(
        self,
        landmarks,
        frame_shape,
        primary_landmark,
        fallback_landmark,
    ) -> Optional[tuple[int, int]]:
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

    def close(self) -> None:
        self._pose.close()
