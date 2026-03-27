from __future__ import annotations

import cv2

from ..pose import PoseFrame
from .base import Control


class HandCounterControl(Control):
    def __init__(self) -> None:
        self._value = 0

    def update(self, frame_shape, pose_frame: PoseFrame, dt: float) -> None:
        if pose_frame.right_hand_position is None:
            return

        frame_height = max(frame_shape[0] - 1, 1)
        hand_y = pose_frame.right_hand_position[1]
        normalized = 1.0 - max(0.0, min(1.0, hand_y / frame_height))
        self._value = int(round(normalized * 100.0))

    def draw(self, frame) -> None:
        frame_height, frame_width = frame.shape[:2]
        bar_top = 40
        bar_bottom = max(bar_top + 1, frame_height - 40)
        bar_left = max(20, frame_width - 70)
        bar_right = bar_left + 24
        bar_height = bar_bottom - bar_top
        fill_top = bar_bottom - int(round((self._value / 100.0) * bar_height))

        cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), (255, 255, 255), 2)
        cv2.rectangle(frame, (bar_left + 3, fill_top), (bar_right - 3, bar_bottom - 3), (0, 200, 255), -1)
        cv2.putText(
            frame,
            f"Counter: {self._value:03d}",
            (max(12, frame_width - 250), 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2,
        )
