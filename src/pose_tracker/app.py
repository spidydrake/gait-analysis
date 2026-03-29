from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import cv2

from .config import TrackerConfig
from .controls import build_controls
from .pose import PoseEstimator


class PoseTrackerApp:
    def __init__(self, config: TrackerConfig) -> None:
        self.config = config
        self._capture = self._open_capture()
        self._video_writer = self._open_writer()
        self._pose_estimator = PoseEstimator(config)
        self._controls = build_controls(config)
        self._frame_index = 0
        self._last_frame_time: Optional[float] = None
        self._fps = 0.0
        self._dt = 1.0 / 60.0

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

    def _update_timing(self, now: float) -> None:
        self._dt = 1.0 / 60.0
        if self._last_frame_time is not None:
            elapsed = now - self._last_frame_time
            if elapsed > 0:
                self._fps = 1.0 / elapsed
                self._dt = elapsed
        self._last_frame_time = now

    def _draw_overlay(self, frame, pose_tracked: bool, hand_tracked: bool, hand_points: int) -> None:
        tracked = pose_tracked or hand_tracked
        color = (0, 220, 0) if tracked else (0, 0, 255)
        lines = [
            f"FPS: {self._fps:.1f}",
            f"Frame: {self._frame_index}",
            f"Status: {'Tracking' if tracked else 'No body or hands detected'}",
            f"Pose: {'On' if pose_tracked else 'Off'} | Hands: {'On' if hand_tracked else 'Off'}",
            f'Hand points: {hand_points}',
            f"Circle weight: {self.config.physics_circle.weight:.1f}",
        ]
        y = 28
        for line in lines:
            cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            y += 28

    def _process_frame(self, frame, timestamp_ms: int) -> None:
        pose_frame = self._pose_estimator.process(frame, timestamp_ms)

        for control in self._controls:
            control.update(frame.shape, pose_frame, self._dt)

        self._pose_estimator.draw(frame, pose_frame)

        for control in self._controls:
            control.draw(frame)

        self._draw_overlay(
            frame,
            pose_tracked=pose_frame.pose_tracked,
            hand_tracked=pose_frame.hand_tracked,
            hand_points=len(pose_frame.all_hand_positions),
        )

    def run(self) -> int:
        window_name = "MediaPipe Pose Tracker"
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break

            self._frame_index += 1
            now = time.time()
            self._update_timing(now)
            if self.config.flip_camera:
                frame = cv2.flip(frame, 1)
            self._process_frame(frame, timestamp_ms=time.monotonic_ns() // 1_000_000)

            if self._video_writer is not None:
                self._video_writer.write(frame)

            if not self.config.no_display:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break

        return 0

    def close(self) -> None:
        self._pose_estimator.close()
        self._capture.release()
        if self._video_writer is not None:
            self._video_writer.release()
        cv2.destroyAllWindows()
