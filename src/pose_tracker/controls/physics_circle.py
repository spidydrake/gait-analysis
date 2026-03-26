from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2

from ..config import PhysicsCircleConfig
from ..pose import PoseFrame
from .base import Control


@dataclass
class PhysicsState:
    center: Optional[tuple[float, float]] = None
    velocity: tuple[float, float] = (0.0, 0.0)


class PhysicsCircleControl(Control):
    def __init__(self, config: PhysicsCircleConfig) -> None:
        self._config = config
        self._state = PhysicsState()

    def update(self, frame_shape, pose_frame: PoseFrame, dt: float) -> None:
        frame_height, frame_width = frame_shape[:2]
        if self._state.center is None:
            self._state.center = (frame_width / 2.0, frame_height / 2.0)

        cx, cy = self._state.center
        vx, vy = self._state.velocity
        dt = max(1.0 / 240.0, min(dt, 0.05))

        vy += (self._config.gravity / max(self._config.weight, 0.1)) * dt

        for hand_x, hand_y in pose_frame.hand_positions:
            dx = cx - hand_x
            dy = cy - hand_y
            distance = math.hypot(dx, dy)
            min_distance = self._config.radius + self._config.hand_interaction_radius
            if distance == 0:
                dx, dy, distance = 1.0, 0.0, 1.0
            if distance > min_distance:
                continue

            nx = dx / distance
            ny = dy / distance
            penetration = min_distance - distance
            cx += nx * penetration
            cy += ny * penetration

            impulse = (penetration * self._config.hand_push_strength) / max(self._config.weight, 0.1)
            vx += nx * impulse * dt
            vy += ny * impulse * dt

        cx += vx * dt
        cy += vy * dt

        min_x = float(self._config.radius)
        max_x = float(frame_width - self._config.radius)
        min_y = float(self._config.radius)
        max_y = float(frame_height - self._config.radius)

        if cx < min_x:
            cx = min_x
            vx = abs(vx) * self._config.bounciness
        elif cx > max_x:
            cx = max_x
            vx = -abs(vx) * self._config.bounciness

        if cy < min_y:
            cy = min_y
            vy = abs(vy) * self._config.bounciness
        elif cy > max_y:
            cy = max_y
            vy = -abs(vy) * self._config.bounciness

        vx *= 0.995
        vy *= 0.995
        self._state.center = (cx, cy)
        self._state.velocity = (vx, vy)

    def draw(self, frame) -> None:
        if self._state.center is None:
            return
        center = (int(round(self._state.center[0])), int(round(self._state.center[1])))
        cv2.circle(frame, center, self._config.radius, (0, 255, 0), -1)
        cv2.circle(frame, center, self._config.radius + 2, (255, 255, 255), 1)

