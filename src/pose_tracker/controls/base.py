from __future__ import annotations

from abc import ABC, abstractmethod

from ..pose import PoseFrame


class Control(ABC):
    @abstractmethod
    def update(self, frame_shape, pose_frame: PoseFrame, dt: float) -> None:
        pass

    @abstractmethod
    def draw(self, frame) -> None:
        pass

