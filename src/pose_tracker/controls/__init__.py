from __future__ import annotations

from .base import Control
from .counter import HandCounterControl
from .physics_circle import PhysicsCircleControl
from ..config import TrackerConfig


def build_controls(config: TrackerConfig) -> list[Control]:
    return [
        PhysicsCircleControl(config.physics_circle),
        HandCounterControl(),
    ]
