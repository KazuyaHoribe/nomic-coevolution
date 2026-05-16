"""Hidden-state capture utilities for prompt replay experiments."""

from analysis.activation_capture.capture import HFActivationCapturer
from analysis.activation_capture.replay import (
    ReplayExample,
    build_examples_from_game_log,
)

__all__ = [
    "HFActivationCapturer",
    "ReplayExample",
    "build_examples_from_game_log",
]
