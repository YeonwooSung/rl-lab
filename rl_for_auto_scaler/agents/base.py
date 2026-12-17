"""Base agent interface and threshold-based baseline auto-scaler."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from ..config import MDPConfig
from ..mdp.definitions import ActionSpace


class BaseAgent(ABC):
    """Common interface for all auto-scaling policies."""

    @abstractmethod
    def select_action(self, state_vec: np.ndarray, deterministic: bool = False) -> int:
        """Select a discrete action index given the normalized MDP state vector."""

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> dict[str, float]:
        """Update internal value estimates from an MDP transition (no-op for static policies)."""
        return {}

    def save(self, path: str | Path) -> None:
        """Persist agent parameters to disk."""

    def load(self, path: str | Path) -> None:
        """Load agent parameters from disk."""


class RuleBasedAutoScaler(BaseAgent):
    """Reactive threshold-based auto-scaler baseline (similar to classic HPA).

    Scales up when CPU or latency crosses upper thresholds, and scales down when
    CPU is well below the lower threshold and latency is comfortably within SLA.
    """

    def __init__(
        self,
        mdp_config: MDPConfig | None = None,
        cpu_scale_up: float = 0.72,
        cpu_scale_up_fast: float = 0.92,
        cpu_scale_down: float = 0.32,
        latency_scale_up_ratio: float = 0.85,
    ) -> None:
        self.mdp_config = mdp_config or MDPConfig()
        self.action_space = ActionSpace(self.mdp_config)
        self.cpu_scale_up = cpu_scale_up
        self.cpu_scale_up_fast = cpu_scale_up_fast
        self.cpu_scale_down = cpu_scale_down
        self.latency_scale_up_ratio = latency_scale_up_ratio

    def _closest_action_for_delta(self, desired_delta: int) -> int:
        deltas = self.action_space.deltas
        best_idx = min(range(len(deltas)), key=lambda i: abs(deltas[i] - desired_delta))
        return best_idx

    def select_action(self, state_vec: np.ndarray, deterministic: bool = False) -> int:
        del deterministic
        # Recover approximate raw metrics from normalized state vector
        cpu_util = float(state_vec[1]) * 1.5
        latency_ratio = float(state_vec[3]) * 4.0

        if cpu_util >= self.cpu_scale_up_fast or latency_ratio >= 1.25:
            return self._closest_action_for_delta(2)
        if cpu_util >= self.cpu_scale_up or latency_ratio >= self.latency_scale_up_ratio:
            return self._closest_action_for_delta(1)
        if cpu_util <= self.cpu_scale_down and latency_ratio <= 0.55:
            return self._closest_action_for_delta(-1)
        return self._closest_action_for_delta(0)

    def get_info(self) -> dict[str, Any]:
        return {
            "type": "rule_based",
            "cpu_scale_up": self.cpu_scale_up,
            "cpu_scale_down": self.cpu_scale_down,
        }
