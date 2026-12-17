"""Explicit Markov Decision Process (MDP) definitions for Docker Swarm Auto-Scaling.

MDP Tuple: M = (S, A, P, R, gamma)
- S (State Space): 6-dimensional continuous vector capturing replica count, resource
  utilization (CPU, memory), response latency ratio, incoming request rate, and traffic trend.
- A (Action Space): Discrete replica delta actions, e.g., {-2, -1, 0, +1, +2}.
- P (Transition Kernel): Stochastic environment dynamics implemented by either
  DockerSwarmSimulatorEnv (fast offline training) or DockerSwarmLiveEnv (live Swarm cluster).
- R (Reward Function): Multi-objective reward balancing SLA performance, replica cost,
  and scaling stability (anti-thrashing).
- gamma (Discount Factor): Configured in the Q-learning agent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..config import MDPConfig
from .cost_model import ResourceCostModel


@dataclass(frozen=True)
class AutoScalerState:
    """Markov state observed from the Docker Swarm service at time step t."""

    replicas: int
    cpu_util: float        # Average CPU utilization across replicas (0.0 ~ 1.5+)
    mem_util: float        # Average memory utilization across replicas (0.0 ~ 1.0)
    latency_ms: float      # Observed p95/mean response latency in milliseconds
    req_rate: float        # Incoming traffic rate (requests/sec)
    req_trend: float       # Relative traffic change: (rps_t - rps_{t-1}) / max_expected_rps

    def to_vector(self, config: MDPConfig) -> np.ndarray:
        """Convert raw system metrics into a normalized float32 feature vector."""
        replica_span = max(1, config.max_replicas - config.min_replicas)
        replicas_norm = (self.replicas - config.min_replicas) / replica_span
        cpu_norm = np.clip(self.cpu_util, 0.0, 1.5) / 1.5
        mem_norm = np.clip(self.mem_util, 0.0, 1.0)
        latency_ratio = np.clip(self.latency_ms / config.sla_latency_ms, 0.0, 4.0) / 4.0
        req_norm = np.clip(self.req_rate / config.max_expected_rps, 0.0, 1.5) / 1.5
        trend_norm = (np.clip(self.req_trend, -0.5, 0.5) + 0.5)  # Maps [-0.5, 0.5] -> [0.0, 1.0]

        return np.array(
            [replicas_norm, cpu_norm, mem_norm, latency_ratio, req_norm, trend_norm],
            dtype=np.float32,
        )

    def to_tensor(self, config: MDPConfig, device: torch.device | str = "cpu") -> torch.Tensor:
        """Return state as a 1D PyTorch float32 tensor."""
        return torch.tensor(self.to_vector(config), dtype=torch.float32, device=device)

    @staticmethod
    def state_dim() -> int:
        return 6


class ActionSpace:
    """Discrete scaling action space A = {delta_0, delta_1, ...}."""

    def __init__(self, config: MDPConfig) -> None:
        self.config = config
        self.deltas: tuple[int, ...] = tuple(config.action_deltas)
        self.n: int = len(self.deltas)

    def index_to_delta(self, action_idx: int) -> int:
        if not (0 <= action_idx < self.n):
            raise ValueError(f"Action index {action_idx} out of bounds [0, {self.n - 1}]")
        return self.deltas[action_idx]

    def delta_to_index(self, delta: int) -> int:
        return self.deltas.index(delta)

    def apply(self, current_replicas: int, action_idx: int) -> tuple[int, int, bool]:
        """Compute target replicas after applying action_idx.

        Returns:
            (target_replicas, actual_delta, was_clipped)
        """
        requested_delta = self.index_to_delta(action_idx)
        raw_target = current_replicas + requested_delta
        target = int(np.clip(raw_target, self.config.min_replicas, self.config.max_replicas))
        actual_delta = target - current_replicas
        was_clipped = (raw_target != target)
        return target, actual_delta, was_clipped

    def sample(self, rng: np.random.Generator | None = None) -> int:
        if rng is None:
            return int(np.random.randint(0, self.n))
        return int(rng.integers(0, self.n))

    def describe(self, action_idx: int) -> str:
        delta = self.index_to_delta(action_idx)
        if delta == 0:
            return "HOLD (0)"
        return f"SCALE_UP (+{delta})" if delta > 0 else f"SCALE_DOWN ({delta})"


@dataclass(frozen=True)
class RewardBreakdown:
    """Decomposed reward terms and real USD resource cost for interpretability and logging."""

    total: float
    performance_term: float
    cost_term: float
    stability_term: float
    sla_violated: bool
    step_cost_usd: float = 0.0
    hourly_cost_usd: float = 0.0
    monthly_cost_usd: float = 0.0

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "total": self.total,
            "performance_term": self.performance_term,
            "cost_term": self.cost_term,
            "stability_term": self.stability_term,
            "sla_violated": self.sla_violated,
            "step_cost_usd": self.step_cost_usd,
            "hourly_cost_usd": self.hourly_cost_usd,
            "monthly_cost_usd": self.monthly_cost_usd,
        }


class RewardFunction:
    """Multi-objective MDP reward function R(s, a, s') with real cloud resource cost.

    Uses Method A (Normalized Real Cost Reward):
      - Calculates real USD resource cost from (vCPU, Memory GiB, Spot ratio, step duration).
      - Normalizes step cost against On-Demand max-replica cost to keep Q-value scales stable.
      - Exposes raw USD cost metrics (step / hourly / monthly) in RewardBreakdown.
    """

    def __init__(
        self,
        config: MDPConfig,
        cost_model: ResourceCostModel | None = None,
    ) -> None:
        self.config = config
        self.cost_model = cost_model or ResourceCostModel(config.cost)
        self.max_delta = max(abs(d) for d in config.action_deltas) or 1

    def compute(
        self,
        next_state: AutoScalerState,
        actual_delta: int,
        was_clipped: bool,
        *,
        vcpu_per_replica: float | None = None,
        mem_gib_per_replica: float | None = None,
        spot_ratio: float | None = None,
        step_duration_sec: float | None = None,
    ) -> RewardBreakdown:
        cfg = self.config
        latency_ratio = next_state.latency_ms / cfg.sla_latency_ms
        sla_violated = latency_ratio > 1.0

        # 1. Performance & SLA term
        if sla_violated:
            excess = min(latency_ratio - 1.0, 3.0)
            perf_term = -(cfg.w_sla_breach + cfg.w_latency_excess * excess)
        else:
            # Small extra margin incentive when comfortably under SLA
            perf_term = cfg.sla_compliance_bonus

        if next_state.cpu_util > cfg.cpu_overload_threshold:
            overload = min(next_state.cpu_util - cfg.cpu_overload_threshold, 1.0)
            perf_term -= cfg.w_cpu_overload * overload

        # 2. Real Resource Cost term (normalized USD cost for Q-learning stability)
        cost_est = self.cost_model.estimate(
            replicas=next_state.replicas,
            max_replicas=cfg.max_replicas,
            vcpu_per_replica=vcpu_per_replica,
            mem_gib_per_replica=mem_gib_per_replica,
            spot_ratio=spot_ratio,
            step_duration_sec=step_duration_sec,
        )
        cost_term = -cfg.w_cost * cost_est.normalized_cost

        # 3. Stability / anti-thrashing term
        churn_ratio = abs(actual_delta) / self.max_delta
        stability_term = -cfg.w_churn * churn_ratio
        if was_clipped:
            stability_term -= cfg.w_invalid_action

        total = float(perf_term + cost_term + stability_term)
        return RewardBreakdown(
            total=total,
            performance_term=float(perf_term),
            cost_term=float(cost_term),
            stability_term=float(stability_term),
            sla_violated=sla_violated,
            step_cost_usd=cost_est.step_cost_usd,
            hourly_cost_usd=cost_est.hourly_cost_usd,
            monthly_cost_usd=cost_est.monthly_cost_usd,
        )


@dataclass(frozen=True)
class Transition:
    """Single MDP experience tuple (s, a, r, s', done)."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class StateDiscretizer:
    """Maps continuous normalized state vectors in [0, 1]^6 to discrete bin indices.

    Used by the Tabular Q-Learning agent to index a PyTorch Tensor Q-table.
    """

    def __init__(self, bins_per_dim: tuple[int, ...]) -> None:
        if len(bins_per_dim) != AutoScalerState.state_dim():
            raise ValueError(
                f"Expected {AutoScalerState.state_dim()} bin counts, got {len(bins_per_dim)}"
            )
        self.bins_per_dim = bins_per_dim
        self.num_states = int(np.prod(bins_per_dim))
        self._strides = np.ones(len(bins_per_dim), dtype=np.int64)
        for i in range(len(bins_per_dim) - 2, -1, -1):
            self._strides[i] = self._strides[i + 1] * bins_per_dim[i + 1]

    def encode(self, state_vec: np.ndarray) -> int:
        """Encode a normalized state vector into a single flat integer index."""
        clipped = np.clip(state_vec, 0.0, 0.999999)
        indices = np.floor(clipped * np.array(self.bins_per_dim, dtype=np.float32)).astype(np.int64)
        return int(np.dot(indices, self._strides))
