"""Offline Docker Swarm simulator environment for fast RL policy training.

Implements the same MDP interface as DockerSwarmLiveEnv so policies trained in
simulation can be deployed directly to a real Docker Swarm cluster.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import MDPConfig, SimulatorConfig
from .definitions import ActionSpace, AutoScalerState, RewardFunction


class TrafficGenerator:
    """Generates realistic stochastic workload traces (RPS over time)."""

    def __init__(self, max_rps: float, episode_length: int, profile: str = "mixed") -> None:
        self.max_rps = max_rps
        self.episode_length = episode_length
        self.profile = profile

    def generate(self, rng: np.random.Generator) -> np.ndarray:
        t = np.arange(self.episode_length + 2, dtype=np.float64)
        profile = self.profile
        if profile == "mixed":
            profile = str(rng.choice(["diurnal", "bursty", "step", "composite"]))

        margin = max(2, min(15, self.episode_length // 5))
        high_pos = max(margin + 1, self.episode_length - margin)

        if profile == "diurnal":
            phase = rng.uniform(0.0, 2.0 * np.pi)
            freq = rng.uniform(1.0, 2.5)
            base = 0.18 + 0.62 * (0.5 * (1.0 + np.sin(2.0 * np.pi * freq * t / self.episode_length + phase)))
            rps = base * self.max_rps

        elif profile == "bursty":
            base = np.full_like(t, rng.uniform(0.18, 0.35) * self.max_rps)
            num_bursts = int(rng.integers(2, 5))
            for _ in range(num_bursts):
                center = rng.uniform(margin, high_pos)
                width = rng.uniform(max(1.5, self.episode_length * 0.025), max(3.0, self.episode_length * 0.07))
                amp = rng.uniform(0.35, 0.65) * self.max_rps
                base += amp * np.exp(-0.5 * ((t - center) / width) ** 2)
            rps = base

        elif profile == "step":
            rps = np.zeros_like(t)
            candidates = np.arange(margin, high_pos)
            n_cuts = min(4, len(candidates))
            seg_points = sorted(rng.choice(candidates, size=n_cuts, replace=False)) if n_cuts > 0 else []
            boundaries = [0, *seg_points, len(t)]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                level = rng.uniform(0.12, 0.90) * self.max_rps
                rps[start:end] = level

        else:  # composite: diurnal wave + sudden flash-crowd spikes
            phase = rng.uniform(0.0, 2.0 * np.pi)
            wave = 0.20 + 0.45 * (0.5 * (1.0 + np.sin(2.0 * np.pi * 1.5 * t / self.episode_length + phase)))
            rps = wave * self.max_rps
            for _ in range(int(rng.integers(1, 4))):
                center = rng.uniform(margin, high_pos)
                width = rng.uniform(max(1.5, self.episode_length * 0.02), max(2.5, self.episode_length * 0.05))
                amp = rng.uniform(0.20, 0.40) * self.max_rps
                rps += amp * np.exp(-0.5 * ((t - center) / width) ** 2)

        # Add gentle stochastic fluctuation
        noise = rng.normal(0.0, 0.03 * self.max_rps, size=rps.shape)
        return np.clip(rps + noise, 10.0, self.max_rps * 1.15)


class DockerSwarmSimulatorEnv:
    """Gymnasium-style MDP environment simulating a Docker Swarm web service.

    Models:
      - Replica scaling with container warmup delay on scale-up
      - CPU and memory utilization proportional to per-replica load
      - Non-linear M/M/c-like queueing latency under saturation
      - Diurnal, bursty, and step-change traffic patterns
    """

    def __init__(
        self,
        mdp_config: MDPConfig | None = None,
        sim_config: SimulatorConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.mdp_config = mdp_config or MDPConfig()
        self.sim_config = sim_config or SimulatorConfig()
        self.action_space = ActionSpace(self.mdp_config)
        self.reward_fn = RewardFunction(self.mdp_config)
        self.state_dim = AutoScalerState.state_dim()
        self.action_dim = self.action_space.n

        self.rng = np.random.default_rng(seed)
        self.traffic_gen = TrafficGenerator(
            max_rps=self.mdp_config.max_expected_rps,
            episode_length=self.sim_config.episode_length,
            profile=self.sim_config.traffic_profile,
        )

        self._traffic: np.ndarray = np.zeros(1)
        self._step_idx: int = 0
        self._replicas: int = self.mdp_config.initial_replicas
        self._warming_replicas: int = 0
        self._prev_rps: float = 0.0
        self.current_state: AutoScalerState | None = None

    def _observe_metrics(self, req_rate: float, prev_rps: float) -> AutoScalerState:
        cfg = self.sim_config
        ready_replicas = max(0, self._replicas - self._warming_replicas)
        effective_replicas = max(
            0.5,
            ready_replicas + self._warming_replicas * cfg.warmup_effectiveness,
        )
        capacity = effective_replicas * cfg.replica_capacity_rps
        load_ratio = req_rate / max(capacity, 1e-6)

        cpu_noise = float(self.rng.normal(0.0, cfg.noise_std))
        cpu_util = float(np.clip(0.08 + 0.88 * load_ratio + cpu_noise, 0.02, 1.45))

        mem_noise = float(self.rng.normal(0.0, cfg.noise_std * 0.5))
        mem_util = float(np.clip(cfg.base_mem_util + cfg.mem_per_load * min(load_ratio, 1.3) + mem_noise, 0.05, 0.99))

        # Smooth queueing latency model: low latency under moderate load, steep rise near saturation
        u = min(load_ratio, 0.98)
        queue_delay = 30.0 * (u / (1.0 - 0.88 * u))
        overload_delay = max(0.0, load_ratio - 0.85) * 450.0
        lat_noise = float(self.rng.normal(0.0, 5.0))
        latency_ms = float(max(cfg.base_latency_ms * 0.7, cfg.base_latency_ms + queue_delay + overload_delay + lat_noise))

        req_trend = float((req_rate - prev_rps) / max(self.mdp_config.max_expected_rps, 1.0))

        return AutoScalerState(
            replicas=self._replicas,
            cpu_util=cpu_util,
            mem_util=mem_util,
            latency_ms=latency_ms,
            req_rate=float(req_rate),
            req_trend=req_trend,
        )

    def reset(
        self,
        seed: int | None = None,
        traffic_trace: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if traffic_trace is not None:
            self._traffic = np.asarray(traffic_trace, dtype=np.float64)
        else:
            self._traffic = self.traffic_gen.generate(self.rng)

        self._step_idx = 0
        self._replicas = int(
            np.clip(
                self.mdp_config.initial_replicas,
                self.mdp_config.min_replicas,
                self.mdp_config.max_replicas,
            )
        )
        self._warming_replicas = 0
        self._prev_rps = float(self._traffic[0])
        self.current_state = self._observe_metrics(self._traffic[0], self._prev_rps)

        info: dict[str, Any] = {
            "state": self.current_state,
            "step": self._step_idx,
        }
        return self.current_state.to_vector(self.mdp_config), info

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_state is None:
            raise RuntimeError("Call reset() before step().")

        target_replicas, actual_delta, was_clipped = self.action_space.apply(
            self._replicas, action_idx
        )

        # Newly added replicas experience warmup lag for one step; scale-down takes effect immediately
        self._warming_replicas = max(0, actual_delta)
        self._replicas = target_replicas
        self._step_idx += 1

        req_rate = float(self._traffic[min(self._step_idx, len(self._traffic) - 1)])
        next_state = self._observe_metrics(req_rate, self._prev_rps)
        self._prev_rps = req_rate
        self.current_state = next_state

        breakdown = self.reward_fn.compute(
            next_state=next_state,
            actual_delta=actual_delta,
            was_clipped=was_clipped,
        )

        terminated = False
        truncated = self._step_idx >= min(self.sim_config.episode_length, len(self._traffic) - 1)

        info: dict[str, Any] = {
            "state": next_state,
            "step": self._step_idx,
            "action_delta": actual_delta,
            "was_clipped": was_clipped,
            "reward_breakdown": breakdown.as_dict(),
            "sla_violated": breakdown.sla_violated,
            "replicas": next_state.replicas,
            "cpu_util": next_state.cpu_util,
            "latency_ms": next_state.latency_ms,
            "req_rate": next_state.req_rate,
            "step_cost_usd": breakdown.step_cost_usd,
            "hourly_cost_usd": breakdown.hourly_cost_usd,
            "monthly_cost_usd": breakdown.monthly_cost_usd,
        }
        return next_state.to_vector(self.mdp_config), breakdown.total, terminated, truncated, info
