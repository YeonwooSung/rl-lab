"""Live Docker Swarm MDP environment using Docker SDK for Python.

Interacts with an actual Docker Swarm service:
  - Scales service replicas via `service.scale(target_replicas)`
  - Collects CPU & memory utilization across running service containers via Docker Stats API
  - Probes the Swarm service endpoint through the ingress routing mesh to measure latency & RPS
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from typing import Any

import numpy as np
import requests

from ..config import MDPConfig, SwarmEnvConfig
from .definitions import ActionSpace, AutoScalerState, RewardFunction

try:
    import docker
except ImportError:  # pragma: no cover - optional runtime guard
    docker = None  # type: ignore

logger = logging.getLogger(__name__)


class DockerSwarmLiveEnv:
    """Live Docker Swarm environment sharing the exact MDP interface of the simulator."""

    def __init__(
        self,
        mdp_config: MDPConfig | None = None,
        swarm_config: SwarmEnvConfig | None = None,
        docker_client: Any | None = None,
    ) -> None:
        self.mdp_config = mdp_config or MDPConfig()
        self.swarm_config = swarm_config or SwarmEnvConfig()
        self.action_space = ActionSpace(self.mdp_config)
        self.reward_fn = RewardFunction(self.mdp_config)
        self.state_dim = AutoScalerState.state_dim()
        self.action_dim = self.action_space.n

        if docker_client is not None:
            self.client = docker_client
        else:
            if docker is None:
                raise ImportError("The 'docker' Python package is required for DockerSwarmLiveEnv.")
            if self.swarm_config.docker_base_url:
                self.client = docker.DockerClient(base_url=self.swarm_config.docker_base_url)
            else:
                self.client = docker.from_env()

        self._step_idx: int = 0
        self._prev_rps: float = 0.0
        self._consecutive_outages: int = 0
        self._last_all_probes_failed: bool = False
        self.current_state: AutoScalerState | None = None

    def _get_service(self):
        return self.client.services.get(self.swarm_config.service_name)

    def _get_current_replicas(self, service: Any) -> int:
        spec = service.attrs.get("Spec", {})
        mode = spec.get("Mode", {})
        replicated = mode.get("Replicated", {})
        replicas = replicated.get("Replicas")
        if replicas is None:
            raise RuntimeError(
                f"Service '{self.swarm_config.service_name}' is not in Replicated mode."
            )
        return int(replicas)

    def _scale_service(self, service: Any, target_replicas: int) -> None:
        try:
            service.scale(target_replicas)
        except Exception as e:
            logger.warning(
                "Failed to scale service '%s' to %d replicas: %s. Falling back to update().",
                self.swarm_config.service_name,
                target_replicas,
                str(e),
            )
            # Fallback for older Docker daemon / SDK compatibility
            service.update(mode={"Replicated": {"Replicas": target_replicas}})

    @staticmethod
    def _extract_cpu_limit_cores(container: Any) -> float:
        """Extract configured CPU core limit from Docker container HostConfig (defaults to 1.0)."""
        attrs = getattr(container, "attrs", None)
        if not isinstance(attrs, dict):
            return 1.0
        host_cfg = attrs.get("HostConfig")
        if not isinstance(host_cfg, dict):
            return 1.0

        nano_cpus = host_cfg.get("NanoCpus") or 0
        if isinstance(nano_cpus, (int, float)) and nano_cpus > 0:
            return float(nano_cpus) / 1e9

        cpu_quota = host_cfg.get("CpuQuota") or 0
        cpu_period = host_cfg.get("CpuPeriod") or 0
        if isinstance(cpu_quota, (int, float)) and isinstance(cpu_period, (int, float)):
            if cpu_quota > 0 and cpu_period > 0:
                return float(cpu_quota) / float(cpu_period)
        return 1.0

    @staticmethod
    def _parse_container_stats(
        stats: dict[str, Any], cpu_limit_cores: float = 1.0
    ) -> tuple[float, float]:
        """Compute (cpu_util, mem_util) normalized against container resource limits."""
        cpu_stats = stats.get("cpu_stats", {})
        precpu_stats = stats.get("precpu_stats", {})

        cpu_usage = cpu_stats.get("cpu_usage", {}).get("total_usage", 0)
        precpu_usage = precpu_stats.get("cpu_usage", {}).get("total_usage", 0)
        system_cpu = cpu_stats.get("system_cpu_usage", 0)
        presystem_cpu = precpu_stats.get("system_cpu_usage", 0)

        cpu_delta = float(cpu_usage - precpu_usage)
        system_delta = float(system_cpu - presystem_cpu)
        online_cpus = (
            cpu_stats.get("online_cpus")
            or len(cpu_stats.get("cpu_usage", {}).get("percpu_usage") or [])
            or 1
        )
        if system_delta > 0.0 and cpu_delta >= 0.0:
            cores_used = (cpu_delta / system_delta) * float(online_cpus)
            cpu_util = cores_used / max(cpu_limit_cores, 1e-3)
        else:
            cpu_util = 0.0

        mem_stats = stats.get("memory_stats", {})
        mem_usage = float(mem_stats.get("usage", 0))
        mem_cache = float(mem_stats.get("stats", {}).get("cache", 0))
        mem_limit = float(mem_stats.get("limit", 1))
        mem_util = max(0.0, mem_usage - mem_cache) / max(mem_limit, 1.0)

        return float(np.clip(cpu_util, 0.0, 1.5)), float(np.clip(mem_util, 0.0, 1.0))

    def _collect_container_utilization(self) -> tuple[float, float]:
        """Gather mean CPU and memory utilization across local Swarm service containers."""
        containers = self.client.containers.list(
            filters={"label": f"com.docker.swarm.service.name={self.swarm_config.service_name}"}
        )
        if not containers:
            logger.warning(
                "No running local containers found for Swarm service '%s'.",
                self.swarm_config.service_name,
            )
            return 0.0, 0.0

        cpu_vals: list[float] = []
        mem_vals: list[float] = []
        for container in containers:
            try:
                snapshot = container.stats(stream=False)
                cpu_limit = self._extract_cpu_limit_cores(container)
                cpu_u, mem_u = self._parse_container_stats(snapshot, cpu_limit_cores=cpu_limit)
                cpu_vals.append(cpu_u)
                mem_vals.append(mem_u)
            except Exception as exc:  # pragma: no cover - defensive during rolling restarts
                logger.debug("Skipping stats for container %s: %s", getattr(container, "id", "?"), exc)

        if not cpu_vals:
            return 0.0, 0.0
        return float(np.mean(cpu_vals)), float(np.mean(mem_vals))

    def _probe_http_metrics(self, replicas: int = 1) -> tuple[float, float, bool]:
        """Send concurrent HTTP requests to measure p95 latency (ms), total RPS, and outage flag."""
        url = self.swarm_config.service_url
        n_req = max(1, self.swarm_config.probe_requests)
        timeout = self.swarm_config.probe_timeout_sec

        def _single_probe() -> tuple[float, float | None, bool]:
            t0 = time.perf_counter()
            try:
                resp = requests.get(url, timeout=timeout)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                # If the service exposes its own observed RPS in JSON, read it
                reported_rps: float | None = None
                if resp.ok and "application/json" in resp.headers.get("Content-Type", ""):
                    data = resp.json()
                    if isinstance(data, dict) and "rps" in data:
                        reported_rps = float(data["rps"])
                return elapsed_ms, reported_rps, False
            except requests.RequestException:
                return timeout * 1000.0, None, True

        t_start = time.perf_counter()
        latencies: list[float] = []
        reported_rps_vals: list[float] = []
        failed_probes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, n_req)) as pool:
            for lat_ms, rps_val, failed in pool.map(lambda _: _single_probe(), range(n_req)):
                latencies.append(lat_ms)
                if failed:
                    failed_probes += 1
                elif rps_val is not None:
                    reported_rps_vals.append(rps_val)
        wall_sec = max(time.perf_counter() - t_start, 1e-3)

        all_probes_failed = failed_probes == n_req
        p95_latency = float(np.percentile(latencies, 95))
        if all_probes_failed:
            estimated_rps = 0.0
        elif reported_rps_vals:
            # Each replica tracks its own local RPS, so scale by active replica count for cluster RPS
            estimated_rps = float(np.mean(reported_rps_vals)) * max(1, replicas)
        else:
            estimated_rps = float((n_req - failed_probes) / wall_sec)
        return p95_latency, estimated_rps, all_probes_failed

    def observe(self) -> AutoScalerState:
        """Read the current Markov state directly from Docker Swarm."""
        service = self._get_service()
        replicas = self._get_current_replicas(service)
        cpu_util, mem_util = self._collect_container_utilization()
        latency_ms, req_rate, all_probes_failed = self._probe_http_metrics(replicas=replicas)
        self._last_all_probes_failed = all_probes_failed
        req_trend = float(
            (req_rate - self._prev_rps) / max(self.mdp_config.max_expected_rps, 1.0)
        )
        self._prev_rps = req_rate

        return AutoScalerState(
            replicas=replicas,
            cpu_util=cpu_util,
            mem_util=mem_util,
            latency_ms=latency_ms,
            req_rate=req_rate,
            req_trend=req_trend,
        )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        del seed  # Live environment is non-deterministic
        self._step_idx = 0
        self._consecutive_outages = 0
        self._last_all_probes_failed = False
        service = self._get_service()
        init_replicas = int(
            np.clip(
                self.mdp_config.initial_replicas,
                self.mdp_config.min_replicas,
                self.mdp_config.max_replicas,
            )
        )
        if self._get_current_replicas(service) != init_replicas:
            self._scale_service(service, init_replicas)
            time.sleep(self.swarm_config.step_interval_sec)

        self._prev_rps = 0.0
        self.current_state = self.observe()
        return self.current_state.to_vector(self.mdp_config), {
            "state": self.current_state,
            "step": self._step_idx,
            "consecutive_outages": self._consecutive_outages,
        }

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_state is None:
            self.current_state = self.observe()

        service = self._get_service()
        current_replicas = self._get_current_replicas(service)
        target_replicas, actual_delta, was_clipped = self.action_space.apply(
            current_replicas, action_idx
        )

        if actual_delta != 0:
            logger.info(
                "Scaling Docker Swarm service '%s': %d -> %d (delta=%+d)",
                self.swarm_config.service_name,
                current_replicas,
                target_replicas,
                actual_delta,
            )
            self._scale_service(service, target_replicas)

        if self.swarm_config.step_interval_sec > 0:
            time.sleep(self.swarm_config.step_interval_sec)

        self._step_idx += 1
        next_state = self.observe()
        self.current_state = next_state

        step_dt = (
            self.swarm_config.step_interval_sec
            if self.swarm_config.step_interval_sec > 0
            else self.mdp_config.cost.step_duration_sec
        )
        breakdown = self.reward_fn.compute(
            next_state=next_state,
            actual_delta=actual_delta,
            was_clipped=was_clipped,
            step_duration_sec=step_dt,
        )

        if self._last_all_probes_failed:
            self._consecutive_outages += 1
        else:
            self._consecutive_outages = 0

        fatal_outage = (
            self.swarm_config.max_consecutive_outages > 0
            and self._consecutive_outages >= self.swarm_config.max_consecutive_outages
        )
        total_reward = breakdown.total
        if fatal_outage:
            total_reward -= self.swarm_config.outage_terminal_penalty
            logger.error(
                "Fatal outage on Swarm service '%s': all HTTP probes failed for %d consecutive steps. "
                "Terminating episode with penalty -%.2f.",
                self.swarm_config.service_name,
                self._consecutive_outages,
                self.swarm_config.outage_terminal_penalty,
            )

        terminated = fatal_outage
        truncated = not terminated and self._step_idx >= self.swarm_config.episode_length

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
            "all_probes_failed": self._last_all_probes_failed,
            "consecutive_outages": self._consecutive_outages,
            "fatal_outage": fatal_outage,
        }
        return next_state.to_vector(self.mdp_config), float(total_reward), terminated, truncated, info
