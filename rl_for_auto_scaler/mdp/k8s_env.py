"""Live Kubernetes MDP environment with real resource cost calculation.

Interacts with a Kubernetes Deployment:
  - Scales Deployment replicas via `patch_namespaced_deployment_scale`
  - Reads CPU & memory usage from Kubernetes Metrics Server (`metrics.k8s.io/v1beta1`)
  - Reads real container resource requests/limits and optional Spot node labels
    to compute actual USD infrastructure cost via ResourceCostModel
  - Probes the Service endpoint for p95 latency & RPS, with fatal outage termination
"""

from __future__ import annotations

import concurrent.futures
import logging
import re
import time
from typing import Any

import numpy as np
import requests

from ..config import KubernetesEnvConfig, MDPConfig
from .definitions import ActionSpace, AutoScalerState, RewardFunction

try:
    from kubernetes import client as k8s_client
    from kubernetes import config as k8s_config
except ImportError:  # pragma: no cover - optional runtime guard
    k8s_client = None  # type: ignore
    k8s_config = None  # type: ignore

logger = logging.getLogger(__name__)

_QTY_RE = re.compile(r"^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*$")

_CPU_SUFFIX_TO_CORES: dict[str, float] = {
    "": 1.0,
    "n": 1e-9,
    "u": 1e-6,
    "m": 1e-3,
    "k": 1e3,
}

_MEM_SUFFIX_TO_GIB: dict[str, float] = {
    "": 1.0 / (1024.0**3),
    "Ki": 1024.0 / (1024.0**3),
    "Mi": (1024.0**2) / (1024.0**3),
    "Gi": 1.0,
    "Ti": 1024.0,
    "K": 1e3 / (1024.0**3),
    "k": 1e3 / (1024.0**3),
    "M": 1e6 / (1024.0**3),
    "G": 1e9 / (1024.0**3),
    "T": 1e12 / (1024.0**3),
}


def parse_k8s_cpu_cores(quantity: str | int | float | None) -> float:
    """Parse a Kubernetes CPU quantity string (e.g., '500m', '250000000n', '2') into cores."""
    if quantity is None:
        return 0.0
    if isinstance(quantity, (int, float)):
        return max(0.0, float(quantity))
    match = _QTY_RE.match(str(quantity))
    if not match:
        return 0.0
    value = float(match.group(1))
    suffix = match.group(2)
    return max(0.0, value * _CPU_SUFFIX_TO_CORES.get(suffix, 1.0))


def parse_k8s_memory_gib(quantity: str | int | float | None) -> float:
    """Parse a Kubernetes memory quantity string (e.g., '256Mi', '1Gi', '512Ki') into GiB."""
    if quantity is None:
        return 0.0
    if isinstance(quantity, (int, float)):
        return max(0.0, float(quantity) / (1024.0**3))
    match = _QTY_RE.match(str(quantity))
    if not match:
        return 0.0
    value = float(match.group(1))
    suffix = match.group(2)
    return max(0.0, value * _MEM_SUFFIX_TO_GIB.get(suffix, 1.0 / (1024.0**3)))


def _is_spot_node_labels(labels: dict[str, str] | None) -> bool:
    if not labels:
        return False
    if str(labels.get("eks.amazonaws.com/capacityType", "")).upper() == "SPOT":
        return True
    if str(labels.get("karpenter.sh/capacity-type", "")).lower() == "spot":
        return True
    if str(labels.get("cloud.google.com/gke-spot", "")).lower() == "true":
        return True
    if str(labels.get("cloud.google.com/gke-preemptible", "")).lower() == "true":
        return True
    if str(labels.get("kubernetes.azure.com/scalesetpriority", "")).lower() == "spot":
        return True
    return False


class KubernetesLiveEnv:
    """Live Kubernetes MDP environment sharing the exact MDP interface of the simulator."""

    def __init__(
        self,
        mdp_config: MDPConfig | None = None,
        k8s_env_config: KubernetesEnvConfig | None = None,
        apps_v1: Any | None = None,
        core_v1: Any | None = None,
        custom_objects: Any | None = None,
    ) -> None:
        self.mdp_config = mdp_config or MDPConfig()
        self.k8s_config = k8s_env_config or KubernetesEnvConfig()
        self.action_space = ActionSpace(self.mdp_config)
        self.reward_fn = RewardFunction(self.mdp_config)
        self.state_dim = AutoScalerState.state_dim()
        self.action_dim = self.action_space.n

        if apps_v1 is not None and core_v1 is not None and custom_objects is not None:
            self.apps_v1 = apps_v1
            self.core_v1 = core_v1
            self.custom_objects = custom_objects
        else:
            if k8s_client is None or k8s_config is None:
                raise ImportError(
                    "The 'kubernetes' Python package is required for KubernetesLiveEnv."
                )
            self._load_kube_auth()
            self.apps_v1 = apps_v1 or k8s_client.AppsV1Api()
            self.core_v1 = core_v1 or k8s_client.CoreV1Api()
            self.custom_objects = custom_objects or k8s_client.CustomObjectsApi()

        self._step_idx: int = 0
        self._prev_rps: float = 0.0
        self._consecutive_outages: int = 0
        self._last_all_probes_failed: bool = False
        self._last_vcpu_per_replica: float = self.mdp_config.cost.vcpu_per_replica
        self._last_mem_gib_per_replica: float = self.mdp_config.cost.mem_gib_per_replica
        self._last_spot_ratio: float = self.mdp_config.cost.spot_ratio
        self._last_ready_replicas: int = 0
        self.current_state: AutoScalerState | None = None

    def _load_kube_auth(self) -> None:
        if self.k8s_config.kubeconfig_path:
            k8s_config.load_kube_config(
                config_file=self.k8s_config.kubeconfig_path,
                context=self.k8s_config.kube_context,
            )
            return
        try:
            k8s_config.load_incluster_config()
        except Exception:
            k8s_config.load_kube_config(context=self.k8s_config.kube_context)

    def _read_deployment_spec(self) -> tuple[int, int, float, float, float, float]:
        """Read (spec_replicas, ready_replicas, req_cpu, req_mem_gib, lim_cpu, lim_mem_gib)."""
        dep = self.apps_v1.read_namespaced_deployment(
            name=self.k8s_config.deployment_name,
            namespace=self.k8s_config.namespace,
        )
        spec_replicas = int(getattr(dep.spec, "replicas", None) or 0)
        status = getattr(dep, "status", None)
        ready_replicas = int(getattr(status, "ready_replicas", None) or 0)

        containers = getattr(getattr(getattr(dep.spec, "template", None), "spec", None), "containers", None) or []
        req_cpu = 0.0
        req_mem = 0.0
        lim_cpu = 0.0
        lim_mem = 0.0
        for container in containers:
            res = getattr(container, "resources", None)
            requests_map = getattr(res, "requests", None) or {}
            limits_map = getattr(res, "limits", None) or {}
            req_cpu += parse_k8s_cpu_cores(requests_map.get("cpu"))
            req_mem += parse_k8s_memory_gib(requests_map.get("memory"))
            lim_cpu += parse_k8s_cpu_cores(limits_map.get("cpu"))
            lim_mem += parse_k8s_memory_gib(limits_map.get("memory"))

        # Billing allocation defaults to requests -> limits -> CostConfig fallback
        bill_cpu = req_cpu or lim_cpu or self.mdp_config.cost.vcpu_per_replica
        bill_mem = req_mem or lim_mem or self.mdp_config.cost.mem_gib_per_replica
        cap_cpu = lim_cpu or req_cpu or self.mdp_config.cost.vcpu_per_replica
        cap_mem = lim_mem or req_mem or self.mdp_config.cost.mem_gib_per_replica
        return spec_replicas, ready_replicas, bill_cpu, bill_mem, cap_cpu, cap_mem

    def _scale_deployment(self, target_replicas: int) -> None:
        self.apps_v1.patch_namespaced_deployment_scale(
            name=self.k8s_config.deployment_name,
            namespace=self.k8s_config.namespace,
            body={"spec": {"replicas": int(target_replicas)}},
        )

    def _collect_pod_utilization(
        self, cpu_limit_cores: float, mem_limit_gib: float
    ) -> tuple[float, float]:
        """Query Kubernetes Metrics Server for mean Pod CPU & memory utilization."""
        try:
            resp = self.custom_objects.list_namespaced_custom_object(
                group="metrics.k8s.io",
                version="v1beta1",
                namespace=self.k8s_config.namespace,
                plural="pods",
                label_selector=self.k8s_config.pod_label_selector,
            )
        except Exception as exc:
            logger.warning(
                "Failed to query Kubernetes metrics-server (metrics.k8s.io/v1beta1): %s",
                exc,
            )
            return 0.0, 0.0

        items = resp.get("items", []) if isinstance(resp, dict) else []
        if not items:
            logger.warning(
                "No pod metrics found for selector '%s' in namespace '%s'.",
                self.k8s_config.pod_label_selector,
                self.k8s_config.namespace,
            )
            return 0.0, 0.0

        cpu_utils: list[float] = []
        mem_utils: list[float] = []
        cpu_denom = max(cpu_limit_cores, 1e-3)
        mem_denom = max(mem_limit_gib, 1e-4)

        for pod_metric in items:
            pod_cpu = 0.0
            pod_mem = 0.0
            for c_metric in pod_metric.get("containers", []):
                usage = c_metric.get("usage", {})
                pod_cpu += parse_k8s_cpu_cores(usage.get("cpu"))
                pod_mem += parse_k8s_memory_gib(usage.get("memory"))
            cpu_utils.append(float(np.clip(pod_cpu / cpu_denom, 0.0, 1.5)))
            mem_utils.append(float(np.clip(pod_mem / mem_denom, 0.0, 1.0)))

        return float(np.mean(cpu_utils)), float(np.mean(mem_utils))

    def _detect_spot_ratio(self) -> float:
        """Detect fraction of running Pods scheduled on Spot / Preemptible nodes."""
        if not self.k8s_config.use_spot_node_detection:
            return self.mdp_config.cost.spot_ratio
        try:
            pod_list = self.core_v1.list_namespaced_pod(
                namespace=self.k8s_config.namespace,
                label_selector=self.k8s_config.pod_label_selector,
            )
            pods = getattr(pod_list, "items", None) or []
            scheduled_nodes = [
                getattr(getattr(p, "spec", None), "node_name", None)
                for p in pods
                if getattr(getattr(p, "spec", None), "node_name", None)
            ]
            if not scheduled_nodes:
                return self.mdp_config.cost.spot_ratio

            node_spot_cache: dict[str, bool] = {}
            spot_count = 0
            for node_name in scheduled_nodes:
                if node_name not in node_spot_cache:
                    node_obj = self.core_v1.read_node(name=node_name)
                    labels = getattr(getattr(node_obj, "metadata", None), "labels", None) or {}
                    node_spot_cache[node_name] = _is_spot_node_labels(labels)
                if node_spot_cache[node_name]:
                    spot_count += 1
            return float(spot_count / len(scheduled_nodes))
        except Exception as exc:
            logger.debug("Spot node detection skipped (falling back to config spot_ratio): %s", exc)
            return self.mdp_config.cost.spot_ratio

    def _probe_http_metrics(self, active_replicas: int = 1) -> tuple[float, float, bool]:
        """Send concurrent HTTP requests to measure p95 latency (ms), total RPS, and outage flag."""
        url = self.k8s_config.service_url
        n_req = max(1, self.k8s_config.probe_requests)
        timeout = self.k8s_config.probe_timeout_sec

        def _single_probe() -> tuple[float, float | None, bool]:
            t0 = time.perf_counter()
            try:
                resp = requests.get(url, timeout=timeout)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
            estimated_rps = float(np.mean(reported_rps_vals)) * max(1, active_replicas)
        else:
            estimated_rps = float((n_req - failed_probes) / wall_sec)
        return p95_latency, estimated_rps, all_probes_failed

    def observe(self) -> AutoScalerState:
        """Read the current Markov state directly from Kubernetes."""
        (
            spec_replicas,
            ready_replicas,
            bill_cpu,
            bill_mem,
            cap_cpu,
            cap_mem,
        ) = self._read_deployment_spec()

        self._last_ready_replicas = ready_replicas
        self._last_vcpu_per_replica = bill_cpu
        self._last_mem_gib_per_replica = bill_mem
        self._last_spot_ratio = self._detect_spot_ratio()

        cpu_util, mem_util = self._collect_pod_utilization(cap_cpu, cap_mem)
        active_replicas = ready_replicas if ready_replicas > 0 else max(1, spec_replicas)
        latency_ms, req_rate, all_probes_failed = self._probe_http_metrics(
            active_replicas=active_replicas
        )
        self._last_all_probes_failed = all_probes_failed
        req_trend = float(
            (req_rate - self._prev_rps) / max(self.mdp_config.max_expected_rps, 1.0)
        )
        self._prev_rps = req_rate

        return AutoScalerState(
            replicas=spec_replicas,
            cpu_util=cpu_util,
            mem_util=mem_util,
            latency_ms=latency_ms,
            req_rate=req_rate,
            req_trend=req_trend,
        )

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        del seed  # Live Kubernetes environment is non-deterministic
        self._step_idx = 0
        self._consecutive_outages = 0
        self._last_all_probes_failed = False

        spec_replicas, *_ = self._read_deployment_spec()
        init_replicas = int(
            np.clip(
                self.mdp_config.initial_replicas,
                self.mdp_config.min_replicas,
                self.mdp_config.max_replicas,
            )
        )
        if spec_replicas != init_replicas:
            self._scale_deployment(init_replicas)
            if self.k8s_config.step_interval_sec > 0:
                time.sleep(self.k8s_config.step_interval_sec)

        self._prev_rps = 0.0
        self.current_state = self.observe()
        return self.current_state.to_vector(self.mdp_config), {
            "state": self.current_state,
            "step": self._step_idx,
            "ready_replicas": self._last_ready_replicas,
            "consecutive_outages": self._consecutive_outages,
        }

    def step(self, action_idx: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self.current_state is None:
            self.current_state = self.observe()

        current_replicas, *_ = self._read_deployment_spec()
        target_replicas, actual_delta, was_clipped = self.action_space.apply(
            current_replicas, action_idx
        )

        if actual_delta != 0:
            logger.info(
                "Scaling K8s Deployment '%s/%s': %d -> %d (delta=%+d)",
                self.k8s_config.namespace,
                self.k8s_config.deployment_name,
                current_replicas,
                target_replicas,
                actual_delta,
            )
            self._scale_deployment(target_replicas)

        if self.k8s_config.step_interval_sec > 0:
            time.sleep(self.k8s_config.step_interval_sec)

        self._step_idx += 1
        next_state = self.observe()
        self.current_state = next_state

        step_dt = (
            self.k8s_config.step_interval_sec
            if self.k8s_config.step_interval_sec > 0
            else self.mdp_config.cost.step_duration_sec
        )
        breakdown = self.reward_fn.compute(
            next_state=next_state,
            actual_delta=actual_delta,
            was_clipped=was_clipped,
            vcpu_per_replica=self._last_vcpu_per_replica,
            mem_gib_per_replica=self._last_mem_gib_per_replica,
            spot_ratio=self._last_spot_ratio,
            step_duration_sec=step_dt,
        )

        if self._last_all_probes_failed:
            self._consecutive_outages += 1
        else:
            self._consecutive_outages = 0

        fatal_outage = (
            self.k8s_config.max_consecutive_outages > 0
            and self._consecutive_outages >= self.k8s_config.max_consecutive_outages
        )
        total_reward = breakdown.total
        if fatal_outage:
            total_reward -= self.k8s_config.outage_terminal_penalty
            logger.error(
                "Fatal outage on K8s Deployment '%s/%s': all HTTP probes failed for %d consecutive steps. "
                "Terminating episode with penalty -%.2f.",
                self.k8s_config.namespace,
                self.k8s_config.deployment_name,
                self._consecutive_outages,
                self.k8s_config.outage_terminal_penalty,
            )

        terminated = fatal_outage
        truncated = not terminated and self._step_idx >= self.k8s_config.episode_length

        info: dict[str, Any] = {
            "state": next_state,
            "step": self._step_idx,
            "action_delta": actual_delta,
            "was_clipped": was_clipped,
            "reward_breakdown": breakdown.as_dict(),
            "sla_violated": breakdown.sla_violated,
            "replicas": next_state.replicas,
            "ready_replicas": self._last_ready_replicas,
            "cpu_util": next_state.cpu_util,
            "latency_ms": next_state.latency_ms,
            "req_rate": next_state.req_rate,
            "vcpu_per_replica": self._last_vcpu_per_replica,
            "mem_gib_per_replica": self._last_mem_gib_per_replica,
            "spot_ratio": self._last_spot_ratio,
            "step_cost_usd": breakdown.step_cost_usd,
            "hourly_cost_usd": breakdown.hourly_cost_usd,
            "monthly_cost_usd": breakdown.monthly_cost_usd,
            "all_probes_failed": self._last_all_probes_failed,
            "consecutive_outages": self._consecutive_outages,
            "fatal_outage": fatal_outage,
        }
        return next_state.to_vector(self.mdp_config), float(total_reward), terminated, truncated, info
