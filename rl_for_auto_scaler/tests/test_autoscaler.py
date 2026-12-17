"""Unit and integration tests for the RL Docker Swarm Auto-Scaler."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests
import torch

from rl_for_auto_scaler.agents import DQNAgent, RuleBasedAutoScaler, TabularQAgent
from rl_for_auto_scaler.config import (
    CostConfig,
    DQNConfig,
    KubernetesEnvConfig,
    MDPConfig,
    SimulatorConfig,
    SwarmEnvConfig,
    TabularQConfig,
)
from rl_for_auto_scaler.mdp import (
    ActionSpace,
    AutoScalerState,
    DockerSwarmLiveEnv,
    DockerSwarmSimulatorEnv,
    KubernetesLiveEnv,
    ResourceCostModel,
    RewardFunction,
    StateDiscretizer,
    parse_k8s_cpu_cores,
    parse_k8s_memory_gib,
)


def test_mdp_state_normalization_and_tensor():
    cfg = MDPConfig(min_replicas=1, max_replicas=10, sla_latency_ms=200.0, max_expected_rps=400.0)
    state = AutoScalerState(
        replicas=5,
        cpu_util=0.75,
        mem_util=0.5,
        latency_ms=100.0,
        req_rate=200.0,
        req_trend=0.1,
    )
    vec = state.to_vector(cfg)
    assert vec.shape == (6,)
    assert vec.dtype == np.float32
    assert np.all(vec >= 0.0) and np.all(vec <= 1.0)

    tensor = state.to_tensor(cfg)
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape == (6,)


def test_action_space_clipping():
    cfg = MDPConfig(min_replicas=1, max_replicas=5, action_deltas=(-2, -1, 0, 1, 2))
    space = ActionSpace(cfg)

    target, delta, clipped = space.apply(current_replicas=1, action_idx=0)  # -2 at min
    assert target == 1 and delta == 0 and clipped is True

    target, delta, clipped = space.apply(current_replicas=4, action_idx=4)  # +2 near max
    assert target == 5 and delta == 1 and clipped is True

    target, delta, clipped = space.apply(current_replicas=3, action_idx=3)  # +1 valid
    assert target == 4 and delta == 1 and clipped is False


def test_reward_prefers_lower_cost_under_sla_and_penalizes_sla_breach():
    cfg = MDPConfig(min_replicas=1, max_replicas=10, sla_latency_ms=200.0)
    rf = RewardFunction(cfg)

    lean_ok = AutoScalerState(replicas=2, cpu_util=0.55, mem_util=0.4, latency_ms=90.0, req_rate=80.0, req_trend=0.0)
    wasteful_ok = AutoScalerState(replicas=9, cpu_util=0.15, mem_util=0.2, latency_ms=40.0, req_rate=80.0, req_trend=0.0)
    sla_breach = AutoScalerState(replicas=2, cpu_util=1.10, mem_util=0.8, latency_ms=420.0, req_rate=180.0, req_trend=0.2)

    r_lean = rf.compute(lean_ok, actual_delta=0, was_clipped=False)
    r_waste = rf.compute(wasteful_ok, actual_delta=0, was_clipped=False)
    r_breach = rf.compute(sla_breach, actual_delta=0, was_clipped=False)

    assert r_lean.total > r_waste.total
    assert r_waste.total > r_breach.total
    assert r_lean.sla_violated is False
    assert r_breach.sla_violated is True


def test_state_discretizer_bounds():
    disc = StateDiscretizer((5, 5, 3, 4, 5, 3))
    idx_zero = disc.encode(np.zeros(6, dtype=np.float32))
    idx_one = disc.encode(np.ones(6, dtype=np.float32))
    assert idx_zero == 0
    assert idx_one == disc.num_states - 1


def test_simulator_env_rollout_and_warmup():
    env = DockerSwarmSimulatorEnv(
        mdp_config=MDPConfig(),
        sim_config=SimulatorConfig(episode_length=25),
        seed=7,
    )
    obs, info = env.reset(seed=7)
    assert obs.shape == (6,)
    assert "state" in info

    steps = 0
    done = False
    while not done:
        action = env.action_space.sample(env.rng)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (6,)
        assert isinstance(reward, float)
        assert env.mdp_config.min_replicas <= info["replicas"] <= env.mdp_config.max_replicas
        done = terminated or truncated
        steps += 1
    assert steps == 25


def test_dqn_agent_update_and_checkpoint(tmp_path: Path):
    cfg = DQNConfig(batch_size=8, min_buffer_size=8, hidden_dims=(32, 32))
    agent = DQNAgent(state_dim=6, action_dim=5, config=cfg, seed=123)

    env = DockerSwarmSimulatorEnv(sim_config=SimulatorConfig(episode_length=20), seed=123)
    obs, _ = env.reset(seed=123)
    saw_loss = False
    for _ in range(15):
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        metrics = agent.update(obs, action, reward, next_obs, terminated)
        if "loss" in metrics:
            assert np.isfinite(metrics["loss"])
            saw_loss = True
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()
    assert saw_loss

    ckpt_path = tmp_path / "dqn.pt"
    agent.save(ckpt_path)
    loaded = DQNAgent(state_dim=6, action_dim=5, config=cfg, seed=999)
    loaded.load(ckpt_path)
    assert np.allclose(agent.predict_q_values(obs), loaded.predict_q_values(obs))


def test_tabular_q_agent_update_and_checkpoint(tmp_path: Path):
    agent = TabularQAgent(action_dim=5, config=TabularQConfig(), seed=42)
    s = np.array([0.2, 0.5, 0.3, 0.25, 0.4, 0.5], dtype=np.float32)
    ns = np.array([0.3, 0.4, 0.3, 0.2, 0.4, 0.5], dtype=np.float32)

    metrics = agent.update(s, action=3, reward=0.8, next_state=ns, done=False)
    assert metrics["td_error"] > 0.0

    ckpt_path = tmp_path / "tabular.pt"
    agent.save(ckpt_path)
    loaded = TabularQAgent(action_dim=5, config=TabularQConfig(), seed=1)
    loaded.load(ckpt_path)
    assert torch.allclose(agent.q_table, loaded.q_table)


def test_rule_based_scaler_direction():
    scaler = RuleBasedAutoScaler(MDPConfig())
    high_cpu_state = np.array([0.2, 0.9 / 1.5, 0.5, 0.2, 0.5, 0.5], dtype=np.float32)
    low_cpu_state = np.array([0.5, 0.15 / 1.5, 0.2, 0.1, 0.1, 0.5], dtype=np.float32)
    # Action deltas (-2, -1, 0, +1, +2) -> scale up is index 3 or 4, scale down is index 1
    assert scaler.action_space.index_to_delta(scaler.select_action(high_cpu_state)) > 0
    assert scaler.action_space.index_to_delta(scaler.select_action(low_cpu_state)) < 0


def test_live_swarm_env_with_mocked_docker_and_http():
    mock_service = MagicMock()
    mock_service.attrs = {"Spec": {"Mode": {"Replicated": {"Replicas": 2}}}}

    def _scale_side_effect(n: int):
        mock_service.attrs["Spec"]["Mode"]["Replicated"]["Replicas"] = n

    mock_service.scale.side_effect = _scale_side_effect

    mock_container = MagicMock()
    mock_container.attrs = {"HostConfig": {"NanoCpus": 500_000_000}}  # 0.5 vCPU limit
    mock_container.stats.return_value = {
        "cpu_stats": {
            "cpu_usage": {"total_usage": 2_000_000_000},
            "system_cpu_usage": 10_000_000_000,
            "online_cpus": 2,
        },
        "precpu_stats": {
            "cpu_usage": {"total_usage": 1_000_000_000},
            "system_cpu_usage": 6_000_000_000,
        },
        "memory_stats": {
            "usage": 128 * 1024 * 1024,
            "stats": {"cache": 16 * 1024 * 1024},
            "limit": 256 * 1024 * 1024,
        },
    }

    mock_client = MagicMock()
    mock_client.services.get.return_value = mock_service
    mock_client.containers.list.return_value = [mock_container]

    fake_resp = MagicMock()
    fake_resp.ok = True
    fake_resp.headers = {"Content-Type": "application/json"}
    fake_resp.json.return_value = {"rps": 60.0}

    swarm_cfg = SwarmEnvConfig(
        service_name="rl_autoscaler_web",
        service_url="http://localhost:8080/work",
        step_interval_sec=0.0,
        probe_requests=3,
        episode_length=5,
    )

    with patch("rl_for_auto_scaler.mdp.swarm_env.requests.get", return_value=fake_resp):
        env = DockerSwarmLiveEnv(
            mdp_config=MDPConfig(),
            swarm_config=swarm_cfg,
            docker_client=mock_client,
        )
        obs, info = env.reset()
        assert obs.shape == (6,)
        assert info["state"].replicas == 2
        # 0.5 cores used / 0.5 vCPU limit => 1.0 (100% of container quota)
        assert np.isclose(info["state"].cpu_util, 1.0, atol=1e-4)
        # 60 RPS per replica * 2 replicas => 120 cluster RPS
        assert np.isclose(info["state"].req_rate, 120.0, atol=1e-4)

        # Action index 3 => delta +1 -> target replicas = 3
        next_obs, reward, terminated, truncated, step_info = env.step(3)
        assert next_obs.shape == (6,)
        assert isinstance(reward, float)
        assert terminated is False and truncated is False
        assert step_info["replicas"] == 3
        mock_service.scale.assert_called_once_with(3)


def test_live_swarm_env_fatal_outage_termination():
    mock_service = MagicMock()
    mock_service.attrs = {"Spec": {"Mode": {"Replicated": {"Replicas": 2}}}}
    mock_client = MagicMock()
    mock_client.services.get.return_value = mock_service
    mock_client.containers.list.return_value = []

    fake_ok = MagicMock()
    fake_ok.ok = True
    fake_ok.headers = {"Content-Type": "application/json"}
    fake_ok.json.return_value = {"rps": 40.0}

    swarm_cfg = SwarmEnvConfig(
        service_name="rl_autoscaler_web",
        service_url="http://localhost:8080/work",
        step_interval_sec=0.0,
        probe_requests=3,
        probe_timeout_sec=1.0,
        episode_length=30,
        max_consecutive_outages=10,
        outage_terminal_penalty=20.0,
    )

    env = DockerSwarmLiveEnv(
        mdp_config=MDPConfig(),
        swarm_config=swarm_cfg,
        docker_client=mock_client,
    )

    with patch("rl_for_auto_scaler.mdp.swarm_env.requests.get", return_value=fake_ok):
        env.reset()

    # 3 consecutive timeouts then 1 healthy recovery should reset outage counter to 0
    with patch("rl_for_auto_scaler.mdp.swarm_env.requests.get", side_effect=requests.Timeout):
        for expected in range(1, 4):
            _, _, terminated, truncated, info = env.step(2)  # HOLD
            assert terminated is False and truncated is False
            assert info["all_probes_failed"] is True
            assert info["consecutive_outages"] == expected
            assert info["req_rate"] == 0.0

    with patch("rl_for_auto_scaler.mdp.swarm_env.requests.get", return_value=fake_ok):
        _, _, terminated, _, info = env.step(2)
        assert terminated is False
        assert info["all_probes_failed"] is False
        assert info["consecutive_outages"] == 0

    # 10 consecutive all-probe timeouts must trigger fatal failure termination + terminal penalty
    reward_step_9 = 0.0
    with patch("rl_for_auto_scaler.mdp.swarm_env.requests.get", side_effect=requests.Timeout):
        for expected in range(1, 10):
            _, reward, terminated, truncated, info = env.step(2)
            assert terminated is False and truncated is False
            assert info["consecutive_outages"] == expected
            assert info["fatal_outage"] is False
            reward_step_9 = reward

        _, reward_step_10, terminated, truncated, info = env.step(2)
        assert terminated is True
        assert truncated is False
        assert info["consecutive_outages"] == 10
        assert info["fatal_outage"] is True
        assert np.isclose(reward_step_10, reward_step_9 - swarm_cfg.outage_terminal_penalty, atol=1e-5)


def test_deploy_autoscaler_missing_checkpoint_and_online_fallback(tmp_path: Path):
    from rl_for_auto_scaler.deploy_autoscaler import load_trained_agent

    missing = tmp_path / "nonexistent.pt"
    try:
        load_trained_agent("dqn", missing, state_dim=6, action_dim=5, online_update=False)
        assert False, "Expected FileNotFoundError for missing checkpoint"
    except FileNotFoundError as exc:
        assert "rl_for_auto_scaler.train" in str(exc)

    fresh_agent = load_trained_agent("dqn", None, state_dim=6, action_dim=5, online_update=True)
    assert isinstance(fresh_agent, DQNAgent)


def test_real_resource_cost_model_and_spot_discount():
    on_demand_cfg = CostConfig(
        provider="aws_eks_fargate_seoul",
        vcpu_per_replica=0.50,
        mem_gib_per_replica=0.25,
        spot_ratio=0.0,
        step_duration_sec=15.0,
    )
    model = ResourceCostModel(on_demand_cfg)

    est_full = model.estimate(replicas=10, max_replicas=10)
    est_half = model.estimate(replicas=5, max_replicas=10)
    est_spot = model.estimate(replicas=5, max_replicas=10, spot_ratio=1.0)

    assert np.isclose(est_full.normalized_cost, 1.0, atol=1e-6)
    assert np.isclose(est_half.normalized_cost, 0.5, atol=1e-6)
    assert est_spot.hourly_cost_usd < est_half.hourly_cost_usd
    assert est_spot.normalized_cost < est_half.normalized_cost
    assert np.isclose(est_half.monthly_cost_usd, est_half.hourly_cost_usd * 730.0, atol=1e-6)

    # Custom pricing override
    custom_model = ResourceCostModel(
        CostConfig(
            provider="custom",
            vcpu_per_replica=1.0,
            mem_gib_per_replica=2.0,
            vcpu_price_per_hour=0.10,
            mem_gib_price_per_hour=0.01,
            step_duration_sec=3600.0,
        )
    )
    est_custom = custom_model.estimate(replicas=2, max_replicas=4)
    # 2 * (1.0*0.10 + 2.0*0.01) = $0.24/hr
    assert np.isclose(est_custom.hourly_cost_usd, 0.24, atol=1e-6)
    assert np.isclose(est_custom.step_cost_usd, 0.24, atol=1e-6)


def test_k8s_quantity_parsers():
    assert np.isclose(parse_k8s_cpu_cores("500m"), 0.5, atol=1e-6)
    assert np.isclose(parse_k8s_cpu_cores("250000000n"), 0.25, atol=1e-6)
    assert np.isclose(parse_k8s_cpu_cores("2"), 2.0, atol=1e-6)
    assert np.isclose(parse_k8s_memory_gib("256Mi"), 0.25, atol=1e-6)
    assert np.isclose(parse_k8s_memory_gib("1Gi"), 1.0, atol=1e-6)
    assert np.isclose(parse_k8s_memory_gib("524288Ki"), 0.5, atol=1e-6)


def test_kubernetes_live_env_scaling_cost_and_outage():
    # Mock Deployment with 2 replicas, 250m/128Mi requests, 500m/256Mi limits
    mock_container = MagicMock()
    mock_container.resources.requests = {"cpu": "250m", "memory": "128Mi"}
    mock_container.resources.limits = {"cpu": "500m", "memory": "256Mi"}

    mock_dep = MagicMock()
    mock_dep.spec.replicas = 2
    mock_dep.status.ready_replicas = 2
    mock_dep.spec.template.spec.containers = [mock_container]

    apps_v1 = MagicMock()
    apps_v1.read_namespaced_deployment.return_value = mock_dep

    def _patch_scale(name: str, namespace: str, body: dict):
        del name, namespace
        mock_dep.spec.replicas = body["spec"]["replicas"]
        mock_dep.status.ready_replicas = body["spec"]["replicas"]

    apps_v1.patch_namespaced_deployment_scale.side_effect = _patch_scale

    # Mock 2 Pods: 1 on SPOT node, 1 on ON_DEMAND node => spot_ratio = 0.5
    pod_spot = MagicMock()
    pod_spot.spec.node_name = "node-spot-1"
    pod_od = MagicMock()
    pod_od.spec.node_name = "node-od-1"
    pod_list = MagicMock()
    pod_list.items = [pod_spot, pod_od]

    node_spot = MagicMock()
    node_spot.metadata.labels = {"eks.amazonaws.com/capacityType": "SPOT"}
    node_od = MagicMock()
    node_od.metadata.labels = {"eks.amazonaws.com/capacityType": "ON_DEMAND"}

    core_v1 = MagicMock()
    core_v1.list_namespaced_pod.return_value = pod_list
    core_v1.read_node.side_effect = lambda name: node_spot if name == "node-spot-1" else node_od

    # Mock metrics-server: 250m CPU (50% of 500m limit), 128Mi mem (50% of 256Mi limit)
    custom_objects = MagicMock()
    custom_objects.list_namespaced_custom_object.return_value = {
        "items": [
            {"containers": [{"usage": {"cpu": "250m", "memory": "128Mi"}}]},
            {"containers": [{"usage": {"cpu": "250m", "memory": "128Mi"}}]},
        ]
    }

    fake_ok = MagicMock()
    fake_ok.ok = True
    fake_ok.headers = {"Content-Type": "application/json"}
    fake_ok.json.return_value = {"rps": 50.0}

    k8s_cfg = KubernetesEnvConfig(
        deployment_name="rl-autoscaler-web",
        namespace="default",
        pod_label_selector="app=rl-autoscaler-web",
        service_url="http://localhost:8080/work",
        step_interval_sec=0.0,
        probe_requests=3,
        probe_timeout_sec=1.0,
        episode_length=30,
        max_consecutive_outages=10,
        outage_terminal_penalty=20.0,
    )

    env = KubernetesLiveEnv(
        mdp_config=MDPConfig(),
        k8s_env_config=k8s_cfg,
        apps_v1=apps_v1,
        core_v1=core_v1,
        custom_objects=custom_objects,
    )

    with patch("rl_for_auto_scaler.mdp.k8s_env.requests.get", return_value=fake_ok):
        obs, info = env.reset()
        assert obs.shape == (6,)
        assert info["state"].replicas == 2
        assert np.isclose(info["state"].cpu_util, 0.5, atol=1e-4)
        assert np.isclose(info["state"].mem_util, 0.5, atol=1e-4)
        assert np.isclose(info["state"].req_rate, 100.0, atol=1e-4)

        # Action index 3 => delta +1 -> target replicas = 3
        next_obs, reward, terminated, truncated, step_info = env.step(3)
        assert next_obs.shape == (6,)
        assert terminated is False and truncated is False
        assert step_info["replicas"] == 3
        assert np.isclose(step_info["spot_ratio"], 0.5, atol=1e-6)
        assert np.isclose(step_info["vcpu_per_replica"], 0.25, atol=1e-6)
        assert np.isclose(step_info["mem_gib_per_replica"], 0.125, atol=1e-6)
        assert step_info["monthly_cost_usd"] > 0.0
        apps_v1.patch_namespaced_deployment_scale.assert_called_once_with(
            name="rl-autoscaler-web",
            namespace="default",
            body={"spec": {"replicas": 3}},
        )

    # Verify 10 consecutive HTTP probe timeouts terminate K8s episode with fatal penalty
    with patch("rl_for_auto_scaler.mdp.k8s_env.requests.get", side_effect=requests.Timeout):
        prev_reward = 0.0
        for expected in range(1, 10):
            _, prev_reward, terminated, truncated, step_info = env.step(2)
            assert terminated is False and truncated is False
            assert step_info["consecutive_outages"] == expected

        _, terminal_reward, terminated, truncated, step_info = env.step(2)
        assert terminated is True and truncated is False
        assert step_info["fatal_outage"] is True
        assert np.isclose(terminal_reward, prev_reward - k8s_cfg.outage_terminal_penalty, atol=1e-5)
