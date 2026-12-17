"""Configuration dataclasses for the RL Auto-Scaler (Docker Swarm & Kubernetes)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CostConfig:
    """Real cloud resource pricing parameters for cost-based rewards & USD reporting."""

    # Preset pricing table key:
    # "aws_eks_fargate_seoul", "aws_eks_fargate_us_east", "gke_autopilot_seoul", or "custom"
    provider: str = "aws_eks_fargate_seoul"

    # Default per-replica resource allocation (overridden dynamically by live K8s Pod specs)
    vcpu_per_replica: float = 0.50
    mem_gib_per_replica: float = 0.25  # 256 MiB

    # Optional explicit USD/hour overrides (takes precedence over provider preset when set)
    vcpu_price_per_hour: float | None = None
    mem_gib_price_per_hour: float | None = None

    # Optional Spot / Preemptible capacity mix (0.0 = 100% On-Demand, 1.0 = 100% Spot)
    spot_ratio: float = 0.0
    spot_discount: float = 0.65

    # Duration of one MDP control step in seconds for per-step USD billing calculation
    step_duration_sec: float = 15.0


@dataclass
class MDPConfig:
    """MDP state, action, and reward parameters."""

    # Scaling bounds for the target service / deployment
    min_replicas: int = 1
    max_replicas: int = 10
    initial_replicas: int = 2

    # Discrete action deltas: e.g. (-2, -1, 0, +1, +2)
    action_deltas: tuple[int, ...] = (-2, -1, 0, 1, 2)

    # SLA & performance targets
    sla_latency_ms: float = 200.0
    max_expected_rps: float = 400.0
    cpu_overload_threshold: float = 0.80
    cpu_underload_threshold: float = 0.25

    # Reward weights (cost vs. performance vs. stability)
    sla_compliance_bonus: float = 1.0
    w_sla_breach: float = 2.0
    w_latency_excess: float = 2.5
    w_cpu_overload: float = 1.0
    w_cost: float = 1.2
    w_churn: float = 0.12
    w_invalid_action: float = 0.08

    # Real resource cost model configuration
    cost: CostConfig = field(default_factory=CostConfig)


@dataclass
class SimulatorConfig:
    """Parameters for the offline Docker Swarm simulator."""

    episode_length: int = 200
    replica_capacity_rps: float = 48.0  # Requests/sec per healthy replica at ~100% CPU
    base_latency_ms: float = 35.0
    warmup_effectiveness: float = 0.35  # Newly added replica provides 35% capacity during its first step
    base_mem_util: float = 0.18
    mem_per_load: float = 0.55
    noise_std: float = 0.03
    traffic_profile: str = "mixed"  # "diurnal", "bursty", "step", "mixed"


@dataclass
class SwarmEnvConfig:
    """Parameters for connecting to a live Docker Swarm cluster."""

    service_name: str = "rl_autoscaler_web"
    service_url: str = "http://localhost:8080/work"
    docker_base_url: str | None = None  # None -> uses DOCKER_HOST / default local socket
    step_interval_sec: float = 10.0  # Cooldown / observation window after scaling
    probe_requests: int = 12  # Number of HTTP probes to measure latency & RPS
    probe_timeout_sec: float = 3.0
    episode_length: int = 60
    max_consecutive_outages: int = 10  # Terminate episode on N consecutive all-probe failures/timeouts
    outage_terminal_penalty: float = 20.0  # Extra terminal penalty applied on fatal service outage


@dataclass
class KubernetesEnvConfig:
    """Parameters for connecting to a live Kubernetes cluster."""

    deployment_name: str = "rl-autoscaler-web"
    namespace: str = "default"
    pod_label_selector: str = "app=rl-autoscaler-web"
    service_url: str = "http://localhost:8080/work"
    kubeconfig_path: str | None = None  # None -> in-cluster first, then default ~/.kube/config
    kube_context: str | None = None  # Optional kubeconfig context (e.g. "orbstack", "kind-kind")
    step_interval_sec: float = 15.0  # Aligned with metrics-server default scrape interval
    probe_requests: int = 12
    probe_timeout_sec: float = 3.0
    episode_length: int = 60
    max_consecutive_outages: int = 10
    outage_terminal_penalty: float = 20.0
    use_spot_node_detection: bool = True  # Detect Spot/Preemptible node labels for real cost discount


@dataclass
class DQNConfig:
    """Hyperparameters for the PyTorch Double DQN agent."""

    hidden_dims: tuple[int, ...] = (128, 128)
    learning_rate: float = 5e-4
    gamma: float = 0.96
    batch_size: int = 64
    buffer_capacity: int = 50_000
    min_buffer_size: int = 500
    target_update_freq: int = 100  # Gradient steps between hard target syncs (or soft tau)
    tau: float = 0.005  # Soft update coefficient (if > 0, Polyak averaging is used)
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 15_000
    grad_clip_norm: float = 5.0
    double_dqn: bool = True
    device: str = "auto"  # "auto", "cpu", "cuda", "mps"


@dataclass
class TabularQConfig:
    """Hyperparameters for the PyTorch Tensor-based Tabular Q-Learning agent."""

    learning_rate: float = 0.12
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 18_000
    # Number of bins for each of the 6 state features
    state_bins: tuple[int, ...] = (5, 5, 3, 4, 5, 3)


@dataclass
class TrainConfig:
    """Top-level training configuration."""

    agent_type: str = "dqn"  # "dqn" or "tabular"
    env_mode: str = "simulator"  # "simulator", "swarm", or "k8s"
    episodes: int = 350
    eval_interval: int = 25
    eval_episodes: int = 5
    seed: int = 42
    save_dir: str = "artifacts"
    mdp: MDPConfig = field(default_factory=MDPConfig)
    simulator: SimulatorConfig = field(default_factory=SimulatorConfig)
    swarm: SwarmEnvConfig = field(default_factory=SwarmEnvConfig)
    k8s: KubernetesEnvConfig = field(default_factory=KubernetesEnvConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    tabular: TabularQConfig = field(default_factory=TabularQConfig)
