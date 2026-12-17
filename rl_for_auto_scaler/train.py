"""Train a PyTorch Q-Learning (Double DQN or Tabular Q) Auto-Scaler.

Examples:
    # Fast offline training in the Docker Swarm simulator (Double DQN)
    python -m rl_for_auto_scaler.train --agent dqn --episodes 350

    # Train PyTorch Tabular Q-Learning agent in the simulator
    python -m rl_for_auto_scaler.train --agent tabular --episodes 600

    # Online training directly against a live Docker Swarm service
    python -m rl_for_auto_scaler.train --agent dqn --env swarm --episodes 20 \
        --service-name rl_autoscaler_web --service-url http://localhost:8080/work
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .agents import BaseAgent, DQNAgent, RuleBasedAutoScaler, TabularQAgent
from .config import (
    CostConfig,
    DQNConfig,
    KubernetesEnvConfig,
    MDPConfig,
    SimulatorConfig,
    SwarmEnvConfig,
    TabularQConfig,
)
from .mdp import (
    CLOUD_PRICING_PRESETS,
    DockerSwarmLiveEnv,
    DockerSwarmSimulatorEnv,
    KubernetesLiveEnv,
)


def build_agent(
    agent_type: str,
    state_dim: int,
    action_dim: int,
    seed: int,
    dqn_cfg: DQNConfig | None = None,
    tab_cfg: TabularQConfig | None = None,
) -> BaseAgent:
    if agent_type == "dqn":
        return DQNAgent(state_dim=state_dim, action_dim=action_dim, config=dqn_cfg, seed=seed)
    if agent_type == "tabular":
        return TabularQAgent(action_dim=action_dim, config=tab_cfg, seed=seed)
    raise ValueError(f"Unsupported agent_type: {agent_type}")


def run_eval_episodes(
    agent: BaseAgent,
    mdp_cfg: MDPConfig,
    sim_cfg: SimulatorConfig,
    num_episodes: int = 5,
    base_seed: int = 10_000,
) -> dict[str, float]:
    """Evaluate a policy deterministically across fixed validation traffic traces."""
    returns: list[float] = []
    mean_replicas: list[float] = []
    sla_rates: list[float] = []
    mean_latencies: list[float] = []
    mean_monthly_costs: list[float] = []
    churn_counts: list[int] = []

    for i in range(num_episodes):
        env = DockerSwarmSimulatorEnv(mdp_config=mdp_cfg, sim_config=sim_cfg, seed=base_seed + i)
        obs, _ = env.reset(seed=base_seed + i)
        done = False
        ep_ret = 0.0
        reps: list[int] = []
        lats: list[float] = []
        monthly_costs: list[float] = []
        violations = 0
        churn = 0

        while not done:
            action = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_ret += reward
            reps.append(int(info["replicas"]))
            lats.append(float(info["latency_ms"]))
            monthly_costs.append(float(info.get("monthly_cost_usd", 0.0)))
            violations += int(bool(info["sla_violated"]))
            churn += int(info["action_delta"] != 0)

        steps = max(1, len(reps))
        returns.append(ep_ret)
        mean_replicas.append(float(np.mean(reps)))
        sla_rates.append(100.0 * violations / steps)
        mean_latencies.append(float(np.mean(lats)))
        mean_monthly_costs.append(float(np.mean(monthly_costs)))
        churn_counts.append(churn)

    return {
        "mean_return": float(np.mean(returns)),
        "mean_replicas": float(np.mean(mean_replicas)),
        "sla_violation_pct": float(np.mean(sla_rates)),
        "mean_latency_ms": float(np.mean(mean_latencies)),
        "mean_monthly_cost_usd": float(np.mean(mean_monthly_costs)),
        "mean_scaling_actions": float(np.mean(churn_counts)),
    }


def save_training_plot(history: list[dict[str, Any]], out_path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rl_autoscaler_mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes = [h["episode"] for h in history]
    returns = [h["return"] for h in history]
    replicas = [h["mean_replicas"] for h in history]
    sla_pct = [h["sla_violation_pct"] for h in history]

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)

    axes[0].plot(episodes, returns, alpha=0.35, label="Episode Return")
    if len(returns) >= 15:
        kernel = np.ones(15) / 15.0
        ma = np.convolve(returns, kernel, mode="valid")
        axes[0].plot(episodes[14:], ma, linewidth=2.0, label="15-ep Moving Avg")
    axes[0].set_ylabel("Episode Return")
    axes[0].set_title("PyTorch Q-Learning Docker Swarm Auto-Scaler Training")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(episodes, replicas, color="tab:green", alpha=0.7)
    axes[1].set_ylabel("Mean Replicas (Cost)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(episodes, sla_pct, color="tab:red", alpha=0.7)
    axes[2].set_ylabel("SLA Violation (%)")
    axes[2].set_xlabel("Episode")
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train(args: argparse.Namespace) -> tuple[BaseAgent, dict[str, Any]]:
    cost_cfg = CostConfig(
        provider=args.cost_provider,
        vcpu_per_replica=args.vcpu_per_replica,
        mem_gib_per_replica=args.mem_gib_per_replica,
        vcpu_price_per_hour=args.vcpu_price,
        mem_gib_price_per_hour=args.mem_price,
        spot_ratio=args.spot_ratio,
        step_duration_sec=args.step_interval,
    )
    mdp_cfg = MDPConfig(
        min_replicas=args.min_replicas,
        max_replicas=args.max_replicas,
        sla_latency_ms=args.sla_ms,
        cost=cost_cfg,
    )
    sim_cfg = SimulatorConfig(
        episode_length=args.episode_length,
        traffic_profile=args.traffic_profile,
    )
    swarm_cfg = SwarmEnvConfig(
        service_name=args.service_name,
        service_url=args.service_url,
        step_interval_sec=args.step_interval,
        episode_length=args.episode_length,
    )
    k8s_cfg = KubernetesEnvConfig(
        deployment_name=args.deployment_name,
        namespace=args.namespace,
        pod_label_selector=args.pod_selector,
        service_url=args.service_url,
        kubeconfig_path=args.kubeconfig,
        kube_context=args.kube_context,
        step_interval_sec=args.step_interval,
        episode_length=args.episode_length,
    )

    if args.env == "simulator":
        env: Any = DockerSwarmSimulatorEnv(mdp_config=mdp_cfg, sim_config=sim_cfg, seed=args.seed)
    elif args.env == "swarm":
        env = DockerSwarmLiveEnv(mdp_config=mdp_cfg, swarm_config=swarm_cfg)
    else:
        env = KubernetesLiveEnv(mdp_config=mdp_cfg, k8s_env_config=k8s_cfg)

    dqn_cfg = DQNConfig(
        learning_rate=args.lr,
        gamma=args.gamma,
        epsilon_decay_steps=max(1000, int(args.episodes * args.episode_length * 0.55)),
    )
    tab_cfg = TabularQConfig(
        learning_rate=max(0.05, args.lr * 100.0) if args.lr <= 0.01 else args.lr,
        gamma=args.gamma,
        epsilon_decay_steps=max(1000, int(args.episodes * args.episode_length * 0.65)),
    )

    agent = build_agent(
        agent_type=args.agent,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        seed=args.seed,
        dqn_cfg=dqn_cfg,
        tab_cfg=tab_cfg,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = save_dir / f"best_{args.agent}.pt"
    last_ckpt = save_dir / f"last_{args.agent}.pt"

    # Reference baseline score on validation episodes (simulator mode)
    if args.env == "simulator":
        baseline = RuleBasedAutoScaler(mdp_config=mdp_cfg)
        base_metrics = run_eval_episodes(baseline, mdp_cfg, sim_cfg, num_episodes=args.eval_episodes)
        print(
            "[Baseline: Rule-Based] "
            f"return={base_metrics['mean_return']:.2f} | "
            f"replicas={base_metrics['mean_replicas']:.2f} | "
            f"cost=${base_metrics['mean_monthly_cost_usd']:.2f}/mo | "
            f"sla_viol={base_metrics['sla_violation_pct']:.1f}% | "
            f"latency={base_metrics['mean_latency_ms']:.1f}ms"
        )

    history: list[dict[str, Any]] = []
    best_eval_return = -float("inf")

    for ep in range(1, args.episodes + 1):
        obs, _ = env.reset(seed=args.seed + ep if args.env == "simulator" else None)
        done = False
        ep_return = 0.0
        reps: list[int] = []
        lats: list[float] = []
        monthly_costs: list[float] = []
        losses: list[float] = []
        violations = 0

        while not done:
            action = agent.select_action(obs, deterministic=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Only treat true terminal states as bootstrap-cutting dones;
            # finite-horizon episode truncation still bootstraps V(s') for accurate Q-values.
            metrics = agent.update(obs, action, reward, next_obs, terminated)
            if "loss" in metrics:
                losses.append(metrics["loss"])

            obs = next_obs
            ep_return += reward
            reps.append(int(info["replicas"]))
            lats.append(float(info["latency_ms"]))
            monthly_costs.append(float(info.get("monthly_cost_usd", 0.0)))
            violations += int(bool(info["sla_violated"]))

        steps = max(1, len(reps))
        ep_record = {
            "episode": ep,
            "return": float(ep_return),
            "mean_replicas": float(np.mean(reps)),
            "mean_monthly_cost_usd": float(np.mean(monthly_costs)),
            "sla_violation_pct": float(100.0 * violations / steps),
            "mean_latency_ms": float(np.mean(lats)),
            "mean_loss": float(np.mean(losses)) if losses else 0.0,
            "epsilon": float(getattr(agent, "epsilon", 0.0)),
        }
        history.append(ep_record)

        if ep % args.eval_interval == 0 or ep == args.episodes:
            if args.env == "simulator":
                eval_res = run_eval_episodes(agent, mdp_cfg, sim_cfg, num_episodes=args.eval_episodes)
                if eval_res["mean_return"] > best_eval_return:
                    best_eval_return = eval_res["mean_return"]
                    agent.save(best_ckpt)
                print(
                    f"[Ep {ep:4d}/{args.episodes}] "
                    f"train_ret={ep_return:7.2f} eps={ep_record['epsilon']:.2f} | "
                    f"eval_ret={eval_res['mean_return']:7.2f} "
                    f"replicas={eval_res['mean_replicas']:.2f} "
                    f"cost=${eval_res['mean_monthly_cost_usd']:6.2f}/mo "
                    f"sla_viol={eval_res['sla_violation_pct']:4.1f}% "
                    f"lat={eval_res['mean_latency_ms']:5.1f}ms"
                )
            else:
                if ep_return > best_eval_return:
                    best_eval_return = ep_return
                    agent.save(best_ckpt)
                print(
                    f"[Live Ep {ep:4d}/{args.episodes}] "
                    f"ret={ep_return:7.2f} replicas={ep_record['mean_replicas']:.2f} "
                    f"sla_viol={ep_record['sla_violation_pct']:4.1f}% "
                    f"lat={ep_record['mean_latency_ms']:5.1f}ms"
                )

    agent.save(last_ckpt)
    with open(save_dir / f"history_{args.agent}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    if not args.no_plot and len(history) >= 2:
        save_training_plot(history, save_dir / f"training_curves_{args.agent}.png")

    summary = {
        "agent": args.agent,
        "best_eval_return": best_eval_return,
        "best_checkpoint": str(best_ckpt),
        "last_checkpoint": str(last_ckpt),
    }
    print(f"Training complete. Best checkpoint saved to: {best_ckpt}")
    return agent, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PyTorch Q-Learning Auto-Scaler (Swarm / K8s)")
    parser.add_argument("--agent", choices=["dqn", "tabular"], default="dqn")
    parser.add_argument("--env", choices=["simulator", "swarm", "k8s"], default="simulator")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--episode-length", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=25)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--min-replicas", type=int, default=1)
    parser.add_argument("--max-replicas", type=int, default=10)
    parser.add_argument("--sla-ms", type=float, default=200.0)
    parser.add_argument(
        "--traffic-profile",
        choices=["mixed", "diurnal", "bursty", "step"],
        default="mixed",
    )
    # Real cloud resource cost parameters
    parser.add_argument(
        "--cost-provider",
        choices=[*sorted(CLOUD_PRICING_PRESETS.keys()), "custom"],
        default="aws_eks_fargate_seoul",
    )
    parser.add_argument("--vcpu-per-replica", type=float, default=0.50)
    parser.add_argument("--mem-gib-per-replica", type=float, default=0.25)
    parser.add_argument("--vcpu-price", type=float, default=None, help="Override USD/vCPU-hr")
    parser.add_argument("--mem-price", type=float, default=None, help="Override USD/GiB-hr")
    parser.add_argument("--spot-ratio", type=float, default=0.0, help="Spot capacity ratio [0, 1]")

    # Docker Swarm / Kubernetes live environment options
    parser.add_argument("--service-name", default="rl_autoscaler_web")
    parser.add_argument("--service-url", default="http://localhost:8080/work")
    parser.add_argument("--deployment-name", default="rl-autoscaler-web")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--pod-selector", default="app=rl-autoscaler-web")
    parser.add_argument("--kubeconfig", default=None)
    parser.add_argument("--kube-context", default=None)
    parser.add_argument("--step-interval", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", default="rl_for_auto_scaler/artifacts")
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
