"""Evaluate and compare RL Auto-Scaler policies vs. Rule-Based baseline.

Runs every policy on the exact same set of traffic traces so cost (mean replicas)
and performance (SLA violation %, p95 latency) are directly comparable.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .agents import BaseAgent, DQNAgent, RuleBasedAutoScaler, TabularQAgent
from .config import CostConfig, DQNConfig, MDPConfig, SimulatorConfig, TabularQConfig
from .mdp import CLOUD_PRICING_PRESETS, DockerSwarmSimulatorEnv


def rollout_policy(
    agent: BaseAgent,
    mdp_cfg: MDPConfig,
    sim_cfg: SimulatorConfig,
    seeds: list[int],
) -> tuple[dict[str, float], dict[str, list[float]]]:
    returns: list[float] = []
    replicas_all: list[float] = []
    latencies_all: list[float] = []
    hourly_costs_all: list[float] = []
    monthly_costs_all: list[float] = []
    sla_viol_rates: list[float] = []
    scaling_counts: list[int] = []
    sample_trace: dict[str, list[float]] = {}

    for idx, seed in enumerate(seeds):
        env = DockerSwarmSimulatorEnv(mdp_config=mdp_cfg, sim_config=sim_cfg, seed=seed)
        obs, _ = env.reset(seed=seed)
        done = False

        ep_ret = 0.0
        reps: list[float] = []
        lats: list[float] = []
        rps_list: list[float] = []
        violations = 0
        changes = 0

        while not done:
            action = agent.select_action(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_ret += reward
            reps.append(float(info["replicas"]))
            lats.append(float(info["latency_ms"]))
            rps_list.append(float(info["req_rate"]))
            hourly_costs_all.append(float(info.get("hourly_cost_usd", 0.0)))
            monthly_costs_all.append(float(info.get("monthly_cost_usd", 0.0)))
            violations += int(bool(info["sla_violated"]))
            changes += int(info["action_delta"] != 0)

        returns.append(ep_ret)
        replicas_all.extend(reps)
        latencies_all.extend(lats)
        sla_viol_rates.append(100.0 * violations / max(1, len(reps)))
        scaling_counts.append(changes)

        if idx == 0:
            sample_trace = {
                "rps": rps_list,
                "replicas": reps,
                "latency_ms": lats,
            }

    summary = {
        "mean_return": float(np.mean(returns)),
        "mean_replicas": float(np.mean(replicas_all)),
        "mean_hourly_cost_usd": float(np.mean(hourly_costs_all)),
        "mean_monthly_cost_usd": float(np.mean(monthly_costs_all)),
        "sla_violation_pct": float(np.mean(sla_viol_rates)),
        "mean_latency_ms": float(np.mean(latencies_all)),
        "p95_latency_ms": float(np.percentile(latencies_all, 95)),
        "scaling_actions": float(np.mean(scaling_counts)),
    }
    return summary, sample_trace


def save_comparison_plot(
    traces: dict[str, dict[str, list[float]]],
    sla_ms: float,
    out_path: Path,
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/rl_autoscaler_mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_trace = next(iter(traces.values()))
    steps = list(range(len(first_trace["rps"])))

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

    axes[0].plot(steps, first_trace["rps"], color="black", linewidth=1.8)
    axes[0].set_ylabel("Traffic (RPS)")
    axes[0].set_title("Docker Swarm Auto-Scaler Policy Comparison")
    axes[0].grid(True, alpha=0.3)

    for name, tr in traces.items():
        axes[1].step(steps, tr["replicas"], where="post", linewidth=1.8, label=name)
    axes[1].set_ylabel("Replicas (Cost)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    for name, tr in traces.items():
        axes[2].plot(steps, tr["latency_ms"], linewidth=1.5, alpha=0.85, label=name)
    axes[2].axhline(sla_ms, color="red", linestyle="--", linewidth=1.2, label=f"SLA ({sla_ms:.0f}ms)")
    axes[2].set_ylabel("Latency (ms)")
    axes[2].set_xlabel("Time Step")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RL Auto-Scaler vs Rule-Based Baseline")
    parser.add_argument("--dqn-checkpoint", type=str, default=None)
    parser.add_argument("--tabular-checkpoint", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--episode-length", type=int, default=200)
    parser.add_argument(
        "--traffic-profile",
        choices=["mixed", "diurnal", "bursty", "step"],
        default="mixed",
    )
    parser.add_argument(
        "--cost-provider",
        choices=[*sorted(CLOUD_PRICING_PRESETS.keys()), "custom"],
        default="aws_eks_fargate_seoul",
    )
    parser.add_argument("--vcpu-per-replica", type=float, default=0.50)
    parser.add_argument("--mem-gib-per-replica", type=float, default=0.25)
    parser.add_argument("--spot-ratio", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--plot-out", type=str, default="rl_for_auto_scaler/artifacts/eval_comparison.png")
    args = parser.parse_args()

    cost_cfg = CostConfig(
        provider=args.cost_provider,
        vcpu_per_replica=args.vcpu_per_replica,
        mem_gib_per_replica=args.mem_gib_per_replica,
        spot_ratio=args.spot_ratio,
    )
    mdp_cfg = MDPConfig(cost=cost_cfg)
    sim_cfg = SimulatorConfig(episode_length=args.episode_length, traffic_profile=args.traffic_profile)
    sample_env = DockerSwarmSimulatorEnv(mdp_config=mdp_cfg, sim_config=sim_cfg, seed=args.seed)

    policies: dict[str, BaseAgent] = {
        "Rule-Based": RuleBasedAutoScaler(mdp_config=mdp_cfg),
    }

    if args.dqn_checkpoint and Path(args.dqn_checkpoint).exists():
        dqn_agent = DQNAgent(sample_env.state_dim, sample_env.action_dim, config=DQNConfig())
        dqn_agent.load(args.dqn_checkpoint)
        policies["PyTorch DQN"] = dqn_agent

    if args.tabular_checkpoint and Path(args.tabular_checkpoint).exists():
        tab_agent = TabularQAgent(sample_env.action_dim, config=TabularQConfig())
        tab_agent.load(args.tabular_checkpoint)
        policies["Tabular Q"] = tab_agent

    seeds = [args.seed + i for i in range(args.episodes)]
    results: dict[str, dict[str, float]] = {}
    traces: dict[str, dict[str, list[float]]] = {}

    for name, agent in policies.items():
        summary, trace = rollout_policy(agent, mdp_cfg, sim_cfg, seeds)
        results[name] = summary
        traces[name] = trace

    print(f"\n=== Auto-Scaler Policy Evaluation Summary (pricing={args.cost_provider}) ===")
    header = (
        f"{'Policy':<15} | {'Return':>8} | {'Replicas':>8} | {'$/Month':>9} | "
        f"{'SLA Viol%':>9} | {'Mean ms':>8} | {'P95 ms':>8} | {'Actions':>7}"
    )
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(
            f"{name:<15} | {m['mean_return']:8.2f} | {m['mean_replicas']:8.2f} | "
            f"${m['mean_monthly_cost_usd']:8.2f} | "
            f"{m['sla_violation_pct']:8.2f}% | {m['mean_latency_ms']:8.1f} | "
            f"{m['p95_latency_ms']:8.1f} | {m['scaling_actions']:7.1f}"
        )

    base_rep = results["Rule-Based"]["mean_replicas"]
    base_mo = results["Rule-Based"]["mean_monthly_cost_usd"]
    base_sla = results["Rule-Based"]["sla_violation_pct"]
    for name, m in results.items():
        if name == "Rule-Based":
            continue
        cost_diff_pct = 100.0 * (base_rep - m["mean_replicas"]) / max(base_rep, 1e-6)
        monthly_savings = base_mo - m["mean_monthly_cost_usd"]
        sla_diff = base_sla - m["sla_violation_pct"]
        print(
            f"\n[{name} vs Rule-Based] "
            f"Cost Reduction: {cost_diff_pct:+.1f}% (${monthly_savings:+.2f}/month) | "
            f"SLA Violation Reduction: {sla_diff:+.2f} percentage points"
        )

    if args.plot_out:
        out_path = Path(args.plot_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        save_comparison_plot(traces, mdp_cfg.sla_latency_ms, out_path)
        print(f"\nComparison chart saved to: {out_path}")


if __name__ == "__main__":
    main()
