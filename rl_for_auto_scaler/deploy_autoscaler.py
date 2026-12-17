"""Live RL Auto-Scaler controller for Docker Swarm and Kubernetes.

Loads a trained PyTorch Q-learning model (DQN or Tabular Q) and continuously
observes a Swarm service or Kubernetes Deployment to execute real-cost and
SLA-aware scaling decisions. Supports `--online-update` and `--dry-run`.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

from .agents import BaseAgent, DQNAgent, TabularQAgent
from .config import (
    CostConfig,
    DQNConfig,
    KubernetesEnvConfig,
    MDPConfig,
    SwarmEnvConfig,
    TabularQConfig,
)
from .mdp import CLOUD_PRICING_PRESETS, DockerSwarmLiveEnv, KubernetesLiveEnv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_trained_agent(
    agent_type: str,
    checkpoint: str | Path | None,
    state_dim: int,
    action_dim: int,
    online_update: bool = False,
) -> BaseAgent:
    if agent_type == "dqn":
        agent: BaseAgent = DQNAgent(state_dim=state_dim, action_dim=action_dim, config=DQNConfig())
    elif agent_type == "tabular":
        agent = TabularQAgent(action_dim=action_dim, config=TabularQConfig())
    else:
        raise ValueError(f"Unknown agent_type: {agent_type}")

    if checkpoint is None:
        if not online_update:
            raise FileNotFoundError(
                "No --checkpoint provided. Supply a trained checkpoint or pass --online-update to start from scratch."
            )
        logger.warning("No checkpoint provided; starting fresh %s agent with --online-update.", agent_type)
        return agent

    ckpt_path = Path(checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: '{ckpt_path}'.\n"
            f"Run offline pre-training first to generate it:\n"
            f"  uv run python3 -m rl_for_auto_scaler.train --agent {agent_type} --episodes 300\n"
            f"(Or omit --checkpoint and pass --online-update to learn online from scratch.)"
        )
    agent.load(ckpt_path)
    return agent


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RL Auto-Scaler on a live Docker Swarm service or Kubernetes Deployment"
    )
    parser.add_argument("--backend", choices=["swarm", "k8s"], default="swarm")
    parser.add_argument("--agent", choices=["dqn", "tabular"], default="dqn")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to trained .pt model checkpoint (optional only when --online-update is set)",
    )
    # Docker Swarm options
    parser.add_argument("--service-name", default="rl_autoscaler_web")
    # Kubernetes options
    parser.add_argument("--deployment-name", default="rl-autoscaler-web")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--pod-selector", default="app=rl-autoscaler-web")
    parser.add_argument("--kubeconfig", default=None)
    parser.add_argument("--kube-context", default=None)
    # Common service & scaling options
    parser.add_argument("--service-url", default="http://localhost:8080/work")
    parser.add_argument("--step-interval", type=float, default=15.0)
    parser.add_argument("--min-replicas", type=int, default=1)
    parser.add_argument("--max-replicas", type=int, default=10)
    parser.add_argument("--sla-ms", type=float, default=200.0)
    # Real resource cost options
    parser.add_argument(
        "--cost-provider",
        choices=[*sorted(CLOUD_PRICING_PRESETS.keys()), "custom"],
        default="aws_eks_fargate_seoul",
    )
    parser.add_argument("--vcpu-per-replica", type=float, default=0.50)
    parser.add_argument("--mem-gib-per-replica", type=float, default=0.25)
    parser.add_argument("--vcpu-price", type=float, default=None)
    parser.add_argument("--mem-price", type=float, default=None)
    parser.add_argument("--spot-ratio", type=float, default=0.0)
    # Controller loop options
    parser.add_argument("--max-steps", type=int, default=0, help="0 = run indefinitely")
    parser.add_argument("--online-update", action="store_true", help="Continue Q-learning updates online")
    parser.add_argument("--dry-run", action="store_true", help="Log decisions without scaling target")
    args = parser.parse_args()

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

    if args.backend == "k8s":
        k8s_cfg = KubernetesEnvConfig(
            deployment_name=args.deployment_name,
            namespace=args.namespace,
            pod_label_selector=args.pod_selector,
            service_url=args.service_url,
            kubeconfig_path=args.kubeconfig,
            kube_context=args.kube_context,
            step_interval_sec=args.step_interval,
            episode_length=args.max_steps or 10**9,
        )
        env: Any = KubernetesLiveEnv(mdp_config=mdp_cfg, k8s_env_config=k8s_cfg)
        target_label = f"k8s:{args.namespace}/{args.deployment_name}"
    else:
        swarm_cfg = SwarmEnvConfig(
            service_name=args.service_name,
            service_url=args.service_url,
            step_interval_sec=args.step_interval,
            episode_length=args.max_steps or 10**9,
        )
        env = DockerSwarmLiveEnv(mdp_config=mdp_cfg, swarm_config=swarm_cfg)
        target_label = f"swarm:{args.service_name}"
    try:
        agent = load_trained_agent(
            args.agent,
            args.checkpoint,
            env.state_dim,
            env.action_dim,
            online_update=args.online_update,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    running = True

    def _handle_signal(_sig, _frame):
        nonlocal running
        logger.info("Shutdown signal received. Stopping RL Auto-Scaler cleanly...")
        running = False

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info(
        "Starting RL Auto-Scaler | backend=%s agent=%s target=%s url=%s pricing=%s interval=%.1fs dry_run=%s online_update=%s",
        args.backend,
        args.agent,
        target_label,
        args.service_url,
        args.cost_provider,
        args.step_interval,
        args.dry_run,
        args.online_update,
    )

    state = env.observe()
    obs = state.to_vector(mdp_cfg)
    step = 0

    while running:
        step += 1
        action_idx = agent.select_action(obs, deterministic=not args.online_update)
        action_desc = env.action_space.describe(action_idx)
        target_replicas, actual_delta, _ = env.action_space.apply(state.replicas, action_idx)

        logger.info(
            "[Step %d] replicas=%d cpu=%.1f%% mem=%.1f%% lat=%.1fms rps=%.1f -> action=%s (target=%d)",
            step,
            state.replicas,
            state.cpu_util * 100.0,
            state.mem_util * 100.0,
            state.latency_ms,
            state.req_rate,
            action_desc,
            target_replicas,
        )

        terminated = False
        if args.dry_run:
            time.sleep(args.step_interval)
            next_state = env.observe()
            next_obs = next_state.to_vector(mdp_cfg)
            breakdown = env.reward_fn.compute(next_state, actual_delta, False)
            reward = breakdown.total
            monthly_cost = breakdown.monthly_cost_usd
        else:
            next_obs, reward, terminated, _, info = env.step(action_idx)
            next_state = info["state"]
            monthly_cost = float(info.get("monthly_cost_usd", 0.0))

        logger.info(
            "[Step %d Result] replicas=%d reward=%+.3f est_cost=$%.2f/mo",
            step,
            next_state.replicas,
            reward,
            monthly_cost,
        )

        if args.online_update and not args.dry_run:
            agent.update(obs, action_idx, reward, next_obs, terminated)

        if terminated:
            logger.error("Fatal service outage detected. Stopping RL Auto-Scaler.")
            break

        state = next_state
        obs = next_obs

        if args.max_steps > 0 and step >= args.max_steps:
            break

    if args.online_update and not args.dry_run:
        if args.checkpoint:
            updated_path = Path(args.checkpoint).with_stem(Path(args.checkpoint).stem + "_online")
        else:
            updated_path = Path("rl_for_auto_scaler/artifacts") / f"online_{args.agent}.pt"
        agent.save(updated_path)
        logger.info("Saved online-updated checkpoint to %s", updated_path)


if __name__ == "__main__":
    main()
    sys.exit(0)
