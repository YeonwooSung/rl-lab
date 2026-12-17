"""PyTorch Deep Q-Network (DQN / Double DQN) agent for Docker Swarm Auto-Scaling.

Approximates the optimal action-value function Q*(s, a) with a PyTorch MLP trained
via the Bellman optimality equation, Experience Replay, and a Target Network.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import DQNConfig
from ..mdp.definitions import Transition
from .base import BaseAgent


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve PyTorch compute device."""
    if device_spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        # For small MLPs (6 -> 128 -> 128 -> 5), CPU is typically faster than MPS launch overhead
        return torch.device("cpu")
    return torch.device(device_spec)


class QNetwork(nn.Module):
    """Feed-forward Q-value approximator Q_theta(s, a)."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        layers = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

        # Orthogonal / Kaiming-friendly initialization for stable Q-value estimation
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ReplayBuffer:
    """Fixed-capacity FIFO experience replay buffer for off-policy Q-learning."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        self.buffer: deque[Transition] = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self.buffer.append(
            Transition(
                state=np.asarray(state, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32),
                done=bool(done),
            )
        )

    def sample(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        indices = self.rng.integers(0, len(self.buffer), size=batch_size)
        batch = [self.buffer[int(i)] for i in indices]

        states = torch.from_numpy(np.stack([t.state for t in batch])).to(device)
        actions = torch.tensor([t.action for t in batch], dtype=torch.long, device=device).unsqueeze(1)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32, device=device).unsqueeze(1)
        next_states = torch.from_numpy(np.stack([t.next_state for t in batch])).to(device)
        dones = torch.tensor([float(t.done) for t in batch], dtype=torch.float32, device=device).unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """PyTorch Double DQN agent for learning an optimal auto-scaling policy."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        config: DQNConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config or DQNConfig()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = resolve_device(self.config.device)
        self.rng = np.random.default_rng(seed)

        if seed is not None:
            torch.manual_seed(seed)

        self.online_net = QNetwork(state_dim, action_dim, self.config.hidden_dims).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim, self.config.hidden_dims).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.config.learning_rate)
        self.replay_buffer = ReplayBuffer(self.config.buffer_capacity, seed=seed)

        self.total_steps: int = 0
        self.grad_steps: int = 0

    @property
    def epsilon(self) -> float:
        cfg = self.config
        frac = min(1.0, self.total_steps / max(1, cfg.epsilon_decay_steps))
        return float(cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start))

    @torch.no_grad()
    def select_action(self, state_vec: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))

        state_tensor = torch.as_tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        q_values = self.online_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    @torch.no_grad()
    def predict_q_values(self, state_vec: np.ndarray) -> np.ndarray:
        """Return Q(s, a) for all actions for logging/explainability."""
        state_tensor = torch.as_tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.online_net(state_tensor).squeeze(0).cpu().numpy()

    def _sync_target_network(self) -> None:
        if self.config.tau > 0.0:
            tau = self.config.tau
            with torch.no_grad():
                for target_p, online_p in zip(self.target_net.parameters(), self.online_net.parameters()):
                    target_p.data.mul_(1.0 - tau).add_(online_p.data, alpha=tau)
        elif self.grad_steps % self.config.target_update_freq == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> dict[str, float]:
        self.total_steps += 1
        self.replay_buffer.push(state, action, reward, next_state, done)

        if len(self.replay_buffer) < max(self.config.batch_size, self.config.min_buffer_size):
            return {"epsilon": self.epsilon}

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config.batch_size, self.device
        )

        # Q_theta(s, a)
        q_pred = self.online_net(states).gather(1, actions)

        # Bellman target y = r + (1 - done) * gamma * Q_target(s', a*)
        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = self.online_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states).max(dim=1, keepdim=True).values
            td_target = rewards + (1.0 - dones) * self.config.gamma * next_q

        loss = F.smooth_l1_loss(q_pred, td_target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.grad_clip_norm)
        self.optimizer.step()

        self.grad_steps += 1
        self._sync_target_network()

        return {
            "loss": float(loss.item()),
            "q_mean": float(q_pred.mean().item()),
            "epsilon": self.epsilon,
        }

    def save(self, path: str | Path) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_type": "dqn",
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden_dims": self.config.hidden_dims,
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "total_steps": self.total_steps,
                "grad_steps": self.grad_steps,
            },
            save_path,
        )

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.online_net.load_state_dict(ckpt["online_state_dict"])
        self.target_net.load_state_dict(ckpt["target_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.total_steps = int(ckpt.get("total_steps", 0))
        self.grad_steps = int(ckpt.get("grad_steps", 0))
        self.target_net.eval()
