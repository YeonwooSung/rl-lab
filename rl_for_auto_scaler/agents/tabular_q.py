"""PyTorch Tensor-based Tabular Q-Learning agent for discrete MDP auto-scaling.

Implements the exact Bellman Q-learning update rule on a PyTorch Q-table tensor:
    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_{a'} Q(s', a') - Q(s, a)]
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import TabularQConfig
from ..mdp.definitions import StateDiscretizer
from .base import BaseAgent


class TabularQAgent(BaseAgent):
    """Tabular Q-Learning agent storing Q(s, a) as a PyTorch tensor."""

    def __init__(
        self,
        action_dim: int,
        config: TabularQConfig | None = None,
        seed: int | None = None,
    ) -> None:
        self.config = config or TabularQConfig()
        self.action_dim = action_dim
        self.discretizer = StateDiscretizer(self.config.state_bins)
        self.rng = np.random.default_rng(seed)

        # Q-table tensor of shape [num_discrete_states, action_dim]
        self.q_table = torch.zeros(
            (self.discretizer.num_states, self.action_dim),
            dtype=torch.float32,
        )
        self.total_steps: int = 0

    @property
    def epsilon(self) -> float:
        cfg = self.config
        frac = min(1.0, self.total_steps / max(1, cfg.epsilon_decay_steps))
        return float(cfg.epsilon_start + frac * (cfg.epsilon_end - cfg.epsilon_start))

    def select_action(self, state_vec: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.action_dim))

        s_idx = self.discretizer.encode(state_vec)
        q_values = self.q_table[s_idx]
        # Break ties randomly during exploration for cleaner coverage
        max_q = torch.max(q_values)
        best_actions = torch.nonzero(torch.isclose(q_values, max_q), as_tuple=False).flatten()
        if len(best_actions) == 1 or deterministic:
            return int(best_actions[0].item())
        chosen = int(self.rng.integers(0, len(best_actions)))
        return int(best_actions[chosen].item())

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> dict[str, float]:
        self.total_steps += 1
        s_idx = self.discretizer.encode(state)
        ns_idx = self.discretizer.encode(next_state)

        current_q = self.q_table[s_idx, action]
        if done:
            td_target = torch.tensor(reward, dtype=torch.float32)
        else:
            max_next_q = torch.max(self.q_table[ns_idx])
            td_target = torch.tensor(reward, dtype=torch.float32) + self.config.gamma * max_next_q

        td_error = td_target - current_q
        self.q_table[s_idx, action] = current_q + self.config.learning_rate * td_error

        return {
            "td_error": float(torch.abs(td_error).item()),
            "epsilon": self.epsilon,
        }

    def save(self, path: str | Path) -> None:
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "agent_type": "tabular",
                "q_table": self.q_table,
                "total_steps": self.total_steps,
                "action_dim": self.action_dim,
                "state_bins": self.config.state_bins,
            },
            save_path,
        )

    def load(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.q_table = ckpt["q_table"].to(dtype=torch.float32)
        self.total_steps = int(ckpt.get("total_steps", 0))
