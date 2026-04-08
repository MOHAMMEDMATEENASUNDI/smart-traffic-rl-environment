"""
agent.py — TrafficRL Q-Learning Agent
=======================================
Implements two agents:

  GreedyAgent   — always serves the direction with the most queued cars.
                  Used as the fixed-timer / naive baseline.

  QLearningAgent — tabular Q-learning with epsilon-greedy exploration.
                   State is discretised into 4-level buckets per direction.
                   Supports save/load of the Q-table.
"""

import numpy as np
import json
import os
from collections import defaultdict
from typing import Tuple


# ── Greedy Baseline ────────────────────────────────────────────────────────

class GreedyAgent:
    """
    Deterministic baseline: always switches green to whichever axis
    has the larger combined queue.  No learning, no exploration.
    """

    def select_action(self, obs: np.ndarray) -> int:
        """
        Parameters
        ----------
        obs : np.ndarray shape (4,) — [qN, qS, qE, qW]

        Returns
        -------
        0 → prefer NS-green
        1 → prefer EW-green
        """
        qN, qS, qE, qW = obs
        return 0 if (qN + qS) >= (qE + qW) else 1

    def update(self, *args, **kwargs):
        """No-op: greedy agent does not learn."""
        pass

    def decay_epsilon(self):
        pass

    @property
    def name(self) -> str:
        return "GreedyBaseline"


# ── Q-Learning Agent ───────────────────────────────────────────────────────

class QLearningAgent:
    """
    Tabular Q-learning with epsilon-greedy exploration.

    State space is bucketed to keep the table tractable:
      queue 0-2 → bucket 0 | 3-5 → 1 | 6-9 → 2 | 10+ → 3
    So state space = 4^4 = 256 states × 2 actions = 512 values.

    Parameters
    ----------
    alpha          : learning rate
    gamma          : discount factor
    epsilon        : initial exploration rate
    epsilon_min    : floor for epsilon after decay
    epsilon_decay  : multiplicative decay per episode
    """

    def __init__(
        self,
        alpha:         float = 0.1,
        gamma:         float = 0.95,
        epsilon:       float = 1.0,
        epsilon_min:   float = 0.05,
        epsilon_decay: float = 0.995,
        n_actions:     int   = 2,
        seed:          int   = None,
    ):
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_actions     = n_actions
        self.rng           = np.random.default_rng(seed)

        # Q-table: defaultdict so unseen states start at 0
        self.q_table: dict = defaultdict(lambda: np.zeros(n_actions))

    # ── Helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _bucket(q: int) -> int:
        if q <= 2:  return 0
        if q <= 5:  return 1
        if q <= 9:  return 2
        return 3

    def _state_key(self, obs: np.ndarray) -> Tuple[int, ...]:
        return tuple(self._bucket(int(q)) for q in obs)

    # ── Core API ────────────────────────────────────────────────────────

    def select_action(self, obs: np.ndarray) -> int:
        """
        Epsilon-greedy action selection.

        Returns
        -------
        0 → prefer NS-green | 1 → prefer EW-green
        """
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        key = self._state_key(obs)
        return int(np.argmax(self.q_table[key]))

    def update(
        self,
        obs:        np.ndarray,
        action:     int,
        reward:     float,
        next_obs:   np.ndarray,
        done:       bool,
    ) -> None:
        """
        Standard Q-learning (off-policy TD) update:
          Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]
        """
        s  = self._state_key(obs)
        s_ = self._state_key(next_obs)

        current_q = self.q_table[s][action]
        target_q  = reward + (0 if done else self.gamma * np.max(self.q_table[s_]))
        self.q_table[s][action] += self.alpha * (target_q - current_q)

    def decay_epsilon(self) -> None:
        """Call once per episode end."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── Persistence ─────────────────────────────────────────────────────

    def save(self, path: str = "q_table.json") -> None:
        """Save Q-table to JSON for later reuse."""
        serialisable = {str(k): v.tolist() for k, v in self.q_table.items()}
        with open(path, "w") as f:
            json.dump({"q_table": serialisable, "epsilon": self.epsilon}, f, indent=2)
        print(f"[QLearning] Q-table saved → {path}")

    def load(self, path: str = "q_table.json") -> None:
        """Load Q-table from JSON."""
        if not os.path.exists(path):
            print(f"[QLearning] No saved table found at {path}, starting fresh.")
            return
        with open(path) as f:
            data = json.load(f)
        for k, v in data["q_table"].items():
            key = tuple(int(x) for x in k.strip("()").split(","))
            self.q_table[key] = np.array(v)
        self.epsilon = data.get("epsilon", self.epsilon)
        print(f"[QLearning] Q-table loaded ← {path}  (ε={self.epsilon:.3f})")

    @property
    def name(self) -> str:
        return "QLearningAgent"

    def stats(self) -> dict:
        return {
            "q_table_states": len(self.q_table),
            "epsilon":        round(self.epsilon, 4),
            "alpha":          self.alpha,
            "gamma":          self.gamma,
        }