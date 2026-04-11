"""
environment.py — TrafficRL Core Environment (OpenEnv compliant)
================================================================
- All public methods return JSON-serialisable Python types (no numpy)
- reset() never raises: safe to call multiple times
- step() raises ValueError on bad action so server can return 400
- Safety: all-red and all-amber are structurally impossible
"""

import random
from dataclasses import dataclass, field
from typing import Tuple, Dict, List

# ── Constants ──────────────────────────────────────────────────────────────
MAX_QUEUE      = 15
ARRIVAL_PROB   = 0.35
CARS_PER_STEP  = 2
EPISODE_LENGTH = 60

PHASE_DURATION = {
    "ns-green": 12,
    "ns-amber": 3,
    "ew-green": 12,
    "ew-amber": 3,
}

# SAFETY: amber only on the transitioning axis; opposite stays red.
# All-red and all-amber are structurally impossible.
PHASE_LIGHTS: Dict[str, Dict[str, str]] = {
    "ns-green": {"N": "green", "S": "green", "E": "red",   "W": "red"  },
    "ns-amber": {"N": "amber", "S": "amber", "E": "red",   "W": "red"  },
    "ew-green": {"N": "red",   "S": "red",   "E": "green", "W": "green"},
    "ew-amber": {"N": "red",   "S": "red",   "E": "amber", "W": "amber"},
}

DIRECTIONS = ["N", "S", "E", "W"]


@dataclass
class IntersectionState:
    queues:      Dict[str, int] = field(default_factory=lambda: {d: 0 for d in DIRECTIONS})
    wait_times:  Dict[str, int] = field(default_factory=lambda: {d: 0 for d in DIRECTIONS})
    phase:       str            = "ns-green"
    phase_timer: int            = 0
    step:        int            = 0
    done:        bool           = False

    def as_list(self) -> List[int]:
        """Return state as plain Python list — always JSON-serialisable."""
        return [int(self.queues[d]) for d in DIRECTIONS]


class TrafficEnv:
    """
    4-way intersection OpenEnv environment.

    Actions
    -------
    0 → prefer NS-green next cycle
    1 → prefer EW-green next cycle

    Observation
    -----------
    list[int] length 4 — [qN, qS, qE, qW], each in [0, MAX_QUEUE]
    """

    def __init__(self, arrival_prob: float = ARRIVAL_PROB, seed: int = 42):
        self.arrival_prob    = arrival_prob
        self.seed            = seed
        self.rng             = random.Random(seed)
        self._pending_action = 0
        self.state           = IntersectionState()
        # Track episode-level stats for graders
        self._ep_cleared     = 0
        self._ep_rewards: List[float] = []

    # ── OpenEnv Public API ─────────────────────────────────────────────────

    def reset(self) -> Dict:
        """
        Reset and return initial observation dict.
        Never raises — safe for /reset endpoint.
        """
        self.rng             = random.Random(self.seed)   # reproducible
        self._pending_action = 0
        self._ep_cleared     = 0
        self._ep_rewards     = []
        self.state = IntersectionState(
            queues={d: self.rng.randint(0, 4) for d in DIRECTIONS}
        )
        obs = self.state.as_list()
        return {
            "observation":    obs,
            "observation_dim": 4,
            "action_space":   {"type": "discrete", "n": 2,
                               "labels": ["ns-green", "ew-green"]},
            "phase":          self.state.phase,
            "lights":         dict(PHASE_LIGHTS[self.state.phase]),
            "queues":         dict(self.state.queues),
            "step":           0,
            "done":           False,
        }

    def step(self, action: int) -> Tuple[List[int], float, bool, Dict]:
        """
        Advance one step.

        Parameters
        ----------
        action : int  0=prefer-NS, 1=prefer-EW

        Returns (obs, reward, done, info) — all JSON-serialisable.

        Raises
        ------
        ValueError  — if action is not 0 or 1
        RuntimeError — if episode is already done (call reset first)
        """
        if action not in (0, 1):
            raise ValueError(f"Invalid action {action!r}. Must be 0 or 1.")
        if self.state.done:
            raise RuntimeError("Episode finished. Call /reset before /step.")

        s = self.state
        self._pending_action = action
        s.step        += 1
        s.phase_timer += 1

        # 1. Random arrivals
        for d in DIRECTIONS:
            if self.rng.random() < self.arrival_prob:
                s.queues[d] = min(s.queues[d] + 1, MAX_QUEUE)

        # 2. Accumulate wait times for non-green directions
        lights = PHASE_LIGHTS[s.phase]
        for d in DIRECTIONS:
            if lights[d] != "green":
                s.wait_times[d] += 1

        # 3. Clear cars on active green axis
        cars_cleared = 0
        if s.phase == "ns-green":
            for d in ["N", "S"]:
                n = min(s.queues[d], CARS_PER_STEP)
                s.queues[d] -= n
                cars_cleared += n
                s.wait_times[d] = max(0, s.wait_times[d] - 3)
        elif s.phase == "ew-green":
            for d in ["E", "W"]:
                n = min(s.queues[d], CARS_PER_STEP)
                s.queues[d] -= n
                cars_cleared += n
                s.wait_times[d] = max(0, s.wait_times[d] - 3)

        self._ep_cleared += cars_cleared

        # 4. Phase transition — SAFETY GUARANTEED (no all-red / all-amber)
        if s.phase_timer >= PHASE_DURATION[s.phase]:
            s.phase_timer = 0
            s.phase = self._next_phase(s.phase)

        # 5. Dense reward
        reward = self._compute_reward(s, cars_cleared)
        self._ep_rewards.append(reward)

        # 6. Terminal
        s.done = s.step >= EPISODE_LENGTH

        obs = s.as_list()
        info = {
            "phase":          s.phase,
            "lights":         dict(PHASE_LIGHTS[s.phase]),
            "queues":         {k: int(v) for k, v in s.queues.items()},
            "wait_times":     {k: int(v) for k, v in s.wait_times.items()},
            "cars_cleared":   int(cars_cleared),
            "ep_cleared":     int(self._ep_cleared),
            "step":           int(s.step),
            "max_wait":       int(max(s.wait_times.values())),
            "total_queue":    int(sum(s.queues.values())),
        }
        return obs, float(reward), bool(s.done), info

    def get_state(self) -> Dict:
        """Full state snapshot for GET /state."""
        s = self.state
        return {
            "observation":  s.as_list(),
            "phase":        s.phase,
            "lights":       dict(PHASE_LIGHTS[s.phase]),
            "queues":       {k: int(v) for k, v in s.queues.items()},
            "wait_times":   {k: int(v) for k, v in s.wait_times.items()},
            "step":         int(s.step),
            "done":         bool(s.done),
            "ep_cleared":   int(self._ep_cleared),
            "avg_reward":   float(round(sum(self._ep_rewards) /
                            max(len(self._ep_rewards), 1), 4)),
        }

    # ── Dense Reward ───────────────────────────────────────────────────────

    @staticmethod
    def _compute_reward(s: IntersectionState, cars_cleared: int) -> float:
        """
        Dense reward combining:
          +0.40 per car cleared (throughput)
          -0.10 per waiting car (queue penalty)
          -2.00 if any direction waits > 90 steps (starvation)
          -0.05 step cost
        """
        total_queue = sum(s.queues.values())
        max_wait    = max(s.wait_times.values())

        r  =  0.40 * cars_cleared          # throughput bonus
        r += -0.10 * total_queue           # queue penalty
        r += -2.00 if max_wait > 90 else 0 # starvation penalty
        r += -0.05                         # step cost
        return round(r, 4)

    # ── Phase Logic ────────────────────────────────────────────────────────

    def _next_phase(self, current: str) -> str:
        if   current == "ns-green": return "ns-amber"
        elif current == "ns-amber": return "ew-green" if self._pending_action == 1 else "ns-green"
        elif current == "ew-green": return "ew-amber"
        elif current == "ew-amber": return "ns-green" if self._pending_action == 0 else "ew-green"
        return "ns-green"

    # ── Metadata ───────────────────────────────────────────────────────────

    @property
    def observation_space(self) -> Dict:
        return {"type": "box", "shape": [4], "low": 0, "high": MAX_QUEUE,
                "labels": ["queue_N", "queue_S", "queue_E", "queue_W"]}

    @property
    def action_space(self) -> Dict:
        return {"type": "discrete", "n": 2,
                "labels": ["prefer_NS_green", "prefer_EW_green"]}
