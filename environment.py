"""
environment.py — TrafficRL Core Environment
============================================
Defines the 4-way intersection as a Markov Decision Process (MDP).

State  : (qN, qS, qE, qW) — queue lengths per direction, each capped at MAX_QUEUE
Action : 0 = NS-green, 1 = EW-green
Safety : All-red and all-amber states are structurally impossible.
         Amber only affects the axis transitioning out; the other axis stays red.
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import Tuple, Dict

# ── Constants ──────────────────────────────────────────────────────────────
MAX_QUEUE      = 15          # maximum cars per direction (clips state)
ARRIVAL_PROB   = 0.35        # probability a new car arrives each step per direction
CARS_PER_STEP  = 2           # cars that pass through on a green step
EPISODE_LENGTH = 60          # steps per episode

# Phase durations (in steps)
PHASE_DURATION = {
    "ns-green" : 12,
    "ns-amber" : 3,
    "ew-green" : 12,
    "ew-amber" : 3,
}

# Phase → light state for each direction
# SAFETY: only the transitioning axis is amber; the other stays red.
PHASE_LIGHTS: Dict[str, Dict[str, str]] = {
    "ns-green" : {"N": "green", "S": "green", "E": "red",   "W": "red"  },
    "ns-amber" : {"N": "amber", "S": "amber", "E": "red",   "W": "red"  },
    "ew-green" : {"N": "red",   "S": "red",   "E": "green", "W": "green"},
    "ew-amber" : {"N": "red",   "S": "red",   "E": "amber", "W": "amber"},
}

DIRECTIONS = ["N", "S", "E", "W"]


@dataclass
class IntersectionState:
    """Full environment state snapshot."""
    queues:      Dict[str, int]   = field(default_factory=lambda: {d: 0 for d in DIRECTIONS})
    wait_times:  Dict[str, int]   = field(default_factory=lambda: {d: 0 for d in DIRECTIONS})
    phase:       str              = "ns-green"
    phase_timer: int              = 0
    step:        int              = 0
    done:        bool             = False

    def as_vector(self) -> np.ndarray:
        """Return state as flat numpy array for Q-table lookup."""
        return np.array([self.queues[d] for d in DIRECTIONS], dtype=np.int32)


class TrafficEnv:
    """
    4-way intersection environment.

    Actions
    -------
    0 → prefer NS-green next cycle
    1 → prefer EW-green next cycle

    The action is advisory: it takes effect when the current phase
    naturally completes and the environment needs to pick the next
    green axis.  During amber phases the action is queued.

    Observation
    -----------
    numpy array shape (4,) — [qN, qS, qE, qW], each in [0, MAX_QUEUE]
    """

    def __init__(self, arrival_prob: float = ARRIVAL_PROB, seed: int = None):
        self.arrival_prob = arrival_prob
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.state = IntersectionState()
        self._pending_action: int = 0   # queued action (0=NS, 1=EW)

    # ── Public API ─────────────────────────────────────────────────────────

    def reset(self) -> np.ndarray:
        """Reset environment to a fresh episode. Returns initial observation."""
        self.state = IntersectionState(
            queues={d: self.rng.randint(0, 4) for d in DIRECTIONS}
        )
        self._pending_action = 0
        return self.state.as_vector()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """
        Advance one simulation step.

        Parameters
        ----------
        action : int
            0 = prefer NS-green, 1 = prefer EW-green (advisory, see above)

        Returns
        -------
        obs   : np.ndarray  shape (4,)
        reward: float
        done  : bool
        info  : dict  — diagnostic data for logging
        """
        s = self.state
        assert not s.done, "Call reset() before stepping a finished episode."

        self._pending_action = action
        s.step += 1
        s.phase_timer += 1

        # 1. Random arrivals
        for d in DIRECTIONS:
            if self.rng.random() < self.arrival_prob:
                s.queues[d] = min(s.queues[d] + 1, MAX_QUEUE)

        # 2. Accumulate wait times for red directions
        lights = PHASE_LIGHTS[s.phase]
        for d in DIRECTIONS:
            if lights[d] != "green":
                s.wait_times[d] += 1

        # 3. Clear cars on active green
        cars_cleared = 0
        if s.phase == "ns-green":
            for d in ["N", "S"]:
                cleared = min(s.queues[d], CARS_PER_STEP)
                s.queues[d] -= cleared
                cars_cleared += cleared
                s.wait_times[d] = max(0, s.wait_times[d] - 3)
        elif s.phase == "ew-green":
            for d in ["E", "W"]:
                cleared = min(s.queues[d], CARS_PER_STEP)
                s.queues[d] -= cleared
                cars_cleared += cleared
                s.wait_times[d] = max(0, s.wait_times[d] - 3)

        # 4. Phase transition (safety-guaranteed, no all-red / all-amber)
        if s.phase_timer >= PHASE_DURATION[s.phase]:
            s.phase_timer = 0
            s.phase = self._next_phase(s.phase)

        # 5. Compute reward
        from reward import compute_reward
        reward, reward_info = compute_reward(s, cars_cleared)

        # 6. Terminal condition
        s.done = s.step >= EPISODE_LENGTH

        info = {
            "phase":        s.phase,
            "queues":       dict(s.queues),
            "wait_times":   dict(s.wait_times),
            "cars_cleared": cars_cleared,
            "lights":       PHASE_LIGHTS[s.phase],
            **reward_info,
        }
        return s.as_vector(), reward, s.done, info

    def lights(self) -> Dict[str, str]:
        """Return current light states for all directions."""
        return PHASE_LIGHTS[self.state.phase]

    # ── Internals ──────────────────────────────────────────────────────────

    def _next_phase(self, current: str) -> str:
        """
        Determine the next phase.

        Cycle (SAFETY GUARANTEED):
          ns-green → ns-amber → [ew or ns based on action] → ew-amber / ns-amber → …

        All-red and all-amber are structurally impossible: amber only touches
        the outgoing axis; the incoming axis always comes in as green.
        """
        if current == "ns-green":
            return "ns-amber"
        elif current == "ns-amber":
            # choose next green based on queued action
            return "ew-green" if self._pending_action == 1 else "ns-green"
        elif current == "ew-green":
            return "ew-amber"
        elif current == "ew-amber":
            return "ns-green" if self._pending_action == 0 else "ew-green"
        return "ns-green"  # fallback

    # ── Observation / action space helpers (gymnasium-style) ───────────────

    @property
    def observation_space_shape(self) -> Tuple[int, ...]:
        return (4,)

    @property
    def action_space_n(self) -> int:
        return 2   # 0=NS, 1=EW

    def state_to_bucket(self) -> Tuple[int, ...]:
        """
        Discretise continuous queues into buckets for tabular Q-learning.
        Buckets: 0-2 → 0, 3-5 → 1, 6-9 → 2, 10+ → 3
        """
        def bucket(q):
            if q <= 2:  return 0
            if q <= 5:  return 1
            if q <= 9:  return 2
            return 3
        s = self.state
        return tuple(bucket(s.queues[d]) for d in DIRECTIONS)