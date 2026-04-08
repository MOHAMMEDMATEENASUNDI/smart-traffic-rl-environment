"""
reward.py — TrafficRL Reward Function
======================================
Computes per-step reward combining:
  1. Queue penalty      — penalise total waiting cars
  2. Throughput bonus   — reward clearing the congested axis
  3. Starvation penalty — hard penalty when any lane waits too long
  4. Step cost          — small constant to encourage efficiency

All weights are tunable via module-level constants.
"""

from typing import Tuple, Dict

# ── Reward Weights ─────────────────────────────────────────────────────────
QUEUE_PENALTY_WEIGHT    = 0.10   # penalty per waiting car
THROUGHPUT_BONUS_WEIGHT = 0.30   # bonus per car on the active green axis
STARVATION_THRESHOLD    = 90     # seconds (steps × 2) before starvation kicks in
STARVATION_PENALTY      = 2.00   # hard deduction when starvation detected
STEP_COST               = 0.05   # constant cost per step


def compute_reward(state, cars_cleared: int) -> Tuple[float, Dict]:
    """
    Compute the reward for the current environment state.

    Parameters
    ----------
    state        : IntersectionState — current env state (after step update)
    cars_cleared : int               — how many cars passed through this step

    Returns
    -------
    reward      : float
    reward_info : dict — breakdown of each component for logging/analysis
    """
    queues     = state.queues
    wait_times = state.wait_times
    phase      = state.phase

    # 1. Queue penalty — every waiting car costs points
    total_queue    = sum(queues.values())
    queue_penalty  = -QUEUE_PENALTY_WEIGHT * total_queue

    # 2. Throughput bonus — reward serving the busy axis
    if phase == "ns-green":
        active_queue = queues["N"] + queues["S"]
    elif phase == "ew-green":
        active_queue = queues["E"] + queues["W"]
    else:
        active_queue = 0   # amber/transition — no throughput bonus
    throughput_bonus = THROUGHPUT_BONUS_WEIGHT * active_queue

    # 3. Starvation penalty — any lane waiting beyond threshold
    max_wait         = max(wait_times.values())
    starvation_hit   = max_wait > STARVATION_THRESHOLD
    starvation_pen   = -STARVATION_PENALTY if starvation_hit else 0.0

    # 4. Step cost
    step_cost = -STEP_COST

    # 5. Total
    reward = queue_penalty + throughput_bonus + starvation_pen + step_cost
    reward = round(reward, 4)

    reward_info = {
        "r_queue_penalty":   round(queue_penalty,   4),
        "r_throughput_bonus":round(throughput_bonus,4),
        "r_starvation":      round(starvation_pen,  4),
        "r_step_cost":       round(step_cost,       4),
        "r_total":           reward,
        "total_queue":       total_queue,
        "max_wait":          max_wait,
        "starvation_hit":    starvation_hit,
        "cars_cleared":      cars_cleared,
    }
    return reward, reward_info


def reward_summary(episode_rewards: list, episode_infos: list) -> Dict:
    """
    Aggregate reward breakdown across an entire episode.

    Parameters
    ----------
    episode_rewards : list of float — reward per step
    episode_infos   : list of dict  — info dict per step

    Returns
    -------
    dict with mean/sum statistics for reporting
    """
    total_reward      = round(sum(episode_rewards), 3)
    avg_reward        = round(total_reward / max(len(episode_rewards), 1), 3)
    total_cleared     = sum(i.get("cars_cleared", 0)        for i in episode_infos)
    starvation_events = sum(1 for i in episode_infos if i.get("starvation_hit", False))
    avg_queue         = round(sum(i.get("total_queue", 0)   for i in episode_infos)
                              / max(len(episode_infos), 1), 2)
    max_wait_seen     = max((i.get("max_wait", 0)           for i in episode_infos), default=0)

    return {
        "total_reward":      total_reward,
        "avg_reward":        avg_reward,
        "total_cleared":     total_cleared,
        "avg_queue_load":    avg_queue,
        "starvation_events": starvation_events,
        "max_wait_seen":     max_wait_seen,
    }