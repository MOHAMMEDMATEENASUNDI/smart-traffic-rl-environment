"""
grader.py — TrafficRL Episode Grader
======================================
Evaluates an episode against programmatic thresholds and produces
a structured pass/fail report used by simulate.py and llm_scorer.py.

Checks
------
1. Average wait time        < 30 steps    (+1.0 pts)
2. Throughput               > 20 cars     (+1.0 pts)
3. No starvation            max wait ≤ 90 (+0.5 pts)
4. Queue balance            std < 3.0     (+0.5 pts)
5. Phase efficiency         > 60 %        (+0.5 pts)

Max programmatic score: 3.5 pts
Max with LLM scoring  : 3.5 + 1.4 = 4.9 pts
"""

from typing import List, Dict
import statistics


# ── Thresholds ─────────────────────────────────────────────────────────────
WAIT_THRESHOLD          = 30     # avg steps waiting per direction
THROUGHPUT_THRESHOLD    = 20     # total cars cleared per episode
STARVATION_THRESHOLD    = 90     # max wait steps before starvation
QUEUE_STD_THRESHOLD     = 3.0   # std of final queues (balance check)
PHASE_EFF_THRESHOLD     = 0.60  # fraction of steps where agent clears cars


# ── Main Grader ────────────────────────────────────────────────────────────

def grade_episode(
    episode_infos:  List[Dict],
    episode_rewards: List[float],
) -> Dict:
    """
    Grade a completed episode.

    Parameters
    ----------
    episode_infos   : list of info dicts returned by env.step()
    episode_rewards : list of float rewards per step

    Returns
    -------
    report : dict with keys:
        checks          — list of individual check results
        total_score     — float, sum of passed check scores
        max_score       — float, maximum possible score
        passed          — int, number of checks passed
        summary_stats   — dict, key episode statistics
        grade           — str, "PASS" / "BORDERLINE" / "FAIL"
    """
    if not episode_infos:
        return {"error": "No episode data provided."}

    # ── Extract stats ───────────────────────────────────────────────────
    total_steps   = len(episode_infos)
    total_cleared = sum(i.get("cars_cleared", 0) for i in episode_infos)

    all_wait_times = []
    for i in episode_infos:
        wt = i.get("wait_times", {})
        all_wait_times.extend(wt.values())

    avg_wait     = statistics.mean(all_wait_times) if all_wait_times else 0
    max_wait     = max(all_wait_times)              if all_wait_times else 0

    final_queues = list(episode_infos[-1].get("queues", {}).values())
    queue_std    = statistics.stdev(final_queues) if len(final_queues) > 1 else 0

    active_steps = sum(
        1 for i in episode_infos
        if i.get("phase") in ("ns-green", "ew-green") and i.get("cars_cleared", 0) > 0
    )
    phase_efficiency = active_steps / max(total_steps, 1)

    # ── Evaluate checks ─────────────────────────────────────────────────
    checks = [
        _check(
            name    = "Avg wait time < 30 steps",
            passed  = avg_wait < WAIT_THRESHOLD,
            score   = 1.0,
            detail  = f"avg_wait={avg_wait:.1f} steps",
        ),
        _check(
            name    = "Throughput > 20 cars",
            passed  = total_cleared >= THROUGHPUT_THRESHOLD,
            score   = 1.0,
            detail  = f"cleared={total_cleared} cars",
        ),
        _check(
            name    = "No starvation (max wait ≤ 90 steps)",
            passed  = max_wait <= STARVATION_THRESHOLD,
            score   = 0.5,
            detail  = f"max_wait={max_wait} steps",
        ),
        _check(
            name    = "Queue balance (std < 3.0)",
            passed  = queue_std < QUEUE_STD_THRESHOLD,
            score   = 0.5,
            detail  = f"final queue std={queue_std:.2f}",
        ),
        _check(
            name    = "Phase efficiency > 60%",
            passed  = phase_efficiency >= PHASE_EFF_THRESHOLD,
            score   = 0.5,
            detail  = f"efficiency={phase_efficiency:.1%}",
        ),
    ]

    total_score = sum(c["score"] for c in checks if c["passed"])
    max_score   = sum(c["score"] for c in checks)
    n_passed    = sum(1 for c in checks if c["passed"])

    if total_score >= 2.5:
        grade = "PASS"
    elif total_score >= 1.5:
        grade = "BORDERLINE"
    else:
        grade = "FAIL"

    return {
        "checks":       checks,
        "total_score":  round(total_score, 2),
        "max_score":    round(max_score,   2),
        "passed":       n_passed,
        "total_checks": len(checks),
        "grade":        grade,
        "summary_stats": {
            "avg_wait":          round(avg_wait, 2),
            "max_wait":          max_wait,
            "total_cleared":     total_cleared,
            "queue_std":         round(queue_std, 2),
            "phase_efficiency":  round(phase_efficiency, 3),
            "total_reward":      round(sum(episode_rewards), 3),
            "steps":             total_steps,
        },
    }


def print_report(report: Dict, agent_name: str = "") -> None:
    """Pretty-print a grader report to stdout."""
    title = f"  Grader Report — {agent_name}  " if agent_name else "  Grader Report  "
    width = max(60, len(title) + 4)
    bar   = "─" * width

    print(f"\n┌{bar}┐")
    print(f"│{title.center(width)}│")
    print(f"├{bar}┤")

    for c in report["checks"]:
        symbol = "✓" if c["passed"] else "✗"
        line   = f"  {symbol}  {c['name']:<38}  {c['detail']}"
        pts    = f"+{c['score']}" if c["passed"] else " 0  "
        print(f"│ {line:<{width-6}} {pts} │")

    print(f"├{bar}┤")
    ss = report["summary_stats"]
    print(f"│  Score : {report['total_score']}/{report['max_score']} pts"
          f"  |  Grade : {report['grade']}"
          f"  |  Passed : {report['passed']}/{report['total_checks']}"
          f"{'':>{width - 60}}│")
    print(f"│  Cleared={ss['total_cleared']} cars"
          f"  AvgWait={ss['avg_wait']}s"
          f"  MaxWait={ss['max_wait']}s"
          f"  Reward={ss['total_reward']}"
          f"{'':>{width - 68}}│")
    print(f"└{bar}┘\n")


# ── Helper ─────────────────────────────────────────────────────────────────

def _check(name: str, passed: bool, score: float, detail: str) -> Dict:
    return {"name": name, "passed": passed, "score": score if passed else 0.0,
            "max_score": score, "detail": detail}