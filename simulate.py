"""
simulate.py — TrafficRL Simulation Runner
==========================================
Trains a Q-Learning agent, then runs a head-to-head comparison
against the Greedy baseline across multiple evaluation episodes.

Usage
-----
  python simulate.py                          # default: 300 train + 20 eval
  python simulate.py --train 500 --eval 30   # custom counts
  python simulate.py --eval-only             # skip training, load saved Q-table
  python simulate.py --no-llm                # skip LLM scoring
  python simulate.py --policy greedy         # evaluate greedy only
"""

import argparse
import time
from typing import List, Dict

from environment import TrafficEnv, EPISODE_LENGTH
from agent       import QLearningAgent, GreedyAgent
from grader      import grade_episode, print_report
from reward      import reward_summary
from llm_scorer  import score_episode, print_llm_report

Q_TABLE_PATH = "q_table.json"


# ── Training ────────────────────────────────────────────────────────────────

def train(agent: QLearningAgent, n_episodes: int, verbose: bool = True) -> List[float]:
    """
    Train the Q-learning agent for n_episodes.

    Returns list of total reward per training episode.
    """
    env = TrafficEnv(seed=42)
    train_rewards = []

    print(f"\n{'='*55}")
    print(f"  TRAINING — {n_episodes} episodes")
    print(f"{'='*55}")

    for ep in range(1, n_episodes + 1):
        obs     = env.reset()
        ep_rew  = 0.0
        done    = False

        while not done:
            action              = agent.select_action(obs)
            next_obs, rew, done, _ = env.step(action)
            agent.update(obs, action, rew, next_obs, done)
            obs    = next_obs
            ep_rew += rew

        agent.decay_epsilon()
        train_rewards.append(ep_rew)

        if verbose and ep % 50 == 0:
            last50 = sum(train_rewards[-50:]) / 50
            print(f"  Ep {ep:>4}/{n_episodes}  "
                  f"avg_reward(last50)={last50:+.2f}  "
                  f"ε={agent.epsilon:.3f}  "
                  f"states={len(agent.q_table)}")

    print(f"\n  Training complete. Final ε={agent.epsilon:.3f}")
    agent.save(Q_TABLE_PATH)
    return train_rewards


# ── Single Episode Runner ───────────────────────────────────────────────────

def run_episode(agent, env: TrafficEnv) -> tuple:
    """Run one evaluation episode. Returns (rewards, infos)."""
    obs    = env.reset()
    done   = False
    rewards, infos = [], []

    while not done:
        action               = agent.select_action(obs)
        obs, rew, done, info = env.step(action)
        rewards.append(rew)
        infos.append(info)

    return rewards, infos


# ── Evaluation ──────────────────────────────────────────────────────────────

def evaluate(
    agent,
    n_episodes: int,
    use_llm:    bool = True,
    seed:       int  = 0,
) -> Dict:
    """
    Evaluate an agent across n_episodes and return aggregated results.
    """
    env = TrafficEnv(seed=seed)

    all_rewards:  List[float] = []
    all_cleared:  List[int]   = []
    all_scores:   List[float] = []
    all_grades:   List[str]   = []
    all_llm:      List[float] = []

    print(f"\n{'='*55}")
    print(f"  EVALUATION — {agent.name}  ({n_episodes} episodes)")
    print(f"{'='*55}")

    for ep in range(1, n_episodes + 1):
        rewards, infos = run_episode(agent, env)

        # Grader
        report    = grade_episode(infos, rewards)
        ss        = report["summary_stats"]
        all_rewards.append(ss["total_reward"])
        all_cleared.append(ss["total_cleared"])
        all_scores.append(report["total_score"])
        all_grades.append(report["grade"])

        # LLM scorer
        llm_score = 0.0
        if use_llm:
            llm_result = score_episode({**ss, "policy": agent.name})
            llm_score  = llm_result["llm_total"]
        all_llm.append(llm_score)

        combined = report["total_score"] + llm_score
        print(f"  Ep {ep:>2}  reward={ss['total_reward']:+7.1f}  "
              f"cleared={ss['total_cleared']:>3}  "
              f"avgWait={ss['avg_wait']:>5.1f}s  "
              f"grade={report['grade']:<10}  "
              f"score={combined:.2f}")

    # Summary
    n      = n_episodes
    avg_r  = sum(all_rewards)  / n
    avg_cl = sum(all_cleared)  / n
    avg_sc = sum(all_scores)   / n
    avg_lm = sum(all_llm)      / n
    pass_r = sum(1 for g in all_grades if g == "PASS") / n

    print(f"\n  ── {agent.name} Aggregate ────────────────────────────")
    print(f"  Avg reward     : {avg_r:+.2f}")
    print(f"  Avg cleared    : {avg_cl:.1f} cars/episode")
    print(f"  Avg prog score : {avg_sc:.2f} / 3.5")
    print(f"  Avg LLM score  : {avg_lm:.2f} / 1.4")
    print(f"  Pass rate      : {pass_r:.0%}")
    print(f"  ─────────────────────────────────────────────────────")

    return {
        "agent":      agent.name,
        "avg_reward": round(avg_r,  3),
        "avg_cleared":round(avg_cl, 2),
        "avg_prog":   round(avg_sc, 3),
        "avg_llm":    round(avg_lm, 3),
        "pass_rate":  round(pass_r, 3),
    }


# ── Comparison Table ────────────────────────────────────────────────────────

def print_comparison(results: List[Dict]) -> None:
    print(f"\n{'='*65}")
    print(f"  HEAD-TO-HEAD COMPARISON")
    print(f"{'='*65}")
    header = f"  {'Agent':<22} {'AvgReward':>10} {'Cleared':>8} {'ProgScore':>10} {'LLM':>6} {'PassRate':>9}"
    print(header)
    print(f"  {'─'*60}")
    for r in results:
        combined = r['avg_prog'] + r['avg_llm']
        print(f"  {r['agent']:<22} {r['avg_reward']:>+10.2f} {r['avg_cleared']:>8.1f} "
              f"{r['avg_prog']:>10.2f} {r['avg_llm']:>6.2f} {r['pass_rate']:>9.0%}")
    print(f"  {'─'*60}")

    best = max(results, key=lambda x: x['avg_reward'])
    print(f"\n  🏆 Winner: {best['agent']} (avg reward {best['avg_reward']:+.2f})\n")


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="TrafficRL Simulation Runner")
    p.add_argument("--train",      type=int,  default=300,     help="Training episodes")
    p.add_argument("--eval",       type=int,  default=20,      help="Evaluation episodes")
    p.add_argument("--eval-only",  action="store_true",        help="Skip training, load saved Q-table")
    p.add_argument("--no-llm",     action="store_true",        help="Skip LLM scoring")
    p.add_argument("--policy",     choices=["both","rl","greedy"], default="both")
    p.add_argument("--seed",       type=int,  default=99)
    p.add_argument("--verbose",    action="store_true",        help="Show per-step detail during training")
    return p.parse_args()


def main():
    args    = parse_args()
    use_llm = not args.no_llm
    results = []

    print("\n" + "█"*55)
    print("  TrafficRL — Smart Traffic Light Control")
    print("  Mini RL Environment · Hackathon Round-1")
    print("█"*55)

    # ── Q-Learning agent ────────────────────────────────────────────────
    if args.policy in ("both", "rl"):
        rl_agent = QLearningAgent(
            alpha=0.1, gamma=0.95,
            epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995,
            seed=args.seed,
        )

        if args.eval_only:
            rl_agent.load(Q_TABLE_PATH)
        else:
            train(rl_agent, n_episodes=args.train, verbose=True)
            # After training, set epsilon to 0 for pure exploitation
            rl_agent.epsilon = 0.0

        result = evaluate(rl_agent, n_episodes=args.eval, use_llm=use_llm, seed=args.seed)
        results.append(result)

    # ── Greedy baseline ─────────────────────────────────────────────────
    if args.policy in ("both", "greedy"):
        greedy_agent = GreedyAgent()
        result       = evaluate(greedy_agent, n_episodes=args.eval, use_llm=use_llm, seed=args.seed)
        results.append(result)

    # ── Comparison ──────────────────────────────────────────────────────
    if len(results) > 1:
        print_comparison(results)

    print("  Done. Open demo/traffic-rl.html in a browser for the live demo.\n")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"  Total runtime: {time.time()-t0:.1f}s")