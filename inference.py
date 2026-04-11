"""
inference.py — TrafficRL OpenEnv Inference Script
===================================================
Connects to the running environment server and runs a full episode
using an LLM (via OpenAI-compatible API) as the decision-making agent.

Environment Variables (set these before running)
-------------------------------------------------
  API_BASE_URL   Base URL of the environment server
                 Default: http://localhost:7860
  MODEL_NAME     LLM model to use for action selection
                 Default: gpt-4o-mini
  HF_TOKEN       HuggingFace token (for private spaces / auth)
                 Not required for public spaces
  OPENAI_API_KEY OpenAI key for the LLM (required for LLM policy)

Logging Format (strict OpenEnv requirement)
-------------------------------------------
  [START]  — printed once at episode begin
  [STEP]   — printed once per step with obs/action/reward
  [END]    — printed once with episode summary

Usage
-----
  python inference.py
  python inference.py --task medium --episodes 3
"""

import os
import sys
import json
import time
import argparse
import requests
from typing import List, Dict, Optional


# ── Config from environment ────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:7860").rstrip("/")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN",     "")
OPENAI_KEY   = os.environ.get("OPENAI_API_KEY", "")

HEADERS = {}
if HF_TOKEN:
    HEADERS["Authorization"] = f"Bearer {HF_TOKEN}"


# ── HTTP helpers ───────────────────────────────────────────────────────────

def _post(endpoint: str, body: dict = None, timeout: int = 30) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    r   = requests.post(url, json=body or {}, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _get(endpoint: str, timeout: int = 10) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    r   = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ── Action selection policies ──────────────────────────────────────────────

def greedy_action(obs: List[int]) -> int:
    """Serve whichever axis has more cars. No LLM call needed."""
    qN, qS, qE, qW = obs
    return 0 if (qN + qS) >= (qE + qW) else 1


def llm_action(obs: List[int], step: int, history: List[Dict]) -> int:
    """
    Use an OpenAI-compatible LLM to select the next action.
    Falls back to greedy if no API key is set or call fails.
    """
    if not OPENAI_KEY:
        return greedy_action(obs)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_KEY)

        history_str = "\n".join(
            f"  Step {h['step']}: obs={h['obs']} action={h['action']} reward={h['reward']:.2f}"
            for h in history[-5:]   # last 5 steps as context
        ) or "  (no history yet)"

        prompt = f"""You are controlling a 4-way traffic intersection.

Current state (step {step}/60):
  Queue lengths: North={obs[0]}, South={obs[1]}, East={obs[2]}, West={obs[3]}

Recent history:
{history_str}

Choose one action:
  0 = Set North-South axis GREEN (North and South get green lights)
  1 = Set East-West axis GREEN (East and West get green lights)

Rules:
- Serve the direction with more waiting cars to minimise total wait time
- Avoid letting any direction wait too long (starvation penalty at 90 steps)

Respond with ONLY a single digit: 0 or 1"""

        response = client.chat.completions.create(
            model       = MODEL_NAME,
            messages    = [{"role": "user", "content": prompt}],
            max_tokens  = 5,
            temperature = 0.0,
        )
        raw    = response.choices[0].message.content.strip()
        action = int(raw[0]) if raw and raw[0] in "01" else greedy_action(obs)
        return action
    except Exception as e:
        print(f"  [LLM] API call failed ({e}), falling back to greedy.", flush=True)
        return greedy_action(obs)


# ── Episode runner ─────────────────────────────────────────────────────────

def run_episode(task: str = "easy", use_llm: bool = True, episode_num: int = 1) -> Dict:
    """
    Run one full episode against the environment server.

    Returns episode summary dict.
    """
    # ── [START] ────────────────────────────────────────────────────────────
    print(f"\n[START] episode={episode_num} task={task} policy={'llm' if use_llm else 'greedy'} "
          f"model={MODEL_NAME if use_llm else 'greedy'} server={API_BASE_URL}",
          flush=True)

    # Reset environment
    reset_data   = _post("/reset")
    obs          = reset_data["observation"]
    history: List[Dict] = []
    total_reward = 0.0
    total_cleared = 0
    step_count   = 0
    done         = False

    while not done:
        step_count += 1

        # Select action
        if use_llm and OPENAI_KEY:
            action = llm_action(obs, step_count, history)
        else:
            action = greedy_action(obs)

        # Step environment
        step_data    = _post("/step", {"action": action})
        next_obs     = step_data["observation"]
        reward       = step_data["reward"]
        done         = step_data["done"]
        info         = step_data["info"]
        cleared_this = info.get("cars_cleared", 0)

        total_reward  += reward
        total_cleared += cleared_this

        # ── [STEP] ─────────────────────────────────────────────────────────
        print(
            f"[STEP] step={step_count:02d} obs={obs} action={action} "
            f"reward={reward:+.4f} done={done} "
            f"phase={info.get('phase','?')} cleared={cleared_this} "
            f"queues=N{info['queues']['N']}S{info['queues']['S']}"
            f"E{info['queues']['E']}W{info['queues']['W']}",
            flush=True,
        )

        history.append({
            "step":    step_count,
            "obs":     obs,
            "action":  action,
            "reward":  reward,
            "cleared": cleared_this,
        })
        obs = next_obs

        # Safety: stop if server says done or max steps reached
        if step_count >= 60:
            break

    # Grade the episode
    try:
        grade_data = _post("/grade", {
            "task":          task,
            "total_cleared": total_cleared,
            "total_reward":  round(total_reward, 4),
        })
    except Exception as e:
        grade_data = {"grade": "UNKNOWN", "score": 0, "max_score": 1, "error": str(e)}

    # ── [END] ──────────────────────────────────────────────────────────────
    print(
        f"[END] episode={episode_num} steps={step_count} "
        f"total_reward={total_reward:.4f} "
        f"total_cleared={total_cleared} "
        f"grade={grade_data.get('grade','?')} "
        f"score={grade_data.get('score',0)}/{grade_data.get('max_score',1)} "
        f"task={task}",
        flush=True,
    )

    return {
        "episode":       episode_num,
        "task":          task,
        "steps":         step_count,
        "total_reward":  round(total_reward, 4),
        "total_cleared": total_cleared,
        "grade":         grade_data.get("grade"),
        "score":         grade_data.get("score"),
        "max_score":     grade_data.get("max_score"),
    }


# ── Main ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="TrafficRL OpenEnv Inference Runner")
    p.add_argument("--task",     choices=["easy","medium","hard"], default="easy")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--no-llm",   action="store_true", help="Force greedy policy")
    return p.parse_args()


def main():
    args = parse_args()
    use_llm = not args.no_llm

    # Verify server is up
    print(f"Connecting to environment server at {API_BASE_URL} ...", flush=True)
    try:
        health = _get("/health")
        print(f"Server healthy: {health}", flush=True)
    except Exception as e:
        print(f"ERROR: Cannot reach server at {API_BASE_URL}: {e}", file=sys.stderr)
        sys.exit(1)

    results = []
    t0      = time.time()

    for ep in range(1, args.episodes + 1):
        summary = run_episode(task=args.task, use_llm=use_llm, episode_num=ep)
        results.append(summary)

        # Guard: stay well within 20-minute limit
        elapsed = time.time() - t0
        if elapsed > 18 * 60:
            print(f"[WARN] Approaching 20-min limit ({elapsed:.0f}s elapsed). Stopping early.", flush=True)
            break

    # Final summary
    print("\n" + "="*55, flush=True)
    print("INFERENCE COMPLETE", flush=True)
    for r in results:
        print(f"  Ep {r['episode']}: reward={r['total_reward']:+.2f}  "
              f"cleared={r['total_cleared']}  grade={r['grade']}  "
              f"score={r['score']}/{r['max_score']}", flush=True)
    print(f"Total runtime: {time.time()-t0:.1f}s", flush=True)
    print("="*55, flush=True)


if __name__ == "__main__":
    main()
