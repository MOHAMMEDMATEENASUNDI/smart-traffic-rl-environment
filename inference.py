"""
inference.py — TrafficRL OpenEnv Inference Script (ROBUST VERSION)
"""

import os
import sys
import json
import time
import argparse
import requests
from typing import List, Dict, Optional

# ── Config ────────────────────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:7860").rstrip("/")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN", "")
OPENAI_KEY   = os.environ.get("OPENAI_API_KEY", "")

HEADERS = {}
if HF_TOKEN:
    HEADERS["Authorization"] = f"Bearer {HF_TOKEN}"

# ── Retry Wrapper ─────────────────────────────────────────────────────────

def request_with_retry(method, url, retries=5, timeout=20, **kwargs):
    for attempt in range(retries):
        try:
            return method(url, timeout=timeout, **kwargs)
        except requests.exceptions.RequestException as e:
            print(f"[Retry {attempt+1}/{retries}] {e}", flush=True)
            time.sleep(2)

    raise RuntimeError(f"Failed after {retries} retries: {url}")

def _post(endpoint: str, body: dict = None) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    r = request_with_retry(requests.post, url, json=body or {}, headers=HEADERS)
    r.raise_for_status()
    return r.json()

def _get(endpoint: str) -> dict:
    url = f"{API_BASE_URL}{endpoint}"
    r = request_with_retry(requests.get, url, headers=HEADERS)
    r.raise_for_status()
    return r.json()

# ── Warm-up (CRITICAL FIX) ────────────────────────────────────────────────

def warmup_server():
    print("Warming up server...", flush=True)
    for i in range(10):
        try:
            _get("/health")
            print("Server is ready ✅", flush=True)
            return
        except Exception:
            print(f"Waiting for server... ({i+1}/10)", flush=True)
            time.sleep(3)
    raise RuntimeError("Server did not become ready in time")

# ── Policies ──────────────────────────────────────────────────────────────

def greedy_action(obs: List[int]) -> int:
    qN, qS, qE, qW = obs
    return 0 if (qN + qS) >= (qE + qW) else 1

def llm_action(obs: List[int], step: int, history: List[Dict]) -> int:
    if not OPENAI_KEY:
        return greedy_action(obs)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=OPENAI_KEY)

        prompt = f"""Queues: N={obs[0]} S={obs[1]} E={obs[2]} W={obs[3]}
Choose 0 (NS) or 1 (EW). Only output 0 or 1."""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=5,
            temperature=0.0,
        )

        raw = response.choices[0].message.content.strip()
        return int(raw[0]) if raw and raw[0] in "01" else greedy_action(obs)

    except Exception as e:
        print(f"[LLM FAIL] {e}", flush=True)
        return greedy_action(obs)

# ── Episode Runner ────────────────────────────────────────────────────────

def run_episode(task="easy", use_llm=True, episode_num=1):
    print(f"\n[START] episode={episode_num} task={task} policy={'llm' if use_llm else 'greedy'} server={API_BASE_URL}", flush=True)

    try:
        reset_data = _post("/reset")
    except Exception as e:
        print(f"[FATAL] Reset failed: {e}", flush=True)
        return {}

    obs = reset_data["observation"]
    total_reward = 0
    total_cleared = 0
    step_count = 0
    done = False

    while not done and step_count < 60:
        step_count += 1

        try:
            action = llm_action(obs, step_count, []) if use_llm else greedy_action(obs)
            step_data = _post("/step", {"action": action})

            obs = step_data["observation"]
            reward = step_data["reward"]
            done = step_data["done"]
            info = step_data["info"]

            total_reward += reward
            total_cleared += info.get("cars_cleared", 0)

            print(f"[STEP] step={step_count} obs={obs} action={action} reward={reward:.3f} done={done}", flush=True)

        except Exception as e:
            print(f"[STEP ERROR] {e}", flush=True)
            break

    # Grade safely
    try:
        grade_data = _post("/grade", {
            "task": task,
            "total_cleared": total_cleared,
            "total_reward": total_reward
        })
    except Exception as e:
        grade_data = {"grade": "UNKNOWN", "score": 0, "max_score": 1}

    print(f"[END] episode={episode_num} steps={step_count} reward={total_reward:.2f} cleared={total_cleared} grade={grade_data.get('grade')}", flush=True)

    return grade_data

# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="easy")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    print(f"Connecting to {API_BASE_URL}", flush=True)

    try:
        warmup_server()
    except Exception as e:
        print(f"[FATAL] Server not reachable: {e}", flush=True)
        sys.exit(1)

    for i in range(1, args.episodes + 1):
        run_episode(task=args.task, use_llm=not args.no_llm, episode_num=i)

    print("\nInference completed successfully ✅", flush=True)


if __name__ == "__main__":
    main()
