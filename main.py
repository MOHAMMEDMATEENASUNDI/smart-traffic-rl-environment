"""
server.py — TrafficRL FastAPI Server (OpenEnv compliant)
=========================================================
Endpoints
---------
  POST /reset        → reset environment, return initial observation
  POST /step         → take action, return (obs, reward, done, info)
  GET  /state        → current environment state snapshot
  GET  /health       → liveness check
  GET  /info         → environment metadata
  GET  /tasks        → list of 3 tasks with graders
  POST /grade        → programmatic grade for a completed episode
  GET  /             → serves traffic-rl.html demo (if present)

All responses are JSON with HTTP 200.  Errors return 4xx/5xx with detail.
"""

import os
import traceback
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from environment import TrafficEnv

# ── App setup ──────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "TrafficRL — Smart Traffic Light Control",
    description = "OpenEnv-compliant RL environment for adaptive traffic signal control.",
    version     = "1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# One global environment instance (stateful, single-session)
env = TrafficEnv(seed=42)


# ── Pydantic Models ────────────────────────────────────────────────────────

class Observation(BaseModel):
    """Observation returned by /reset and /step."""
    observation:     List[int]       = Field(..., description="[qN, qS, qE, qW] — queue lengths")
    observation_dim: int             = Field(4,   description="Dimensionality")
    phase:           str             = Field(..., description="Current signal phase")
    lights:          Dict[str, str]  = Field(..., description="Light state per direction")
    queues:          Dict[str, int]  = Field(..., description="Cars waiting per direction")
    step:            int             = Field(..., description="Current step in episode")
    done:            bool            = Field(..., description="Whether episode has ended")
    action_space:    Optional[Dict]  = Field(None)


class Action(BaseModel):
    """Action sent to /step."""
    action: int = Field(..., ge=0, le=1,
                        description="0 = prefer NS-green, 1 = prefer EW-green")


class StepResponse(BaseModel):
    """Response from /step."""
    observation: List[int]
    reward:      float
    done:        bool
    info:        Dict[str, Any]


class Reward(BaseModel):
    """Reward components (returned inside StepResponse.info)."""
    total:           float
    throughput_bonus: float
    queue_penalty:   float
    starvation_penalty: float
    step_cost:       float


class GradeRequest(BaseModel):
    """Body for POST /grade (optional; grades current episode stats if omitted)."""
    total_cleared:  Optional[int]   = None
    avg_wait:       Optional[float] = None
    max_wait:       Optional[int]   = None
    total_reward:   Optional[float] = None
    task:           Optional[str]   = "easy"   # easy | medium | hard


class GradeResponse(BaseModel):
    checks:      List[Dict]
    score:       float
    max_score:   float
    grade:       str
    task:        str


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Liveness probe — always returns 200."""
    return {"status": "ok", "service": "TrafficRL"}


@app.get("/info")
def info():
    """Environment metadata for openenv validate."""
    return {
        "name":             "TrafficRL",
        "version":          "1.0.0",
        "description":      "Smart 4-way traffic light control via RL.",
        "observation_space": env.observation_space,
        "action_space":      env.action_space,
        "episode_length":    60,
        "tasks":            ["easy", "medium", "hard"],
        "reward_range":     [-20.0, 10.0],
        "openenv_version":  "1.0",
    }


@app.post("/reset", response_model=None)
def reset():
    """
    Reset the environment to a new episode.
    Returns the initial observation.
    """
    try:
        result = env.reset()
        return JSONResponse(content=result, status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}\n{traceback.format_exc()}")


@app.post("/step", response_model=None)
def step(body: Action):
    """
    Take one action in the environment.
    Returns observation, reward, done flag, and info dict.
    """
    try:
        obs, reward, done, info = env.step(body.action)
        return JSONResponse(content={
            "observation": obs,
            "reward":      reward,
            "done":        done,
            "info":        info,
        }, status_code=200)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Step failed: {str(e)}\n{traceback.format_exc()}")


@app.get("/state")
def state():
    """Return full current environment state snapshot."""
    try:
        return JSONResponse(content=env.get_state(), status_code=200)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tasks")
def tasks():
    """Return the 3 graded tasks."""
    return {
        "tasks": [
            {
                "id":          "easy",
                "name":        "Minimize Average Wait",
                "description": "Keep average wait time across all directions below 20 steps.",
                "metric":      "avg_wait_time",
                "threshold":   20,
                "reward_type": "dense",
                "max_score":   1.0,
            },
            {
                "id":          "medium",
                "name":        "Maximize Throughput",
                "description": "Clear more than 30 cars per 60-step episode.",
                "metric":      "cars_cleared",
                "threshold":   30,
                "reward_type": "dense",
                "max_score":   2.0,
            },
            {
                "id":          "hard",
                "name":        "Avoid Starvation & Balance Queues",
                "description": "No direction waits >90 steps AND final queue std-dev < 2.0.",
                "metric":      "starvation_and_balance",
                "threshold":   {"max_wait": 90, "queue_std": 2.0},
                "reward_type": "dense",
                "max_score":   3.0,
            },
        ]
    }


@app.post("/grade", response_model=None)
def grade(body: GradeRequest = GradeRequest()):
    """
    Programmatically grade the current (or a described) episode.
    Pulls live stats from env if fields are omitted.
    """
    import statistics, math
    s      = env.get_state()
    queues = list(s["queues"].values())

    # Use provided values or live env stats
    cleared     = body.total_cleared if body.total_cleared is not None else s["ep_cleared"]
    avg_wait    = body.avg_wait      if body.avg_wait is not None      else float(sum(s["wait_times"].values()) / 4)
    max_wait    = body.max_wait      if body.max_wait is not None      else s["wait_times"] and max(s["wait_times"].values())
    total_r     = body.total_reward  if body.total_reward is not None  else s["avg_reward"] * max(s["step"], 1)
    q_std       = statistics.stdev(queues) if len(queues) > 1 else 0.0
    task        = body.task or "easy"

    checks = []
    score  = 0.0

    if task == "easy":
        p = avg_wait < 20
        checks.append({"check": "avg_wait < 20 steps", "passed": p,
                        "value": round(avg_wait, 2), "points": 1.0 if p else 0.0})
        score = 1.0 if p else 0.0
        max_s = 1.0

    elif task == "medium":
        p1 = cleared >= 30
        p2 = avg_wait < 30
        checks.append({"check": "cleared >= 30 cars", "passed": p1,
                        "value": cleared, "points": 1.5 if p1 else 0.0})
        checks.append({"check": "avg_wait < 30 steps", "passed": p2,
                        "value": round(avg_wait, 2), "points": 0.5 if p2 else 0.0})
        score = (1.5 if p1 else 0) + (0.5 if p2 else 0)
        max_s = 2.0

    elif task == "hard":
        p1 = max_wait <= 90
        p2 = q_std < 2.0
        p3 = cleared >= 20
        checks.append({"check": "max_wait <= 90 steps", "passed": p1,
                        "value": max_wait, "points": 1.0 if p1 else 0.0})
        checks.append({"check": "queue std-dev < 2.0", "passed": p2,
                        "value": round(q_std, 2), "points": 1.0 if p2 else 0.0})
        checks.append({"check": "cleared >= 20 cars", "passed": p3,
                        "value": cleared, "points": 1.0 if p3 else 0.0})
        score = (1.0 if p1 else 0) + (1.0 if p2 else 0) + (1.0 if p3 else 0)
        max_s = 3.0
    else:
        raise HTTPException(status_code=400, detail="task must be 'easy', 'medium', or 'hard'")

    passed = sum(1 for c in checks if c["passed"])
    grade_str = "PASS" if score >= max_s * 0.6 else ("BORDERLINE" if score > 0 else "FAIL")

    return JSONResponse(content={
        "checks":    checks,
        "score":     round(score, 2),
        "max_score": max_s,
        "passed":    passed,
        "grade":     grade_str,
        "task":      task,
    }, status_code=200)


@app.get("/", response_class=HTMLResponse)
def index():
    """Serve the interactive demo HTML if present, else show API info."""
    html_path = "traffic-rl.html"
    if os.path.exists(html_path):
        with open(html_path) as f:
            return HTMLResponse(content=f.read(), status_code=200)
    # Fallback: plain API landing page
    return HTMLResponse(content="""
<!DOCTYPE html><html><head><title>TrafficRL API</title>
<style>body{font-family:monospace;background:#0a0a0f;color:#e8e8f0;padding:40px;}</style>
</head><body>
<h1>🚦 TrafficRL API</h1>
<p>OpenEnv-compliant traffic signal control environment.</p>
<ul>
  <li><a href="/docs" style="color:#00e5ff">Interactive API Docs (Swagger)</a></li>
  <li><a href="/health" style="color:#00e5ff">GET /health</a></li>
  <li><a href="/info"   style="color:#00e5ff">GET /info</a></li>
  <li><a href="/state"  style="color:#00e5ff">GET /state</a></li>
  <li><a href="/tasks"  style="color:#00e5ff">GET /tasks</a></li>
</ul>
<p>POST /reset | POST /step {"action": 0} | POST /grade</p>
</body></html>
""", status_code=200)


# ── Entry point ────────────────────────────────────────────────────────────
def main():
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("main:app", host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()
