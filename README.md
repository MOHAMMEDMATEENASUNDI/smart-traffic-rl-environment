# 🚦 TrafficRL — Smart Traffic Light Control System

> **Hackathon Round-1 Submission** | Build  Mini RL Environment
> Team Name :[THE OTTOMAN'S]  Huggingface Username:[Mateen-AI]

A complete reinforcement learning environment where a Q-Learning agent
learns to control a 4-way intersection — minimising wait times,
maximising throughput, and eliminating lane starvation.

---

## 📁 Project Structure

```
traffic-rl/
│
├── environment.py      # MDP: state, actions, step(), phase safety logic
├── reward.py           # Reward function: queue penalty + throughput + starvation
├── agent.py            # QLearningAgent (tabular) + GreedyAgent (baseline)
├── grader.py           # Programmatic episode evaluator (5 checks, 3.5 pts max)
├── llm_scorer.py       # OpenAI / Anthropic / heuristic qualitative scoring
├── simulate.py         # Train + evaluate + compare RL vs greedy
│___server.py           # flask
├── demo/
│   └── traffic-rl.html # Interactive browser demo (no install needed)
│
├── requirements.txt    # Python dependencies
├── Dockerfile          # Python 3.11, installs deps, runs simulate.py
└── README.md           # This file
```

---

## 💡 Core Idea

Urban traffic lights run on **fixed timers** — they cycle regardless of
how many cars are waiting.  This wastes thousands of hours of commuter time
every day.

**TrafficRL** frames the intersection as a Markov Decision Process (MDP):

| MDP Component | Definition |
|---|---|
| **State** | Queue lengths `(qN, qS, qE, qW)` — how many cars are waiting in each direction |
| **Action** | `0` = prefer NS-green next, `1` = prefer EW-green next |
| **Reward** | Composite signal: throughput bonus − wait penalty − starvation penalty |
| **Episode** | 60 simulation steps (one traffic cycle) |
| **Policy** | Tabular Q-Learning with ε-greedy exploration |

A **GreedyAgent** baseline always serves whichever axis has more cars.
The **QLearningAgent** improves on this by learning the long-term value
of its decisions across thousands of episodes.

---

## ⚡ Reward Function

Reward is calculated at every step from four components:

### 1. Queue Penalty
```
R_queue = −0.10 × (qN + qS + qE + qW)
```
Every car sitting in a queue costs −0.10 per step.

### 2. Throughput Bonus
```
If NS-green:  R_throughput = +0.30 × (qN + qS)
If EW-green:  R_throughput = +0.30 × (qE + qW)
```
Reward scales with the queue being served — clearing a busy lane is worth more.

### 3. Starvation Penalty
```
If any direction waits > 90 steps:  R_starvation = −2.00
```
Prevents the agent from ignoring any one direction indefinitely.

### 4. Step Cost
```
R_step = −0.05  (every step)
```
Discourages slow transitions.

### Total
```
R = R_queue + R_throughput + R_starvation + R_step
```

---

## 🔒 Signal Safety Guarantee

**All-red and all-amber states are structurally impossible.**

### Phase Cycle

```
┌─────────────────────────────────────────────────────────┐
│  ns-green  →  ns-amber  →  ew-green  →  ew-amber  →  … │
│  (N+S=🟢)     (N+S=🟡)    (E+W=🟢)    (E+W=🟡)         │
│  (E+W=🔴)     (E+W=🔴)    (N+S=🔴)    (N+S=🔴)         │
└─────────────────────────────────────────────────────────┘
```

- During **amber** phases: only the transitioning axis is amber; the other stays red ✅
- During **green** phases: one axis is green, the other is red ✅
- **All-red** = impossible ✅
- **All-amber** = impossible ✅

---

## 🧪 Grader Checks

At the end of each episode, the grader evaluates 5 programmatic checks:

| # | Check | Threshold | Points |
|---|---|---|---|
| 1 | Average wait time | < 30 steps | +1.0 |
| 2 | Throughput | > 20 cars/episode | +1.0 |
| 3 | No starvation | max wait ≤ 90 steps | +0.5 |
| 4 | Queue balance | std dev of final queues < 3 | +0.5 |
| 5 | Phase efficiency | > 60% of green steps clear cars | +0.5 |

**Max programmatic score: 3.5 pts**

Plus up to **+1.4 pts** from LLM qualitative scoring:
- Policy efficiency: 0.0 – 0.8
- Directional fairness: 0.0 – 0.6

**Max total: 4.9 pts**

---

## 🛠️ Installation

### Prerequisites
- Python 3.10 or later
- pip

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/yourname/traffic-rl.git
cd traffic-rl

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set LLM API key for qualitative scoring
#    Use ONE of:
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
#    If neither is set, a rule-based heuristic is used automatically.
```

---

## 🚀 Usage

### Run the full simulation (train + evaluate + compare)

```bash
python simulate.py
```

### Custom training length

```bash
python simulate.py --train 500 --eval 30
```

### Skip training, load a saved Q-table

```bash
python simulate.py --eval-only
```

### Evaluate only the greedy baseline

```bash
python simulate.py --policy greedy
```

### Disable LLM scoring (runs fully offline)

```bash
python simulate.py --no-llm
```

### All CLI options

```
--train INT      Training episodes (default: 300)
--eval  INT      Evaluation episodes (default: 20)
--eval-only      Skip training, load q_table.json
--no-llm         Disable LLM/API scoring (uses heuristic)
--policy         'both' | 'rl' | 'greedy'  (default: both)
--seed  INT      Random seed (default: 99)
--verbose        Show extra training detail
```

### Example output

```
███████████████████████████████████████████████████████
  TrafficRL — Smart Traffic Light Control
  Mini RL Environment · Hackathon Round-1
███████████████████████████████████████████████████████

======================================================
  TRAINING — 300 episodes
======================================================
  Ep   50/300  avg_reward(last50)=-12.45  ε=0.778  states=48
  Ep  100/300  avg_reward(last50)= -8.23  ε=0.606  states=91
  Ep  150/300  avg_reward(last50)= -5.11  ε=0.472  states=118
  Ep  200/300  avg_reward(last50)= -3.44  ε=0.368  states=134
  Ep  250/300  avg_reward(last50)= -2.17  ε=0.286  states=141
  Ep  300/300  avg_reward(last50)= -1.82  ε=0.223  states=147

  Training complete. Final ε=0.223

======================================================
  EVALUATION — QLearningAgent  (20 episodes)
======================================================
  Ep  1  reward= +24.3  cleared= 28  avgWait=14.2s  grade=PASS      score=4.2
  Ep  2  reward= +31.7  cleared= 34  avgWait=11.8s  grade=PASS      score=4.5
  ...
  ── QLearningAgent Aggregate ──────────────────────
  Avg reward     : +27.40
  Avg cleared    : 30.1 cars/episode
  Avg prog score : 3.10 / 3.5
  Avg LLM score  : 1.12 / 1.4
  Pass rate      : 85%

======================================================
  HEAD-TO-HEAD COMPARISON
======================================================
  Agent                  AvgReward  Cleared  ProgScore    LLM  PassRate
  ──────────────────────────────────────────────────────────────
  QLearningAgent           +27.40     30.1       3.10   1.12       85%
  GreedyBaseline           +19.20     24.7       2.60   0.84       60%
  ──────────────────────────────────────────────────────────────

  🏆 Winner: QLearningAgent (avg reward +27.40)
```

---

## 🌐 Interactive Browser Demo

No installation required — just open the file in any modern browser:

```bash
open demo/traffic-rl.html
# or on Windows:
start demo/traffic-rl.html
```

### Demo Features
- **Animated intersection** rendered on HTML5 Canvas
- **Correct lane geometry** — cars drive on the correct side per direction
- **Real-time traffic lights** with proper N/S/E/W pole placement
- **RL Policy toggle** — compare Q-Learning vs Fixed Timer live
- **Step-by-step mode** — advance one step at a time
- **Live reward log** and episode grader

---

## 🐳 Docker

### Build

```bash
docker build -t traffic-rl .
```

### Run (offline, no LLM key needed)

```bash
docker run --rm traffic-rl
```

### Run with OpenAI scoring

```bash
docker run --rm -e OPENAI_API_KEY=sk-... traffic-rl
```

### Run with Anthropic scoring

```bash
docker run --rm -e ANTHROPIC_API_KEY=sk-ant-... traffic-rl
```

### Custom flags inside Docker

```bash
docker run --rm traffic-rl python simulate.py --train 500 --eval 30 --no-llm
```

### Save Q-table from container to host

```bash
docker run --rm -v "$(pwd)":/output traffic-rl \
  bash -c "python simulate.py && cp q_table.json /output/"
```

---

## 🗂️ Module Reference

### `environment.py`
- `TrafficEnv` — main env class with `reset()`, `step(action)`, `lights()`
- `IntersectionState` — dataclass holding queues, wait times, phase, step
- `state_to_bucket()` — discretises queue into 4-level buckets for Q-table

### `reward.py`
- `compute_reward(state, cars_cleared)` → `(float, dict)`
- `reward_summary(rewards, infos)` → aggregated episode stats dict

### `agent.py`
- `QLearningAgent` — tabular Q-learning, `select_action()`, `update()`, `save()`, `load()`
- `GreedyAgent` — deterministic baseline, serves highest combined queue

### `grader.py`
- `grade_episode(infos, rewards)` → report dict with pass/fail per check
- `print_report(report, agent_name)` — pretty terminal output

### `llm_scorer.py`
- `score_episode(summary)` → `{policy_efficiency, directional_fairness, llm_total, ...}`
- Auto-selects OpenAI → Anthropic → heuristic fallback
- `print_llm_report(result)` — formatted score output

### `simulate.py`
- `train(agent, n_episodes)` — runs training loop, returns reward history
- `evaluate(agent, n_episodes, use_llm)` — evaluation loop, returns aggregate dict
- `print_comparison(results)` — head-to-head table

---

## 🔮 Future Improvements

**Short term**
- Deep Q-Network (DQN) to handle continuous state without bucketing
- Multi-intersection grid (2×2, 3×3) with coordinated green waves
- Emergency vehicle priority with dedicated pre-emption phase

**Medium term**
- Real traffic data ingestion via OpenStreetMap + SUMO simulator
- Pedestrian crossing phases integrated into the MDP
- Weather-aware timing (rain increases required inter-vehicle gaps)

**Long term**
- Federated learning across a city's entire signal network
- V2I (vehicle-to-infrastructure) communication with autonomous vehicles
- Carbon optimisation — minimise idling emissions as secondary reward

---

## 📄 License

MIT — free to use, modify, and distribute.

---

Built with ❤️ for Meta PyTorch OpenEnv Hackathon 2026 · Scaler School of Technology