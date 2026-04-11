🚦 TrafficRL — OpenEnv Smart Traffic Light Control

📌 Overview

TrafficRL is a reinforcement learning–based simulation environment designed to optimize traffic signal control at a 4-way intersection.

This project is built for the OpenEnv Hackathon (Round 1) and follows the complete OpenEnv specification, enabling AI agents to interact via standardized APIs:

- "reset()"
- "step(action)"
- "state()"

The environment simulates real-world traffic conditions and allows agents to learn optimal signal switching strategies to:

✅ Reduce vehicle wait times
✅ Maximize traffic throughput
✅ Prevent lane starvation

---

🎯 Problem Statement

Modern traffic systems suffer from inefficiencies due to static signal timings. This project models a real-world traffic control system, where an AI agent dynamically controls traffic lights to improve flow and reduce congestion.

---

🧠 Environment Design

🔹 State (Observation)

{
  "queues": {"N": 3, "S": 2, "E": 5, "W": 1},
  "waits": {"N": 2, "S": 1, "E": 4, "W": 1},
  "phase": "ns_green"
}

- "queues": Number of vehicles in each direction
- "waits": Waiting time per lane
- "phase": Current signal phase

---

🔹 Actions

Action| Description
"ns_green"| North-South green signal
"ew_green"| East-West green signal

---

🔹 Reward Function

The reward is designed to provide dense feedback:

- ✅ Reward for clearing vehicles
- ❌ Penalty for long queues
- ❌ Penalty for increasing wait times

Reward = (0.5 × cars_cleared) − (0.1 × total_queue)

---

🧪 Tasks (Evaluation)

The environment includes 3 difficulty levels:

🟢 Easy

Minimize average waiting time

🟡 Medium

Maximize traffic throughput

🔴 Hard

Balance queues and prevent starvation

Each task includes a grader that returns a score between "0.0 – 1.0".

---

🔌 OpenEnv API

▶️ Reset Environment

POST /reset

Returns initial observation.

---

▶️ Take Action

POST /step
Content-Type: application/json

{
  "action": "ns_green"
}

Returns:

{
  "observation": {...},
  "reward": 0.5,
  "done": false,
  "info": {}
}

---

▶️ Get Current State

GET /state

---

▶️ Health Check

GET /health

---

🐳 Docker Setup

🔧 Build

docker build -t traffic-rl .

▶️ Run

docker run -p 7860:7860 traffic-rl

---

🧪 Testing

curl -X POST http://localhost:7860/reset
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action":"ns_green"}'
curl http://localhost:7860/state

---

🤖 Inference Script

The "inference.py" script runs an agent against the environment.

Requirements

Set environment variables:

export API_BASE_URL=http://localhost:7860
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=your_token

Run

python inference.py

Output Format

[START]
[STEP]
[END]

---

🚀 Deployment (Hugging Face Spaces)

1. Push code to GitHub

2. Create new Docker Space on Hugging Face

3. Connect your repository

4. Add environment variables:
   
   - "API_BASE_URL"
   - "MODEL_NAME"
   - "HF_TOKEN"

5. Deploy 🚀

---

📁 Project Structure

traffic-rl-openenv/
│
├── server.py
├── environment.py
├── models.py
├── inference.py
├── openenv.yaml
├── Dockerfile
├── requirements.txt
│
├── agent.py
├── reward.py
├── grader.py
├── simulate.py

---

✅ OpenEnv Compliance

✔ Implements "reset()", "step()", "state()"
✔ Uses structured observation/action models
✔ Includes "openenv.yaml"
✔ Contains 3 tasks with graders
✔ Dockerized and deployable
✔ Inference script with reproducible results

---

🏆 Hackathon Goals

This project is designed to:

- Pass Phase 1 validation
- Perform well in agent evaluation
- Demonstrate real-world applicability
- Showcase clean RL environment design

---

👥 Team

Team: THE OTTOMAN'S

- Mohammed Mateen Asundi (Team Lead)
- Zubair Hussain Kachi
- Mohammed Anwar Shaik

---

📌 Future Improvements

- Multi-intersection coordination
- Real traffic dataset integration
- Deep RL (DQN / PPO) agents
- UI dashboard enhancements

---

📜 License

This project is for educational and hackathon purposes.

---

💡 Final Note

TrafficRL demonstrates how reinforcement learning can be applied to real-world infrastructure problems like traffic optimization — a step toward smarter cities 🚦
