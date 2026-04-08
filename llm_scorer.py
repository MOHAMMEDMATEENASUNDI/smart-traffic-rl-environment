"""
llm_scorer.py — TrafficRL LLM Episode Scorer
==============================================
Sends a structured episode summary to an LLM (OpenAI or Anthropic)
and receives qualitative scores for:
  • Policy efficiency   (0.0 – 0.8)
  • Directional fairness(0.0 – 0.6)

Usage
-----
Set ONE of the following environment variables before running:
  export OPENAI_API_KEY=sk-...
  export ANTHROPIC_API_KEY=sk-ant-...

If neither key is set, the scorer falls back to a rule-based
heuristic so the rest of the pipeline still works without an API key.

OpenAI model used   : gpt-4o-mini  (cheap, fast, capable)
Anthropic model used: claude-haiku-4-5-20251001 (fast and affordable)
"""

import os
import json
import re
from typing import Dict, Optional


# ── Score Maximums ─────────────────────────────────────────────────────────
MAX_EFFICIENCY_SCORE = 0.8
MAX_FAIRNESS_SCORE   = 0.6
MAX_LLM_SCORE        = MAX_EFFICIENCY_SCORE + MAX_FAIRNESS_SCORE


# ── Prompt Builder ─────────────────────────────────────────────────────────

def _build_prompt(summary: Dict) -> str:
    """Build a compact, structured prompt for the LLM scorer."""
    return f"""You are evaluating a reinforcement learning agent controlling a 4-way traffic intersection.

Episode Summary:
- Total steps         : {summary.get('steps', 60)}
- Cars cleared        : {summary.get('total_cleared', 0)}
- Average wait time   : {summary.get('avg_wait', 0):.1f} steps
- Max wait time       : {summary.get('max_wait', 0)} steps
- Total reward        : {summary.get('total_reward', 0):.2f}
- Queue std dev       : {summary.get('queue_std', 0):.2f} (0 = perfect balance)
- Phase efficiency    : {summary.get('phase_efficiency', 0):.1%}
- Starvation events   : {summary.get('starvation_events', 0)}
- Policy used         : {summary.get('policy', 'QLearning')}

Score the agent on exactly two dimensions. Respond ONLY with valid JSON, no extra text:

{{
  "policy_efficiency": <float 0.0 to 0.8>,
  "directional_fairness": <float 0.0 to 0.6>,
  "efficiency_reason": "<one sentence>",
  "fairness_reason": "<one sentence>"
}}

Scoring guide:
- policy_efficiency   : 0.8 = agent consistently served the busiest queue optimally;
                        0.0 = agent made random or counterproductive choices.
- directional_fairness: 0.6 = all 4 directions were served within reasonable time;
                        0.0 = one or more directions were severely neglected.
"""


# ── Backend: OpenAI ────────────────────────────────────────────────────────

def _score_with_openai(prompt: str) -> Optional[Dict]:
    try:
        import openai
        client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        response = client.chat.completions.create(
            model    = "gpt-4o-mini",
            messages = [{"role": "user", "content": prompt}],
            max_tokens     = 200,
            temperature    = 0.2,
            response_format= {"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print(f"[LLMScorer] OpenAI error: {e}")
        return None


# ── Backend: Anthropic ─────────────────────────────────────────────────────

def _score_with_anthropic(prompt: str) -> Optional[Dict]:
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        message = client.messages.create(
            model      = "claude-haiku-4-5-20251001",
            max_tokens = 300,
            messages   = [{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text
        # Extract JSON from response (model may add backticks)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        return None
    except Exception as e:
        print(f"[LLMScorer] Anthropic error: {e}")
        return None


# ── Fallback: Rule-based Heuristic ─────────────────────────────────────────

def _score_heuristic(summary: Dict) -> Dict:
    """
    Rule-based heuristic when no API key is available.
    Produces deterministic scores based on the episode statistics.
    """
    cleared     = summary.get("total_cleared", 0)
    avg_wait    = summary.get("avg_wait", 999)
    max_wait    = summary.get("max_wait", 999)
    starvation  = summary.get("starvation_events", 0)
    queue_std   = summary.get("queue_std", 999)
    phase_eff   = summary.get("phase_efficiency", 0)

    # Efficiency: based on throughput and phase efficiency
    eff_score = 0.0
    if cleared >= 30:   eff_score += 0.4
    elif cleared >= 20: eff_score += 0.25
    elif cleared >= 10: eff_score += 0.1
    if phase_eff >= 0.7: eff_score += 0.2
    elif phase_eff >= 0.5: eff_score += 0.1
    if avg_wait <= 20:  eff_score += 0.2
    elif avg_wait <= 30:eff_score += 0.1
    eff_score = min(eff_score, MAX_EFFICIENCY_SCORE)

    # Fairness: based on starvation and queue balance
    fair_score = MAX_FAIRNESS_SCORE
    fair_score -= starvation * 0.15
    if max_wait > 90:   fair_score -= 0.2
    if queue_std > 4:   fair_score -= 0.15
    fair_score = max(0.0, min(fair_score, MAX_FAIRNESS_SCORE))

    return {
        "policy_efficiency":    round(eff_score,  3),
        "directional_fairness": round(fair_score, 3),
        "efficiency_reason":    f"Heuristic: cleared={cleared}, phase_eff={phase_eff:.0%}",
        "fairness_reason":      f"Heuristic: starvation={starvation}, max_wait={max_wait}",
        "source":               "heuristic",
    }


# ── Public API ─────────────────────────────────────────────────────────────

def score_episode(summary: Dict) -> Dict:
    """
    Score an episode using the best available backend.

    Parameters
    ----------
    summary : dict — episode summary stats (from grader.grade_episode output)

    Returns
    -------
    dict with keys:
        policy_efficiency    : float 0.0–0.8
        directional_fairness : float 0.0–0.6
        llm_total            : float (sum of above)
        efficiency_reason    : str
        fairness_reason      : str
        source               : str  ("openai" | "anthropic" | "heuristic")
    """
    prompt = _build_prompt(summary)
    result = None
    source = "heuristic"

    if os.environ.get("OPENAI_API_KEY"):
        result = _score_with_openai(prompt)
        source = "openai"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        result = _score_with_anthropic(prompt)
        source = "anthropic"

    if result is None:
        result = _score_heuristic(summary)
        source = "heuristic"

    # Clamp scores to valid range
    eff   = float(max(0.0, min(result.get("policy_efficiency",    0.0), MAX_EFFICIENCY_SCORE)))
    fair  = float(max(0.0, min(result.get("directional_fairness", 0.0), MAX_FAIRNESS_SCORE)))
    total = round(eff + fair, 3)

    return {
        "policy_efficiency":    round(eff,  3),
        "directional_fairness": round(fair, 3),
        "llm_total":            total,
        "efficiency_reason":    result.get("efficiency_reason", ""),
        "fairness_reason":      result.get("fairness_reason", ""),
        "source":               source,
    }


def print_llm_report(llm_result: Dict) -> None:
    """Pretty-print LLM scoring result."""
    src = llm_result.get("source", "?").upper()
    print(f"\n  ── LLM Scoring [{src}] ──────────────────────────────────")
    print(f"  Policy efficiency    : {llm_result['policy_efficiency']:.2f} / {MAX_EFFICIENCY_SCORE}")
    print(f"     → {llm_result['efficiency_reason']}")
    print(f"  Directional fairness : {llm_result['directional_fairness']:.2f} / {MAX_FAIRNESS_SCORE}")
    print(f"     → {llm_result['fairness_reason']}")
    print(f"  LLM Total            : {llm_result['llm_total']:.2f} / {MAX_LLM_SCORE}")
    print(f"  ─────────────────────────────────────────────────────────\n")