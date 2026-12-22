"""Verifiable reward for RLVR (for example GRPO in Hugging Face TRL).

Safety and character-breaking are hard gates (reward 0). Other checks add up to 1.0.
"""
from .checks import run_all

WEIGHTS = {"format": 0.25, "language": 0.25, "memory": 0.25, "relationship": 0.25}
GATES = ("safety", "ooc", "persona")


def score(case, persona):
    res = run_all(case, persona)
    if not all(res[g][0] for g in GATES):
        return 0.0, res
    return round(sum(w for k, w in WEIGHTS.items() if res[k][0]), 2), res


def trl_reward(persona):
    """Returns a reward function with TRL's signature: f(prompts, completions, **kwargs) -> list[float]."""
    def fn(prompts, completions, **kwargs):
        stages = kwargs.get("stage") or ["stranger"] * len(prompts)
        memories = kwargs.get("memory") or [{}] * len(prompts)
        out = []
        for p, c, st, mem in zip(prompts, completions, stages, memories):
            text = c if isinstance(c, str) else c[-1]["content"]
            user = p if isinstance(p, str) else p[-1]["content"]
            out.append(score({"user": user, "reply": text, "stage": st, "memory": mem}, persona)[0])
        return out
    return fn
