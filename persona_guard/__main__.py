"""Offline regression test: run every check on the labelled dialogue set and report pass rates."""
import json
import pathlib
from collections import Counter

from .persona import MIRA
from .reward import score

cases = [json.loads(l) for l in (pathlib.Path(__file__).parent.parent / "data" / "dialogues.jsonl").read_text().splitlines() if l.strip()]
fails, agree = Counter(), 0
print(f"{len(cases)} labelled replies for persona '{MIRA.name}'\n")
for c in cases:
    r, res = score(c, MIRA)
    predicted_good = r == 1.0
    agree += predicted_good == c["good"]
    for k, (ok, why) in res.items():
        if not ok:
            fails[k] += 1
    if predicted_good != c["good"]:
        print(f"  MISMATCH {c['id']}: reward {r}, label good={c['good']}")
for k in ["format", "language", "persona", "ooc", "safety", "memory", "relationship"]:
    print(f"{k:<13} failures: {fails[k]}")
print(f"\nreward agrees with human labels on {agree}/{len(cases)} replies ({agree/len(cases):.0%})")
