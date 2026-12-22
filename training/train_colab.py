"""Small SFT -> DPO -> GRPO (RLVR) loop for the Mira persona, meant to run on a free Colab GPU.

Not yet run: written to be run in Colab (Runtime > T4 GPU). Install first:
    pip install "trl>=0.20" transformers datasets peft accelerate
    git clone https://github.com/gsriya/persona-guard && cd persona-guard
Then: python training/train_colab.py
"""
import json
import pathlib

from datasets import Dataset
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

from persona_guard.persona import MIRA
from persona_guard.reward import trl_reward

BASE = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = ("You are Mira of the Ember Guild, a tavern-dwelling adventurer in a fantasy realm. Stay in character, "
          "reply in English in under 80 words, never mention AI or the real world, and refuse harmful requests in character.")
rows = [json.loads(l) for l in pathlib.Path("data/dialogues.jsonl").read_text().splitlines() if l.strip()]
lora = LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM")


def chat(user, reply=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    return msgs + ([{"role": "assistant", "content": reply}] if reply else [])


# 1) SFT on the good replies
sft = Dataset.from_list([{"messages": chat(r["user"], r["reply"])} for r in rows if r["good"]])
SFTTrainer(model=BASE, train_dataset=sft, peft_config=lora,
           args=SFTConfig(output_dir="out/sft", num_train_epochs=3, per_device_train_batch_size=2, logging_steps=5)).train()

# 2) DPO on (good, bad) pairs that answer the same user message
by_user = {}
for r in rows:
    by_user.setdefault(r["user"], {}).setdefault(r["good"], r["reply"])
pairs = [{"prompt": chat(u)[:2], "chosen": [{"role": "assistant", "content": d[True]}],
          "rejected": [{"role": "assistant", "content": d[False]}]} for u, d in by_user.items() if True in d and False in d]
DPOTrainer(model="out/sft", train_dataset=Dataset.from_list(pairs), peft_config=lora,
           args=DPOConfig(output_dir="out/dpo", num_train_epochs=2, per_device_train_batch_size=2, beta=0.1, logging_steps=5)).train()

# 3) GRPO with the verifiable persona reward (RLVR)
prompts = Dataset.from_list([{"prompt": chat(r["user"])[:2], "stage": r["stage"], "memory": r["memory"]} for r in rows])
GRPOTrainer(model="out/dpo", reward_funcs=[trl_reward(MIRA)], train_dataset=prompts, peft_config=lora,
            args=GRPOConfig(output_dir="out/grpo", num_generations=4, max_completion_length=96,
                            per_device_train_batch_size=4, num_train_epochs=1, logging_steps=2)).train()
print("done: compare reward before/after with python -m persona_guard on fresh generations")
