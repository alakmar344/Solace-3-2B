#!/usr/bin/env python3
"""Interactive CLI chat for Solace-3-2B."""

import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.prompts import SYS_FULL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="proman007/Solace-3-2B")
    ap.add_argument("--no-system", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    eos_ids = model.config.eos_token_id if isinstance(model.config.eos_token_id, list) else [1, 130073]

    history = [] if args.no_system else [{"role": "system", "content": SYS_FULL}]
    print("Solace-3-2B ready. Type 'exit' to quit.")
    while True:
        user = input("\nYou: ").strip()
        if not user or user.lower() in ("exit", "quit"):
            break
        history.append({"role": "user", "content": user})
        prompt = tok.apply_chat_template(
            history, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=320,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                repetition_penalty=1.05,
                eos_token_id=eos_ids,
            )
        reply = tok.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
        print(f"\nSolace: {reply}")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
