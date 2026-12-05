#!/usr/bin/env python3
"""Upload Solace-3-2B bfloat16 weights, GGUFs, and verified model card to Hugging Face."""

import argparse
import json
import os
from huggingface_hub import HfApi


def build_model_card(eval_json_path: str, gguf_dir: str, out_path: str) -> str | None:
    if not os.path.exists(eval_json_path):
        return None
    ev = json.load(open(eval_json_path, encoding="utf-8"))
    ident = ev.get("identity_matrix", {})
    s40 = ev.get("suite_40", {})
    eq = ev.get("eq_bench_v2_1", {})
    ppls = ev.get("solace3_ppls", {})
    gsm = ev.get("solace3_gsm8k", {})
    base = ev.get("base_minicpm5_2b", {})
    base_ppls = base.get("ppls", {})
    base_eq = base.get("eq_bench_v2_1", {})
    base_gsm = base.get("gsm8k", {})

    gguf_rows = []
    if os.path.exists(gguf_dir):
        for fn in sorted(os.listdir(gguf_dir)):
            if fn.endswith(".gguf"):
                sz = os.path.getsize(os.path.join(gguf_dir, fn)) / 1e9
                gguf_rows.append(f"| `{fn}` | GGUF (`llama.cpp b12292`) | `{sz:.2f} GB` |")
    gguf_table = "\n".join(gguf_rows) if gguf_rows else "| — | — | — |"

    card = f"""---
language:
- en
license: apache-2.0
base_model: openbmb/MiniCPM5-2B
library_name: transformers
tags:
- conversational
- empathy
- emotional-support
- llama
- minicpm5
- lora
- dpo
- gguf
- pocketpal
- solace
---

# Solace-3-2B

**Solace-3-2B** (`proman007/Solace-3-2B`) is an empathetic, human-centered conversational AI companion created by **Alakmar Teenwala** on **`openbmb/MiniCPM5-2B`** (`Apache-2.0`) using **Deep Layer-43 Residual-Identity Expansion** (`42 -> 43` layers, `390` canonical `LlamaForCausalLM` tensors, `~2.56B` parameters) and a **full streamed anti-forgetting training pipeline**.

Training, evaluation, and GGUF export scripts live in [`alakmar344/Solace-3-2B`](https://github.com/alakmar344/Solace-3-2B).

## Available Artifacts

| Artifact | Format | Size |
| :--- | :--- | :---: |
| `model-*.safetensors` | Safetensors (`bfloat16`, `43L` `LlamaForCausalLM`) | `~5.12 GB` |
{gguf_table}

## Verified Evaluation Results

- **Identity Matrix (Full / Short / Empty System Prompt):** `{ident.get('passed', '?')}/{ident.get('total', '?')}`
- **40-Case Behavioral Stress Suite:** `{s40.get('passed', '?')}/{s40.get('total', '?')}` (mean warmth words: `{s40.get('mean_warmth_words', '?')}`, categories: `{s40.get('by_category', {})}`)
- **EQ-Bench v2.1 (`171` items):** `{eq.get('score', '?')}` (`{eq.get('parseable', '?')}/{eq.get('total', '?')}` parseable, `{eq.get('parse_rate_pct', '?')}%`) vs. Base `MiniCPM5-2B`: `{base_eq.get('score', '?')}` (`{base_eq.get('parse_rate_pct', '?')}%`)
- **Held-Out Perplexity & Reasoning Retention vs. Base `openbmb/MiniCPM5-2B`:**
  - `MentalChat16K` (`Interview_Data_6K.csv`, `10%` held-out) PPL: `{ppls.get('mentalchat_10pct_ppl', {}).get('ppl', '?')}` (Base: `{base_ppls.get('mentalchat_10pct_ppl', {}).get('ppl', '?')}`)
  - `Estwld/empathetic_dialogues_llm` (`test`) PPL: `{ppls.get('ed_test_ppl', {}).get('ppl', '?')}` (Base: `{base_ppls.get('ed_test_ppl', {}).get('ppl', '?')}`)
  - `HuggingFaceTB/smoltalk` (`Apache-2.0` `test`) PPL: `{ppls.get('smoltalk_test_ppl', {}).get('ppl', '?')}` (Base: `{base_ppls.get('smoltalk_test_ppl', {}).get('ppl', '?')}`)
  - `openai/gsm8k` deterministic slice: `{gsm.get('correct', '?')}/{gsm.get('total', '?')}` (`{gsm.get('acc_pct', '?')}%`) vs. Base: `{base_gsm.get('correct', '?')}/{base_gsm.get('total', '?')}` (`{base_gsm.get('acc_pct', '?')}%`)
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(card)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="proman007/Solace-3-2B")
    ap.add_argument("--hf-dir", default="/content/solace3/solace_3_2b_final")
    ap.add_argument("--gguf-dir", default="/content/solace3/gguf")
    ap.add_argument("--eval-json", default="/content/solace3/eval_results.json")
    ap.add_argument("--model-card", default="/content/solace3/HF_MODEL_CARD.md")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload to Hugging Face.")

    build_model_card(args.eval_json, args.gguf_dir, args.model_card)

    api = HfApi(token=token)
    api.create_repo(args.repo_id, exist_ok=True)

    print(f"[HF] Uploading bfloat16 safetensors from {args.hf_dir} -> {args.repo_id}...")
    api.upload_folder(
        folder_path=args.hf_dir,
        repo_id=args.repo_id,
        commit_message="Upload Solace-3-2B (43L LlamaForCausalLM, bfloat16)",
    )

    if os.path.exists(args.gguf_dir):
        for fn in sorted(os.listdir(args.gguf_dir)):
            if fn.endswith(".gguf"):
                p = os.path.join(args.gguf_dir, fn)
                print(f"[HF] Uploading {fn} ({os.path.getsize(p)/1e9:.2f} GB)...")
                api.upload_file(
                    path_or_fileobj=p,
                    path_in_repo=fn,
                    repo_id=args.repo_id,
                    commit_message=f"Upload {fn} (llama.cpp b12292)",
                )

    if os.path.exists(args.model_card):
        api.upload_file(
            path_or_fileobj=args.model_card,
            path_in_repo="README.md",
            repo_id=args.repo_id,
            commit_message="Add Solace-3-2B model card with verified benchmarks",
        )
    print(f"[HF] Upload complete: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
