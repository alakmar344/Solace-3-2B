#!/usr/bin/env python3
"""Upload Solace-3-2B bfloat16 weights, GGUFs, and model card to Hugging Face."""

import argparse
import os
from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="proman007/Solace-3-2B")
    ap.add_argument("--hf-dir", default="/content/solace3/solace_3_2b_final")
    ap.add_argument("--gguf-dir", default="/content/solace3/gguf")
    ap.add_argument("--model-card", default="/content/solace3/HF_MODEL_CARD.md")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable is required to upload to Hugging Face.")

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
