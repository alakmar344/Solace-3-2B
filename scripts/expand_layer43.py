#!/usr/bin/env python3
"""
Exact Residual-Identity Block Expansion (42 -> 43 layers) for openbmb/MiniCPM5-2B.

- Clones model.layers.41 -> model.layers.42 for warm top-layer feature extraction.
- Zero-initializes model.layers.42.self_attn.o_proj.weight and model.layers.42.mlp.down_proj.weight
  so layer 43 evaluates the exact identity mapping f_42(h) = h at step 0.
- Saves sharded safetensors (390 tensors) with low peak CPU RAM (<8 GB) and optionally
  verifies logit equivalence against the unmodified 42-layer model.
"""

import argparse
import gc
import glob
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def load_all_tensors(src_dir: str) -> dict[str, torch.Tensor]:
    idx_path = os.path.join(src_dir, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(src_dir, "*.safetensors")))
    sd: dict[str, torch.Tensor] = {}
    for sfile in shard_files:
        sd.update(load_file(os.path.join(src_dir, sfile), device="cpu"))
    return sd


def expand_42_to_43(src_dir: str, dst_dir: str, verify_logits: bool = False) -> None:
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src_dir):
        p = os.path.join(src_dir, fn)
        if os.path.isfile(p) and not fn.endswith(".safetensors") and fn != "model.safetensors.index.json":
            shutil.copy2(p, os.path.join(dst_dir, fn))

    with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    assert cfg.get("num_hidden_layers") == 42, f"Expected 42 base layers, got {cfg.get('num_hidden_layers')}"
    cfg["num_hidden_layers"] = 43
    with open(os.path.join(dst_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    sd = load_all_tensors(src_dir)
    base_count = len(sd)
    layer41_keys = [k for k in sd if k.startswith("model.layers.41.")]
    assert len(layer41_keys) == 9, f"Expected 9 tensors per Llama layer, got {len(layer41_keys)}"

    added_params = 0
    for k in layer41_keys:
        new_k = k.replace("model.layers.41.", "model.layers.42.")
        if k.endswith("self_attn.o_proj.weight") or k.endswith("mlp.down_proj.weight"):
            sd[new_k] = torch.zeros_like(sd[k])
        else:
            sd[new_k] = sd[k].clone()
        added_params += sd[new_k].numel()

    assert len(sd) == 390, f"Expected 390 tensors after expansion, got {len(sd)}"
    print(f"[expand] {base_count} -> {len(sd)} tensors (+{added_params:,} params in model.layers.42)")

    keys = list(sd.keys())
    mid = len(keys) // 2
    shards = [
        ("model-00001-of-00002.safetensors", keys[:mid]),
        ("model-00002-of-00002.safetensors", keys[mid:]),
    ]
    weight_map = {}
    total_size = 0
    for sname, skeys in shards:
        sub = {k: sd[k] for k in skeys}
        for k, v in sub.items():
            weight_map[k] = sname
            total_size += v.numel() * v.element_size()
        save_file(sub, os.path.join(dst_dir, sname), metadata={"format": "pt"})
        del sub
        gc.collect()

    with open(os.path.join(dst_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, f, indent=2)
    del sd
    gc.collect()
    print(f"[expand] Saved 43-layer model to {dst_dir}")

    if verify_logits:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(dst_dir)
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": "Hello, who are you?"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tok(prompt, return_tensors="pt")
        m42 = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
        m42.eval()
        with torch.no_grad():
            l42 = m42(input_ids=inp["input_ids"].to(m42.device)).logits.float().cpu()
        del m42
        gc.collect()
        torch.cuda.empty_cache()

        m43 = AutoModelForCausalLM.from_pretrained(dst_dir, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
        m43.eval()
        with torch.no_grad():
            l43 = m43(input_ids=inp["input_ids"].to(m43.device)).logits.float().cpu()
        del m43
        gc.collect()
        torch.cuda.empty_cache()
        max_diff = (l42 - l43).abs().max().item()
        print(f"[expand] Identity check max_abs_logit_diff = {max_diff:.8f}")
        assert max_diff < 1e-4, f"Identity check failed: {max_diff}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/content/solace3/base_42l")
    ap.add_argument("--dst", default="/content/solace3/expanded_43l")
    ap.add_argument("--verify-logits", action="store_true")
    args = ap.parse_args()
    expand_42_to_43(args.src, args.dst, verify_logits=args.verify_logits)


if __name__ == "__main__":
    main()
