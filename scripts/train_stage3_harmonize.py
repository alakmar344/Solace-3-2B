#!/usr/bin/env python3
"""
Stage 3: Joint Long-Context (1536 tokens) & Emotion Calibration Harmonization
for Solace-3-2B (43L MiniCPM5-2B), followed by clean bfloat16 merge & tensor verification.
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import random
import time

import peft.import_utils as piu
piu.is_torchao_available = lambda: False

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from prompts import ASST_RE


def encode_sft(msgs: list[dict], tok, max_len: int):
    text = tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    enc = tok(
        text,
        return_offsets_mapping=True,
        truncation=True,
        max_length=max_len,
        add_special_tokens=False,
    )
    ids = enc["input_ids"]
    offs = enc["offset_mapping"]
    spans = [m.span(1) for m in ASST_RE.finditer(text)]
    labels = [-100] * len(ids)
    for idx, (a, b) in enumerate(offs):
        if any(a >= s and b <= e and b > a for s, e in spans):
            labels[idx] = ids[idx]
    if sum(1 for x in labels[1:] if x != -100) < 2:
        return None
    return ids, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-dir", default="/content/solace3/stage2_dpo")
    ap.add_argument("--train-json", default="/content/solace3/data/stage3_train.json")
    ap.add_argument("--out-dir", default="/content/solace3/solace_3_2b_final")
    ap.add_argument("--max-len", type=int, default=1536)
    ap.add_argument("--lr-layer42", type=float, default=4.0e-5)
    ap.add_argument("--lr-lora", type=float, default=1.5e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.s2_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    raw = json.load(open(args.train_json, encoding="utf-8"))
    train_data = [x for x in (encode_sft(m, tok, args.max_len) for m in raw) if x is not None]
    random.shuffle(train_data)
    print(f"[S3] Long-context harmonization samples={len(train_data)} max_len={args.max_len}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.s2_dir, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_modules = [
        f"model.layers.{i}.{proj}"
        for i in range(42)
        for proj in (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        )
    ]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg, autocast_adapter_dtype=False)

    l42_params, lora_params = [], []
    for n, p in model.named_parameters():
        if "model.layers.42." in n or "model.norm." in n:
            p.data = p.data.float()
            p.requires_grad = True
            l42_params.append(p)
        elif p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            lora_params.append(p)

    opt_steps = max(1, (len(train_data) + args.grad_accum - 1) // args.grad_accum)
    opt = torch.optim.AdamW(
        [
            {"params": l42_params, "lr": args.lr_layer42},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=0.01,
        fused=True,
    )
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(4, int(0.08 * opt_steps)), num_training_steps=opt_steps)
    scaler = torch.amp.GradScaler("cuda")
    lm_head = model.get_base_model().lm_head

    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    sum_loss = 0.0
    cnt = 0

    for i, (ids, labels) in enumerate(train_data):
        inp = torch.tensor([ids], dtype=torch.long, device=model.device)
        lbl = torch.tensor(labels[1:], dtype=torch.long, device=model.device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.get_base_model().model(input_ids=inp, use_cache=False)
            h = out.last_hidden_state[0, :-1, :]
        mask = lbl != -100
        h_v, y_v = h[mask], lbl[mask]
        n_tok = y_v.numel()
        if n_tok > 0:
            h_leaf = h_v.detach().float().requires_grad_(True)
            ex_loss = 0.0
            for s in range(0, n_tok, 128):
                e = min(s + 128, n_tok)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = lm_head(h_leaf[s:e].half()).float()
                    loss = F.cross_entropy(logits, y_v[s:e], reduction="sum") / (n_tok * args.grad_accum)
                scaler.scale(loss).backward()
                ex_loss += loss.item() * args.grad_accum
            h_v.backward(h_leaf.grad.to(h_v.dtype))
            sum_loss += ex_loss
            cnt += 1

        is_step = ((i + 1) % args.grad_accum == 0) or (i + 1 == len(train_data))
        if is_step:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(l42_params + lora_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)

        if (i + 1) % 50 == 0 or (i + 1 == len(train_data)):
            vram = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[S3] ex={i+1}/{len(train_data)} loss={sum_loss/max(1,cnt):.4f} "
                f"vram={vram:.2f}GB elapsed={(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    print("[S3] Merging LoRA + layer42 cleanly into bfloat16...", flush=True)
    del opt, sched, scaler, l42_params, lora_params
    gc.collect()
    torch.cuda.empty_cache()
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.config.use_cache = True
    assert merged.config.num_hidden_layers == 43
    assert len(merged.state_dict()) == 390, f"Expected 390 tensors, got {len(merged.state_dict())}"
    merged.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="3GB")
    tok.save_pretrained(args.out_dir)
    print(f"[S3] Saved final 43-layer Solace-3-2B -> {args.out_dir} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
