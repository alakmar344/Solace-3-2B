#!/usr/bin/env python3
"""
Stage 2: Contrastive DPO + General NLL Regularization (beta=0.10, nll_coef=0.15)
for Solace-3-2B (43L MiniCPM5-2B).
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


def encode_pair(row: dict, tok, max_len: int):
    prompt_msgs = row["prompt"]
    p_text = tok.apply_chat_template(
        prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    c_text = tok.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": row["chosen"]}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    r_text = tok.apply_chat_template(
        prompt_msgs + [{"role": "assistant", "content": row["rejected"]}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    p_ids = tok(p_text, add_special_tokens=False)["input_ids"]
    c_ids = tok(c_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    r_ids = tok(r_text, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
    p_len = len(p_ids)
    if len(c_ids) <= p_len + 2 or len(r_ids) <= p_len + 2:
        return None
    return p_len, c_ids, r_ids


def encode_nll(msgs: list[dict], tok, max_len: int):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    enc = tok(text, return_offsets_mapping=True, truncation=True, max_length=max_len, add_special_tokens=False)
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


def seq_logp_sum(model, lm_head, seq_ids: list[int], prompt_len: int, requires_grad: bool, chunk_size: int = 128):
    inp = torch.tensor([seq_ids], dtype=torch.long, device=model.device)
    target = inp[0, prompt_len:]
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model.model(input_ids=inp, use_cache=False) if not hasattr(model, "get_base_model") else model.get_base_model().model(input_ids=inp, use_cache=False)
        h = out.last_hidden_state[0, prompt_len - 1 : -1, :]
    n = target.numel()
    total_lp = torch.zeros((), dtype=torch.float32, device=model.device)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = lm_head(h[s:e]).float()
        lp = F.log_softmax(logits, dim=-1)
        tok_lp = lp.gather(-1, target[s:e].unsqueeze(-1)).squeeze(-1)
        total_lp = total_lp + tok_lp.sum()
    return total_lp, n


def nll_loss_seq(model, lm_head, ids: list[int], labels: list[int], chunk_size: int = 128):
    inp = torch.tensor([ids], dtype=torch.long, device=model.device)
    lbl = torch.tensor(labels[1:], dtype=torch.long, device=model.device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        out = model.get_base_model().model(input_ids=inp, use_cache=False)
        h = out.last_hidden_state[0, :-1, :]
    mask = lbl != -100
    h_v, y_v = h[mask], lbl[mask]
    n = y_v.numel()
    loss_sum = torch.zeros((), dtype=torch.float32, device=model.device)
    for s in range(0, n, chunk_size):
        e = min(s + chunk_size, n)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = lm_head(h_v[s:e]).float()
        loss_sum = loss_sum + F.cross_entropy(logits, y_v[s:e], reduction="sum")
    return loss_sum / max(1, n)


@torch.no_grad()
def eval_dpo(model, lm_head, val_enc, ref_val, beta: float, nll_coef: float):
    model.eval()
    losses, accs, margins = [], [], []
    for (p_len, c_seq, r_seq), (rc_lp, rr_lp) in zip(val_enc, ref_val):
        pc_lp, nc = seq_logp_sum(model, lm_head, c_seq, p_len, False)
        pr_lp, _ = seq_logp_sum(model, lm_head, r_seq, p_len, False)
        diff = (pc_lp.item() - rc_lp) - (pr_lp.item() - rr_lp)
        dpo_l = -F.logsigmoid(torch.tensor(beta * diff)).item()
        nll_l = -pc_lp.item() / max(1, nc)
        losses.append(dpo_l + nll_coef * nll_l)
        accs.append(int(diff > 0))
        margins.append(diff)
    model.train()
    n = max(1, len(losses))
    return sum(losses) / n, sum(accs) / n, sum(margins) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-dir", default="/content/solace3/stage1_merged")
    ap.add_argument("--train-json", default="/content/solace3/data/stage2_dpo_train.json")
    ap.add_argument("--val-json", default="/content/solace3/data/stage2_dpo_val.json")
    ap.add_argument("--nll-json", default="/content/solace3/data/stage2_nll_replay.json")
    ap.add_argument("--out-dir", default="/content/solace3/stage2_dpo")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--beta", type=float, default=0.10)
    ap.add_argument("--nll-coef", type=float, default=0.15)
    ap.add_argument("--lr-layer42", type=float, default=2.0e-5)
    ap.add_argument("--lr-lora", type=float, default=2.5e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.s1_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    train_enc = [x for x in (encode_pair(r, tok, args.max_len) for r in json.load(open(args.train_json, encoding="utf-8"))) if x is not None]
    val_enc = [x for x in (encode_pair(r, tok, args.max_len) for r in json.load(open(args.val_json, encoding="utf-8"))) if x is not None]
    nll_enc = [x for x in (encode_nll(m, tok, args.max_len) for m in json.load(open(args.nll_json, encoding="utf-8"))) if x is not None]
    print(f"[S2] DPO train={len(train_enc)} val={len(val_enc)} nll_replay={len(nll_enc)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.s1_dir, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
    )
    model.eval()
    lm_head_ref = model.lm_head

    t_ref = time.time()
    with torch.no_grad():
        ref_train = [
            (
                seq_logp_sum(model, lm_head_ref, c_seq, p_len, False)[0].item(),
                seq_logp_sum(model, lm_head_ref, r_seq, p_len, False)[0].item(),
            )
            for p_len, c_seq, r_seq in train_enc
        ]
        ref_val = [
            (
                seq_logp_sum(model, lm_head_ref, c_seq, p_len, False)[0].item(),
                seq_logp_sum(model, lm_head_ref, r_seq, p_len, False)[0].item(),
            )
            for p_len, c_seq, r_seq in val_enc
        ]
    print(f"[S2] Precomputed ref logps in {time.time()-t_ref:.1f}s", flush=True)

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

    total_examples = len(train_enc) * args.epochs
    opt_steps = max(1, (total_examples + args.grad_accum - 1) // args.grad_accum)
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

    vl0, va0, vm0 = eval_dpo(model, lm_head, val_enc, ref_val, args.beta, args.nll_coef)
    print(f"[S2] Initial val_loss={vl0:.4f} pref_acc={va0:.3f} margin={vm0:.4f}", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    step_ex = 0
    sum_loss = 0.0
    sum_acc = 0

    for ep in range(args.epochs):
        order = list(range(len(train_enc)))
        random.shuffle(order)
        for idx in order:
            p_len, c_seq, r_seq = train_enc[idx]
            rc_lp, rr_lp = ref_train[idx]
            pc_lp, nc = seq_logp_sum(model, lm_head, c_seq, p_len, True)
            pr_lp, _ = seq_logp_sum(model, lm_head, r_seq, p_len, True)

            logits_diff = (pc_lp - rc_lp) - (pr_lp - rr_lp)
            dpo_loss = -F.logsigmoid(args.beta * logits_diff)
            chosen_nll = -pc_lp / max(1, nc)

            # Pair with general smoltalk/MentalChat NLL regularization
            rep_ids, rep_lbl = nll_enc[step_ex % len(nll_enc)]
            rep_nll = nll_loss_seq(model, lm_head, rep_ids, rep_lbl)
            total_loss = (dpo_loss + args.nll_coef * (0.5 * chosen_nll + 0.5 * rep_nll)) / args.grad_accum

            scaler.scale(total_loss).backward()
            sum_loss += (dpo_loss.item() + args.nll_coef * (0.5 * chosen_nll.item() + 0.5 * rep_nll.item()))
            sum_acc += int((pc_lp.item() - rc_lp) > (pr_lp.item() - rr_lp))
            step_ex += 1

            is_step = (step_ex % args.grad_accum == 0) or (step_ex == total_examples)
            if is_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(l42_params + lora_params, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)

            if step_ex % 24 == 0 or step_ex == total_examples:
                vram = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"[S2] ep={ep+1} ex={step_ex}/{total_examples} loss={sum_loss/step_ex:.4f} "
                    f"acc={sum_acc/step_ex:.3f} vram={vram:.2f}GB elapsed={(time.time()-t0)/60:.1f}m",
                    flush=True,
                )

    vl1, va1, vm1 = eval_dpo(model, lm_head, val_enc, ref_val, args.beta, args.nll_coef)
    print(f"[S2] Final val_loss={vl1:.4f} pref_acc={va1:.3f} margin={vm1:.4f} time={(time.time()-t0)/60:.1f}m", flush=True)

    del opt, sched, scaler, l42_params, lora_params
    gc.collect()
    torch.cuda.empty_cache()
    merged = model.merge_and_unload().to(torch.bfloat16)
    merged.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="3GB")
    tok.save_pretrained(args.out_dir)
    print(f"[S2] Saved DPO merged checkpoint -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
