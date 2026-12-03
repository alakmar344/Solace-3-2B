#!/usr/bin/env python3
"""
Stage 1: Sequence-Packed Interleaved SFT for Solace-3-2B (43L MiniCPM5-2B).

- Full-parameter FP32 master weights on model.layers.42 + model.norm (lr=1.2e-4)
- Simultaneous LoRA (r=32, alpha=64) on model.layers.0..41 (lr=3e-5)
- Packed seq_len=1024 blocks with block-diagonal 4D causal mask & reset position_ids
- Chunked FP32 cross-entropy via detached hidden leaf (saves VRAM & avoids retain_graph)
- Resumable local + optional HF branch checkpoints every N optimizer steps
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import gc
import json
import math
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


def pack_sequences(samples: list[tuple[list[int], list[int]]], seq_len: int, pad_id: int, max_blocks: int):
    """First-fit bin packing into fixed seq_len blocks with segment boundaries."""
    blocks = []
    cur_ids, cur_lbl, cur_segs = [], [], []
    for ids, lbl in samples:
        if len(ids) > seq_len:
            ids = ids[:seq_len]
            lbl = lbl[:seq_len]
        if len(cur_ids) + len(ids) > seq_len:
            if cur_ids:
                blocks.append((cur_ids, cur_lbl, cur_segs))
                if max_blocks > 0 and len(blocks) >= max_blocks:
                    break
            cur_ids, cur_lbl, cur_segs = [], [], []
        start = len(cur_ids)
        cur_ids.extend(ids)
        cur_lbl.extend(lbl)
        cur_segs.append((start, start + len(ids)))
    if cur_ids and (max_blocks <= 0 or len(blocks) < max_blocks):
        blocks.append((cur_ids, cur_lbl, cur_segs))

    packed = []
    for ids, lbl, segs in blocks:
        pad_n = seq_len - len(ids)
        if pad_n > 0:
            ids = ids + [pad_id] * pad_n
            lbl = lbl + [-100] * pad_n
        packed.append((ids, lbl, segs))
    return packed


def make_batch_tensors(batch_blocks, seq_len: int, device: str):
    bs = len(batch_blocks)
    input_ids = torch.tensor([b[0] for b in batch_blocks], dtype=torch.long, device=device)
    # Shift labels inside loss: predict token t+1 at position t; mask segment boundary!
    raw_lbl = torch.tensor([b[1] for b in batch_blocks], dtype=torch.long, device=device)
    pos_ids = torch.zeros((bs, seq_len), dtype=torch.long, device=device)
    mask4d = torch.full((bs, 1, seq_len, seq_len), float("-inf"), dtype=torch.float16, device=device)
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))

    for bi, (_, _, segs) in enumerate(batch_blocks):
        for s, e in segs:
            pos_ids[bi, s:e] = torch.arange(e - s, dtype=torch.long, device=device)
            seg_mask = causal[s:e, s:e]
            mask4d[bi, 0, s:e, s:e] = torch.where(seg_mask, 0.0, float("-inf")).half()
            # Never predict first token of next segment from last token of previous segment
            if s > 0:
                raw_lbl[bi, s] = -100
    return input_ids, raw_lbl[:, 1:], mask4d, pos_ids


@torch.no_grad()
def eval_val(model, lm_head, val_samples, seq_len: int, device: str, chunk_size: int = 256):
    model.eval()
    tot_loss, tot_tok = 0.0, 0
    for ids, lbl in val_samples:
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        y = torch.tensor(lbl[1:], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.get_base_model().model(input_ids=inp, use_cache=False)
            h = out.last_hidden_state[0, :-1, :]
        mask = y != -100
        h_v, y_v = h[mask], y[mask]
        n = y_v.numel()
        if n == 0:
            continue
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = lm_head(h_v[s:e]).float()
            tot_loss += F.cross_entropy(logits, y_v[s:e], reduction="sum").item()
        tot_tok += n
    model.train()
    return tot_loss / max(1, tot_tok)


def save_resumable(ckpt_dir: str, model, opt, sched, scaler, step: int, batch_idx: int, hf_repo: str | None = None):
    os.makedirs(ckpt_dir, exist_ok=True)
    # Save LoRA adapter + layer42/norm state + optimizer/scheduler state
    model.save_pretrained(ckpt_dir)
    l42_sd = {
        n: p.detach().cpu()
        for n, p in model.named_parameters()
        if ("model.layers.42." in n or "model.norm." in n)
    }
    torch.save(l42_sd, os.path.join(ckpt_dir, "layer42_and_norm.pt"))
    torch.save(
        {
            "step": step,
            "batch_idx": batch_idx,
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "scaler": scaler.state_dict(),
        },
        os.path.join(ckpt_dir, "trainer_state.pt"),
    )
    print(f"[S1] Saved resumable checkpoint at step={step} (batch={batch_idx}) -> {ckpt_dir}", flush=True)
    if hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(hf_repo, exist_ok=True)
        try:
            api.create_branch(hf_repo, branch="stage1-ckpt", exist_ok=True)
        except Exception:
            pass
        api.upload_folder(
            folder_path=ckpt_dir,
            repo_id=hf_repo,
            revision="stage1-ckpt",
            commit_message=f"Stage 1 checkpoint step {step}",
        )
        print(f"[S1] Synced checkpoint step={step} to {hf_repo}@stage1-ckpt", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="/content/solace3/expanded_43l")
    ap.add_argument("--train-json", default="/content/solace3/data/stage1_train.json")
    ap.add_argument("--val-json", default="/content/solace3/data/mentalchat_val.json")
    ap.add_argument("--ckpt-dir", default="/content/solace3/ckpt_stage1")
    ap.add_argument("--out-dir", default="/content/solace3/stage1_merged")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-blocks", type=int, default=1600)
    ap.add_argument("--lr-layer42", type=float, default=1.2e-4)
    ap.add_argument("--lr-lora", type=float, default=3e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume-step", type=int, default=0)
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    print("[S1] Tokenizing & packing Stage 1 dataset...", flush=True)
    with open(args.train_json, encoding="utf-8") as f:
        train_raw = json.load(f)
    encoded = [x for x in (encode_sft(m, tok, args.seq_len) for m in train_raw) if x is not None]
    rng = random.Random(args.seed)
    rng.shuffle(encoded)
    packed_blocks = pack_sequences(encoded, args.seq_len, tok.pad_token_id, args.max_blocks)
    del train_raw, encoded
    gc.collect()

    with open(args.val_json, encoding="utf-8") as f:
        val_raw = json.load(f)[:60]
    val_data = [x for x in (encode_sft(m, tok, args.seq_len) for m in val_raw) if x is not None]

    n_batches = (len(packed_blocks) + args.batch_size - 1) // args.batch_size
    opt_steps = max(1, (n_batches + args.grad_accum - 1) // args.grad_accum)
    print(f"[S1] Packed blocks={len(packed_blocks)} (bs={args.batch_size}, batches={n_batches}, opt_steps={opt_steps})", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # Attach LoRA ONLY to layers 0..41; layers.42 + model.norm trained full-parameter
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

    print(
        f"[S1] Trainable: layer42+norm={sum(p.numel() for p in l42_params):,}, "
        f"lora(0..41)={sum(p.numel() for p in lora_params):,}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": l42_params, "lr": args.lr_layer42},
            {"params": lora_params, "lr": args.lr_lora},
        ],
        weight_decay=0.01,
        fused=True,
    )
    sched = get_cosine_schedule_with_warmup(
        opt, num_warmup_steps=max(6, int(0.06 * opt_steps)), num_training_steps=opt_steps
    )
    scaler = torch.amp.GradScaler("cuda")
    lm_head = model.get_base_model().lm_head

    start_batch = 0
    done_steps = 0
    if args.resume_step > 0 and os.path.exists(os.path.join(args.ckpt_dir, "trainer_state.pt")):
        st = torch.load(os.path.join(args.ckpt_dir, "trainer_state.pt"), map_location="cpu")
        l42_sd = torch.load(os.path.join(args.ckpt_dir, "layer42_and_norm.pt"), map_location="cpu")
        model.load_adapter(args.ckpt_dir, "default")
        cur_sd = dict(model.named_parameters())
        for k, v in l42_sd.items():
            if k in cur_sd:
                cur_sd[k].data.copy_(v.to(cur_sd[k].device))
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        done_steps = int(st["step"])
        start_batch = int(st["batch_idx"])
        print(f"[S1] Resumed from step={done_steps}, batch={start_batch}", flush=True)

    val0 = eval_val(model, lm_head, val_data, args.seq_len, model.device)
    print(f"[S1] Initial val_loss={val0:.4f} (ppl={math.exp(val0):.2f})", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    running_loss = 0.0
    running_cnt = 0

    for bi in range(start_batch, n_batches):
        batch = packed_blocks[bi * args.batch_size : (bi + 1) * args.batch_size]
        input_ids, y_shift, mask4d, pos_ids = make_batch_tensors(batch, args.seq_len, model.device)

        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model.get_base_model().model(
                input_ids=input_ids, attention_mask=mask4d, position_ids=pos_ids, use_cache=False
            )
            h = out.last_hidden_state[:, :-1, :].reshape(-1, out.last_hidden_state.size(-1))
        y_flat = y_shift.reshape(-1)
        valid = y_flat != -100
        h_v = h[valid]
        y_v = y_flat[valid]
        n_tok = y_v.numel()

        if n_tok > 0:
            h_leaf = h_v.detach().float().requires_grad_(True)
            batch_loss = 0.0
            for s in range(0, n_tok, 256):
                e = min(s + 256, n_tok)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = lm_head(h_leaf[s:e].half()).float()
                    loss = F.cross_entropy(logits, y_v[s:e], reduction="sum") / (n_tok * args.grad_accum)
                scaler.scale(loss).backward()
                batch_loss += loss.item() * args.grad_accum
            h_v.backward(h_leaf.grad.to(h_v.dtype))
            running_loss += batch_loss
            running_cnt += 1

        is_step = ((bi + 1) % args.grad_accum == 0) or (bi + 1 == n_batches)
        if is_step:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(l42_params + lora_params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            done_steps += 1

            if done_steps % 10 == 0 or done_steps == opt_steps:
                vram = torch.cuda.max_memory_allocated() / 1e9
                elapsed = time.time() - t0
                eta = (elapsed / max(1, bi + 1 - start_batch)) * (n_batches - bi - 1)
                print(
                    f"[S1] step={done_steps}/{opt_steps} batch={bi+1}/{n_batches} "
                    f"loss={running_loss/max(1,running_cnt):.4f} lr42={sched.get_last_lr()[0]:.2e} "
                    f"vram={vram:.2f}GB elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                    flush=True,
                )
                running_loss = 0.0
                running_cnt = 0

            if args.save_every > 0 and done_steps % args.save_every == 0 and done_steps < opt_steps:
                save_resumable(args.ckpt_dir, model, opt, sched, scaler, done_steps, bi + 1, args.hf_repo)

    val1 = eval_val(model, lm_head, val_data, args.seq_len, model.device)
    print(f"[S1] Final val_loss={val1:.4f} (ppl={math.exp(val1):.2f}) in {(time.time()-t0)/60:.1f}m", flush=True)

    # Merge LoRA into layers.0..41 and cast full 43L model to bfloat16 cleanly
    print("[S1] Merging LoRA + layer42 into bfloat16...", flush=True)
    del opt, sched, scaler, l42_params, lora_params
    gc.collect()
    torch.cuda.empty_cache()
    merged = model.merge_and_unload()
    merged = merged.to(torch.bfloat16)
    merged.save_pretrained(args.out_dir, safe_serialization=True, max_shard_size="3GB")
    tok.save_pretrained(args.out_dir)
    print(f"[S1] Saved Stage-1 merged model -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
