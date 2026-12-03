# Solace-3-2B

**Solace-3-2B** (`proman007/Solace-3-2B`) is an empathetic, human-centered conversational AI companion created by **Alakmar Teenwala** on **`openbmb/MiniCPM5-2B`** (`Apache-2.0`), featuring **Deep Layer-43 Residual-Identity Expansion** (`42 -> 43` layers, `390` tensors, `~2.56B` parameters) and a **full streamed anti-forgetting training pipeline**.

## Key Architecture & Engineering Highlights

1. **Pure Canonical `LlamaForCausalLM` (`42 -> 43` Layers):**
   - Built on `openbmb/MiniCPM5-2B` (`hidden_size=2048`, `intermediate_size=6144`, `16` Q / `2` KV heads, `vocab_size=130,560`, `131,072` native context) — native PyTorch SDPA and out-of-the-box PocketPal AI / `llama.cpp` / Ollama / vLLM compatibility.
   - Added Layer 43 (`model.layers.42`) by copying `model.layers.41` weights and zero-initializing `self_attn.o_proj` and `mlp.down_proj`, preserving the exact identity mapping $f_{42}(h) = h$ at initialization (`max_abs_logit_diff = 0.00000000`).
   - Deep co-adaptation: full-parameter `FP32` master training on `model.layers.42` + `model.norm` (`lr=1.2e-4`) paired with simultaneous `LoRA r=32, alpha=64` on `model.layers.0..41` (`lr=3e-5`).

2. **Commercial-Clean Anti-Forgetting Pipeline (`Apache-2.0` / `MIT`):**
   - Continuously interleaves `ShenLab/MentalChat16K` (`Interview_Data_6K.csv` only, `MIT`, 10% held out), `Estwld/empathetic_dialogues_llm` (`train` split, `Apache-2.0`), `vnovaai/VNOVA_AI_EMOTIONAL_SUPPORT_DATASET_V1` (`CC-BY-4.0`), `HuggingFaceTB/smoltalk` (`Apache-2.0` configs only), `openbmb/UltraData-SFT-Agent-2609` (`Apache-2.0`), and curated `Solace-3` Gold Anchors.
   - Continuous 65% Full / 15% Short / 20% Empty (`None`) system-prompt conditioning across all stages.

3. **Three-Stage Training & Export:**
   - **Stage 1:** Sequence-packed Interleaved SFT (`seq_len=1024`, block-diagonal 4D causal masks, chunked FP32 CE).
   - **Stage 2:** Contrastive DPO (`beta=0.10`) + General NLL Regularization (`nll_coef=0.15`).
   - **Stage 3:** Joint Long-Context (`1536–2048` tokens, 10–20 turn 5-entity memory) & Emotion Calibration Harmonization + clean `bfloat16` merge (`390` tensors).
   - **GGUF Export:** `llama.cpp b12292` (`Q4_K_M`, `Q5_K_M`, `Q8_0`).

## Repository Layout

- `scripts/expand_layer43.py` — Exact residual-identity 42L -> 43L expansion & logit equivalence check
- `scripts/prompts.py` — Canonical `Solace-3-2B` system prompts, regex filters, and anchor definitions
- `scripts/prepare_datasets.py` — Commercial-clean interleaved SFT, DPO, Stage-3, and held-out benchmark builders
- `scripts/train_stage1_sft.py` — Resumable Stage-1 SFT (`layers.42` full + `layers.0..41` LoRA `r=32`)
- `scripts/train_stage2_dpo.py` — Contrastive DPO + `smoltalk` NLL regularization
- `scripts/train_stage3_harmonize.py` — Long-context & emotion appraisal harmonization + `bfloat16` merge
- `scripts/evaluate.py` — 18-probe Identity Matrix, 40-case Behavioral Stress Suite, `EQ-Bench v2.1` (`171/171`), and anti-forgetting PPL/GSM8K checks vs. unmodified `openbmb/MiniCPM5-2B`
- `scripts/export_gguf.py` — `llama.cpp b12292` GGUF conversion (`Q4_K_M`, `Q5_K_M`, `Q8_0`) & smoke tests
