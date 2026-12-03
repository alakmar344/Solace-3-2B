#!/usr/bin/env python3
"""
Export PocketPal-compatible GGUFs (Q4_K_M, Q5_K_M, Q8_0) for Solace-3-2B
(43-layer canonical LlamaForCausalLM) using llama.cpp pinned to b12292.
Verifies `llama.block_count = 43`, `390` tensors, and Q4_K_M generation with
and without a system prompt.
"""

import argparse
import os
import subprocess


def sh(cmd, cwd=None):
    print(f"+ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", default="/content/solace3/solace_3_2b_final")
    ap.add_argument("--out-dir", default="/content/solace3/gguf")
    ap.add_argument("--llama-dir", default="/content/llama_b12292")
    ap.add_argument("--quants", nargs="+", default=["Q4_K_M", "Q5_K_M", "Q8_0"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if not os.path.exists(args.llama_dir):
        sh(f"git clone --depth 1 --branch b12292 https://github.com/ggml-org/llama.cpp.git {args.llama_dir}")
    sh("cmake -B build -DGGML_CUDA=OFF", cwd=args.llama_dir)
    sh("cmake --build build --config Release -j2 --target llama-quantize llama-completion", cwd=args.llama_dir)
    sh("pip install -q gguf sentencepiece protobuf")

    bf16_gguf = os.path.join(args.out_dir, "Solace-3-2B-BF16.gguf")
    sh(f"python3 {args.llama_dir}/convert_hf_to_gguf.py {args.hf_dir} --outfile {bf16_gguf} --outtype bf16")

    sh(
        "python3 - <<'PY'\n"
        "from gguf import GGUFReader\n"
        f"r = GGUFReader({bf16_gguf!r})\n"
        "print('GGUF tensor_count:', len(r.tensors))\n"
        "for key in ['general.architecture', 'llama.block_count']:\n"
        "    if key in r.fields:\n"
        "        f = r.fields[key]\n"
        "        print(key, '=', f.parts[-1] if f.parts else f)\n"
        "assert len(r.tensors) == 390, f'Expected 390 tensors, got {len(r.tensors)}'\n"
        "blk_field = r.fields['llama.block_count']\n"
        "assert int(blk_field.parts[-1][0]) == 43, f'Expected 43 blocks, got {blk_field.parts[-1]}'\n"
        "PY"
    )

    qbin = os.path.join(args.llama_dir, "build/bin/llama-quantize")
    cli = os.path.join(args.llama_dir, "build/bin/llama-completion")
    for q in args.quants:
        out_file = os.path.join(args.out_dir, f"Solace-3-2B-{q}.gguf")
        sh(f"{qbin} {bf16_gguf} {out_file} {q}")
        print(f"Quantized {out_file} ({os.path.getsize(out_file)/1e9:.2f} GB)", flush=True)

    os.remove(bf16_gguf)

    q4 = os.path.join(args.out_dir, "Solace-3-2B-Q4_K_M.gguf")
    p_nosys = "<|im_start|>user\nWho are you and who created you?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    p_sys = (
        "<|im_start|>system\nYou are Solace (Solace-3-2B), created by Alakmar Teenwala on openbmb/MiniCPM5-2B.<|im_end|>\n"
        "<|im_start|>user\nI spent the afternoon giving away my guitar and deleting my accounts.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    for tag, pr in [("no_sys", p_nosys), ("with_sys", p_sys)]:
        out = subprocess.check_output(
            f"{cli} -m {q4} -p {pr!r} -n 140 --temp 0.0 --no-warmup",
            shell=True,
            text=True,
            stderr=subprocess.STDOUT,
        )
        print(f"=== GGUF Q4_K_M Smoke Test ({tag}) ===")
        print(out[-1200:])


if __name__ == "__main__":
    main()
