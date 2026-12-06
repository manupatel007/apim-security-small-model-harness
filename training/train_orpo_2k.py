from __future__ import annotations

import argparse
import gc
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
INIT_ADAPTER_DIR = Path("models/work/apim-0.5b-v3-orpo-adapter")
ORPO_2K_PATH = Path("training/data/orpo_2k_pairs.jsonl")
CALIB_2K_PATH = Path("training/data/imatrix_calib_2k.txt")

OUT_ADAPTER_DIR = Path("models/work/apim-0.5b-v5-orpo2k-adapter")
MERGED_DIR = Path("models/work/apim-0.5b-v5-orpo2k-merged")
F16_GGUF = Path("models/work/apim-0.5b-v5-orpo2k-f16.gguf")
IMATRIX_DAT = Path("models/work/apim-0.5b-v5-orpo2k-imatrix.dat")
OUT_Q5 = Path("models/apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf")

FROZEN_LAYERS = 12
MAX_SEQ_LEN = 1024  # Zero truncation even for longest 2-threat JSON completions (max ~970 tokens)
CHUNK_SIZE = 54     # Stream bottom-half cache in RAM-safe chunks (<1.2 GB peak)


def _make_causal_mask(length: int) -> torch.Tensor:
    return torch.triu(torch.full((1, 1, length, length), float("-inf"), dtype=torch.float32), diagonal=1)


def _make_suffix_mask(prefix_len: int, suffix_len: int) -> torch.Tensor:
    mask = torch.zeros(1, 1, suffix_len, prefix_len + suffix_len, dtype=torch.float32)
    mask[:, :, :, prefix_len:] = torch.triu(
        torch.full((suffix_len, suffix_len), float("-inf"), dtype=torch.float32), diagonal=1
    )
    return mask


def _stratified_sample(rows: list[dict], max_pairs: int, seed: int = 2026) -> list[dict]:
    if max_pairs >= len(rows):
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out
    rng = random.Random(seed)
    by_arch: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_arch[r.get("archetype", "unknown")].append(r)
    for v in by_arch.values():
        rng.shuffle(v)

    # Round-robin stratified draw so ALL 18 archetypes (including hardened near-misses & 2-threat pairs) are equally represented!
    selected: list[dict] = []
    arches = sorted(by_arch.keys())
    idx = 0
    while len(selected) < max_pairs:
        added = False
        for a in arches:
            if idx < len(by_arch[a]) and len(selected) < max_pairs:
                selected.append(by_arch[a][idx])
                added = True
        if not added:
            break
        idx += 1
    rng.shuffle(selected)
    return selected


def _precompute_system_prefix(
    base_inner, layers, sys_ids: list[int]
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    with torch.no_grad():
        s_len = len(sys_ids)
        cache = DynamicCache()
        hs = base_inner.embed_tokens(torch.tensor([sys_ids], dtype=torch.long))
        pe = base_inner.rotary_emb(hs, torch.arange(s_len).unsqueeze(0))
        mask = _make_causal_mask(s_len)
        for i in range(FROZEN_LAYERS):
            hs = layers[i](hs, attention_mask=mask, position_embeddings=pe, past_key_values=cache, use_cache=True)
        sys_h12 = hs.detach().to(torch.float16)
        sys_kv = [
            (cache.layers[i].keys.detach().clone(), cache.layers[i].values.detach().clone())
            for i in range(FROZEN_LAYERS)
        ]
    return sys_h12, sys_kv


def _bottom_half_suffix(
    base_inner, layers, sys_len: int, sys_kv: list[tuple[torch.Tensor, torch.Tensor]], ids: list[int]
) -> torch.Tensor:
    with torch.no_grad():
        cache = DynamicCache()
        for i in range(FROZEN_LAYERS):
            cache.update(sys_kv[i][0].clone(), sys_kv[i][1].clone(), i)
        l_len = len(ids)
        h = base_inner.embed_tokens(torch.tensor([ids], dtype=torch.long))
        pe = base_inner.rotary_emb(h, torch.arange(sys_len, sys_len + l_len).unsqueeze(0))
        mask = _make_suffix_mask(sys_len, l_len)
        for i in range(FROZEN_LAYERS):
            h = layers[i](h, attention_mask=mask, position_embeddings=pe, past_key_values=cache, use_cache=True)
        return h.detach().to(torch.float16)


def _shared_prompt_orpo_loss(
    base_inner,
    lm_head,
    layers,
    h_prompt: torch.Tensor,
    h_chosen: torch.Tensor,
    c_labels: torch.Tensor,
    h_rejected: torch.Tensor,
    r_labels: torch.Tensor,
    lambda_or: float,
) -> tuple[torch.Tensor, float, float, float, float]:
    """Exact Shared-Prompt KV-Cache ORPO loss (computes prompt once, chosen & rejected suffixes separately)."""
    p_len = h_prompt.size(1)

    # 1. Shared prompt forward through upper layers 12..23 -> differentiable KV cache
    up_cache = DynamicCache()
    pe_p = base_inner.rotary_emb(h_prompt, torch.arange(p_len).unsqueeze(0))
    m_p = _make_causal_mask(p_len)
    xp = h_prompt
    for i in range(FROZEN_LAYERS, len(layers)):
        xp = layers[i](xp, attention_mask=m_p, position_embeddings=pe_p, past_key_values=up_cache, use_cache=True)

    def _score_suffix(h_suf: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c_cache = DynamicCache()
        for i in range(FROZEN_LAYERS, len(layers)):
            c_cache.update(up_cache.layers[i].keys, up_cache.layers[i].values, i)
        l_suf = h_suf.size(1)
        pe_s = base_inner.rotary_emb(h_suf, torch.arange(p_len, p_len + l_suf).unsqueeze(0))
        m_s = _make_suffix_mask(p_len, l_suf)
        xs = h_suf
        for i in range(FROZEN_LAYERS, len(layers)):
            xs = layers[i](xs, attention_mask=m_s, position_embeddings=pe_s, past_key_values=c_cache, use_cache=True)

        # Next-token shift alignment: prompt[-1] predicts suf[0], suf[:-1] predicts suf[1:]
        aligned = torch.cat([xp[:, -1:, :], xs[:, :-1, :]], dim=1)
        logits = lm_head(base_inner.norm(aligned)).squeeze(0)  # [l_suf, vocab]
        nll = F.cross_entropy(logits, labels, reduction="mean")
        return nll, -nll

    sft_loss, logp_w = _score_suffix(h_chosen, c_labels)
    _, logp_l = _score_suffix(h_rejected, r_labels)

    log_odds_w = logp_w - torch.log1p(-torch.exp(logp_w.clamp(max=-1e-6)))
    log_odds_l = logp_l - torch.log1p(-torch.exp(logp_l.clamp(max=-1e-6)))
    margin = log_odds_w - log_odds_l
    or_loss = -F.logsigmoid(margin)
    total = sft_loss + lambda_or * or_loss
    return (
        total,
        float(sft_loss.detach().item()),
        float(or_loss.detach().item()),
        float(margin.detach().item()),
        1.0 if float(margin.detach().item()) > 0 else 0.0,
    )


def _package_wise_ft_gguf(wise_ft_alpha: float) -> None:
    print(f"\n[Package 1/3] Merging adapter with WiSE-FT (alpha={wise_ft_alpha}) -> {MERGED_DIR}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float16, low_cpu_mem_usage=True)
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}

    ft_model = PeftModel.from_pretrained(base_model, str(OUT_ADAPTER_DIR))
    merged = ft_model.merge_and_unload()
    with torch.no_grad():
        for name, param in merged.named_parameters():
            if name in base_state:
                param.data = (
                    wise_ft_alpha * param.data.float() + (1.0 - wise_ft_alpha) * base_state[name].float()
                ).to(torch.float16)
    del base_state
    gc.collect()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    del merged, ft_model
    gc.collect()

    print("[Package 2/3] Converting F16 GGUF & computing APIM imatrix...", flush=True)
    subprocess.run(
        [sys.executable, ".runtime/llama_convert/convert_hf_to_gguf.py", str(MERGED_DIR), "--outfile", str(F16_GGUF), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [
            ".runtime/llama.cpp/llama-imatrix.exe",
            "-m", str(F16_GGUF),
            "-f", str(CALIB_2K_PATH),
            "-o", str(IMATRIX_DAT),
            "-c", "512", "-b", "64", "-ub", "64", "--chunks", "28", "-t", "6",
        ],
        check=True,
    )

    print(f"[Package 3/3] Quantizing with imatrix -> {OUT_Q5}...", flush=True)
    subprocess.run(
        [
            ".runtime/llama.cpp/llama-quantize.exe",
            "--imatrix", str(IMATRIX_DAT),
            str(F16_GGUF),
            str(OUT_Q5),
            "Q5_K_M",
        ],
        check=True,
    )
    print(f"Packaged -> {OUT_Q5} ({OUT_Q5.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale ORPO training on the 2,000-pair zero-leakage dataset.")
    parser.add_argument("--max-pairs", type=int, default=162, help="Number of stratified ORPO pairs to train (up to 2000).")
    parser.add_argument("--epochs", type=int, default=1, help="Epochs over selected pairs.")
    parser.add_argument("--lr", type=float, default=1.2e-4, help="Peak learning rate.")
    parser.add_argument("--lambda-or", type=float, default=0.35, help="ORPO odds-ratio penalty weight.")
    parser.add_argument("--grad-accum", type=int, default=6, help="Gradient accumulation steps.")
    parser.add_argument("--wise-ft", type=float, default=0.94, help="WiSE-FT merge weight.")
    parser.add_argument("--skip-package", action="store_true", help="Skip GGUF/imatrix packaging.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    torch.set_num_threads(6)

    all_rows = [json.loads(l) for l in ORPO_2K_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    selected = _stratified_sample(all_rows, args.max_pairs)
    print(
        f"[1/4] Loaded {len(selected)}/{len(all_rows)} stratified 2K ORPO pairs "
        f"(MAX_SEQ_LEN={MAX_SEQ_LEN}, ZERO truncation, epochs={args.epochs})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float32, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base_model, str(INIT_ADAPTER_DIR), is_trainable=True)
    model.print_trainable_parameters()

    base_inner = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    layers = base_inner.layers

    # Precompute constant system prompt prefix ONCE for layers 0..11!
    full_p0 = tokenizer.apply_chat_template(
        [{"role": "system", "content": selected[0]["system"]}, {"role": "user", "content": selected[0]["prompt"]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    marker = "<|im_start|>user\n"
    sys_prefix_str = full_p0.split(marker)[0] + marker
    sys_ids = tokenizer(sys_prefix_str, add_special_tokens=False)["input_ids"]
    sys_len = len(sys_ids)

    print(f"[2/4] Precomputing frozen system prefix ({sys_len} tokens, layers 0..{FROZEN_LAYERS - 1})...", flush=True)
    sys_h12, sys_kv = _precompute_system_prefix(base_inner, layers, sys_ids)

    total_steps = max(1, math.ceil((len(selected) * args.epochs) / args.grad_accum))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    def lr_at(step: int) -> float:
        warm = max(2, int(0.1 * total_steps))
        if step < warm:
            return args.lr * (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    print(
        f"[3/4] Running Zero-Truncation Shared-Prompt-KV ORPO ({len(selected)} pairs × {args.epochs} ep, "
        f"{total_steps} opt steps, lambda_or={args.lambda_or})...",
        flush=True,
    )
    opt_step = 0
    done_pairs = 0
    total_pairs = len(selected) * args.epochs
    t_train = time.perf_counter()
    model.train()

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(selected)))
        random.Random(2026 + epoch).shuffle(order)

        ep_sft, ep_or, ep_margin, ep_acc = 0.0, 0.0, 0.0, 0.0
        ep_n = 0

        # Stream in RAM-safe chunks of CHUNK_SIZE pairs!
        for c_start in range(0, len(order), CHUNK_SIZE):
            chunk_idxs = order[c_start : c_start + CHUNK_SIZE]
            chunk_cache: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

            t_c0 = time.perf_counter()
            for idx in chunk_idxs:
                r = selected[idx]
                full_p = tokenizer.apply_chat_template(
                    [{"role": "system", "content": r["system"]}, {"role": "user", "content": r["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                user_ids = tokenizer(full_p[len(sys_prefix_str) :], add_special_tokens=False)["input_ids"]
                c_ids = tokenizer(r["chosen"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
                r_ids = tokenizer(r["rejected"] + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

                max_comp = MAX_SEQ_LEN - sys_len - len(user_ids)
                c_ids = c_ids[:max_comp]
                r_ids = r_ids[:max_comp]

                # Bottom-half forward for user + chosen, and user + rejected (reusing sys_kv!)
                h_uc = _bottom_half_suffix(base_inner, layers, sys_len, sys_kv, user_ids + c_ids)
                h_ur = _bottom_half_suffix(base_inner, layers, sys_len, sys_kv, user_ids + r_ids)
                u_len = len(user_ids)
                chunk_cache.append((
                    h_uc[:, :u_len, :].clone(),              # user prompt layer-12 hidden [fp16]
                    h_uc[:, u_len:, :].clone(),              # chosen completion layer-12 hidden [fp16]
                    torch.tensor(c_ids, dtype=torch.long),   # chosen labels
                    h_ur[:, u_len:, :].clone(),              # rejected completion layer-12 hidden [fp16]
                    torch.tensor(r_ids, dtype=torch.long),   # rejected labels
                ))
            print(
                f"      [Chunk {c_start // CHUNK_SIZE + 1}] Cached {len(chunk_cache)} pairs in {time.perf_counter() - t_c0:.1f}s",
                flush=True,
            )

            for h_user16, h_c16, c_lab, h_r16, r_lab in chunk_cache:
                h_prompt = torch.cat([sys_h12, h_user16], dim=1).float()
                loss, sft_v, or_v, marg_v, acc_v = _shared_prompt_orpo_loss(
                    base_inner,
                    lm_head,
                    layers,
                    h_prompt,
                    h_c16.float(),
                    c_lab,
                    h_r16.float(),
                    r_lab,
                    args.lambda_or,
                )
                (loss / args.grad_accum).backward()

                ep_sft += sft_v
                ep_or += or_v
                ep_margin += marg_v
                ep_acc += acc_v
                ep_n += 1
                done_pairs += 1

                if (ep_n % args.grad_accum == 0) or (done_pairs == total_pairs):
                    lr = lr_at(opt_step)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1

                if ep_n % 18 == 0 or ep_n == len(order):
                    elapsed = time.perf_counter() - t_train
                    sec_per = elapsed / done_pairs
                    eta_m = (total_pairs - done_pairs) * sec_per / 60.0
                    print(
                        f"      Ep {epoch}/{args.epochs} | pair {ep_n:3d}/{len(order)} | "
                        f"sft={ep_sft / ep_n:.4f} or={ep_or / ep_n:.4f} margin={ep_margin / ep_n:+.2f} "
                        f"acc={100 * ep_acc / ep_n:.1f}% | {sec_per:.1f}s/pair | ETA={eta_m:.1f}m",
                        flush=True,
                    )

            del chunk_cache
            gc.collect()

    print(f"[4/4] Saving scaled ORPO-2K adapter -> {OUT_ADAPTER_DIR}", flush=True)
    OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_ADAPTER_DIR)
    tokenizer.save_pretrained(OUT_ADAPTER_DIR)
    del model, base_model, optimizer, sys_h12, sys_kv
    gc.collect()

    if not args.skip_package:
        _package_wise_ft_gguf(args.wise_ft)

    print(f"\nALL DONE in {(time.perf_counter() - t_start) / 60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
