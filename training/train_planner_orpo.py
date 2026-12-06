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
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apim_auditor.verification_models import PLANNER_SYSTEM_PROMPT, TRIAGE_SYSTEM_PROMPT

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
ORPO_DATA_PATH = Path("training/data/planner_triage_2k_orpo.jsonl")
CALIB_PATH = Path("training/data/imatrix_calib_planner.txt")

OUT_ADAPTER_DIR = Path("models/work/apim-0.5b-planner-v2-adapter")
MERGED_DIR = Path("models/work/apim-0.5b-planner-v2-merged")
F16_GGUF = Path("models/work/apim-0.5b-planner-v2-f16.gguf")
IMATRIX_DAT = Path("models/work/apim-0.5b-planner-v2-imatrix.dat")
OUT_Q5 = Path("models/apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf")

FROZEN_LAYERS = 12
MAX_SEQ_LEN = 1024
CHUNK_SIZE = 60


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
        by_arch[f"{r['task']}::{r['archetype']}"].append(r)
    for v in by_arch.values():
        rng.shuffle(v)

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
    p_len = h_prompt.size(1)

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

        aligned = torch.cat([xp[:, -1:, :], xs[:, :-1, :]], dim=1)
        logits = lm_head(base_inner.norm(aligned)).squeeze(0)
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
    print(f"\n[Package 1/3] Merging Adapter B with WiSE-FT (alpha={wise_ft_alpha}) -> {MERGED_DIR}...", flush=True)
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

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    del merged, ft_model, base_model, base_state
    gc.collect()

    print(f"[Package 2/3] Converting merged HF weights -> F16 GGUF ({F16_GGUF})...", flush=True)
    subprocess.run(
        [
            sys.executable,
            ".runtime/llama_convert/convert_hf_to_gguf.py",
            str(MERGED_DIR),
            "--outfile",
            str(F16_GGUF),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print(f"[Package 3/3] Running llama-imatrix & quantizing -> {OUT_Q5}...", flush=True)
    subprocess.run(
        [
            ".runtime/llama.cpp/llama-imatrix.exe",
            "-m",
            str(F16_GGUF),
            "-f",
            str(CALIB_PATH),
            "-o",
            str(IMATRIX_DAT),
            "-c",
            "512",
            "-b",
            "64",
            "-ub",
            "64",
            "--chunks",
            "24",
            "-t",
            "6",
        ],
        check=True,
    )
    subprocess.run(
        [
            ".runtime/llama.cpp/llama-quantize.exe",
            "--imatrix",
            str(IMATRIX_DAT),
            str(F16_GGUF),
            str(OUT_Q5),
            "Q5_K_M",
        ],
        check=True,
    )
    size_mb = OUT_Q5.stat().st_size / (1024 * 1024)
    print(f"Packaged Adapter B GGUF -> {OUT_Q5} ({size_mb:.1f} MiB)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase-2 0.5B Adapter B ([TASK:PLAN] + [TASK:TRIAGE]) via ORPO")
    parser.add_argument("--max-pairs", type=int, default=150, help="Stratified pairs to train (full=2100).")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--lambda-or", type=float, default=0.25)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--wise-ft", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    t_start = time.perf_counter()

    all_rows = [json.loads(line) for line in ORPO_DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = _stratified_sample(all_rows, args.max_pairs, seed=args.seed)
    print(
        f"Loaded {len(all_rows)} PLAN+TRIAGE ORPO pairs -> training on {len(selected)} stratified pairs x {args.epochs} epochs "
        f"(MAX_SEQ_LEN={MAX_SEQ_LEN}, fresh Upper-Half LoRA layers 12..23).",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, dtype=torch.float32, low_cpu_mem_usage=True)

    lora_cfg = LoraConfig(
        r=12,
        lora_alpha=24,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        layers_to_transform=list(range(FROZEN_LAYERS, 24)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Fresh Adapter B trainable params: {trainable:,} (layers 12..23)", flush=True)

    base_inner = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    layers = base_inner.layers

    # Precompute frozen bottom-half KV caches for BOTH system prompts ([TASK:PLAN] & [TASK:TRIAGE])
    sys_caches: dict[str, tuple[list[int], torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]] = {}
    for task_key, sys_text in (("PLAN", PLANNER_SYSTEM_PROMPT), ("TRIAGE", TRIAGE_SYSTEM_PROMPT)):
        sys_str = f"<|im_start|>system\n{sys_text}<|im_end|>\n"
        sys_ids = tokenizer.encode(sys_str, add_special_tokens=False)
        sys_h12, sys_kv = _precompute_system_prefix(base_inner, layers, sys_ids)
        sys_caches[task_key] = (sys_ids, sys_h12, sys_kv)
        print(f"Precomputed frozen bottom-half system cache for [{task_key}] ({len(sys_ids)} tokens)", flush=True)

    total_opt_steps = max(1, math.ceil(len(selected) * args.epochs / args.grad_accum))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    global_pair = 0
    opt_step = 0
    optimizer.zero_grad()

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(selected)
        rng.shuffle(order)

        ep_sft, ep_or, ep_m, ep_acc, ep_n = 0.0, 0.0, 0.0, 0.0, 0

        for c_start in range(0, len(order), CHUNK_SIZE):
            chunk_rows = order[c_start : c_start + CHUNK_SIZE]
            cached_chunk: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

            for row in chunk_rows:
                sys_ids, sys_h12, sys_kv = sys_caches[row["task"]]
                user_part = f"<|im_start|>user\n{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                u_ids = tokenizer.encode(user_part, add_special_tokens=False)
                c_ids = tokenizer.encode(row["chosen"] + "<|im_end|>", add_special_tokens=False)
                r_ids = tokenizer.encode(row["rejected"] + "<|im_end|>", add_special_tokens=False)

                max_comp = MAX_SEQ_LEN - len(sys_ids) - len(u_ids)
                if max_comp < 32:
                    continue
                c_ids = c_ids[:max_comp]
                r_ids = r_ids[:max_comp]

                u_c_h = _bottom_half_suffix(base_inner, layers, len(sys_ids), sys_kv, u_ids + c_ids)
                u_r_h = _bottom_half_suffix(base_inner, layers, len(sys_ids), sys_kv, u_ids + r_ids)

                p_h = torch.cat([sys_h12, u_c_h[:, : len(u_ids), :]], dim=1)
                c_h = u_c_h[:, len(u_ids) :, :]
                r_h = u_r_h[:, len(u_ids) :, :]
                cached_chunk.append(
                    (p_h, c_h, torch.tensor(c_ids, dtype=torch.long), r_h, torch.tensor(r_ids, dtype=torch.long))
                )

            for p_h, c_h, c_lbl, r_h, r_lbl in cached_chunk:
                loss, sft_v, or_v, m_v, acc_v = _shared_prompt_orpo_loss(
                    base_inner,
                    lm_head,
                    layers,
                    p_h.float(),
                    c_h.float(),
                    c_lbl,
                    r_h.float(),
                    r_lbl,
                    args.lambda_or,
                )
                (loss / args.grad_accum).backward()
                global_pair += 1
                ep_sft += sft_v
                ep_or += or_v
                ep_m += m_v
                ep_acc += acc_v
                ep_n += 1

                if global_pair % args.grad_accum == 0 or global_pair == len(selected) * args.epochs:
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    # Cosine LR with 10% warmup
                    warmup = max(2, int(0.1 * total_opt_steps))
                    if opt_step < warmup:
                        lr_now = args.lr * (opt_step + 1) / warmup
                    else:
                        prog = (opt_step - warmup) / max(1, total_opt_steps - warmup)
                        lr_now = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * min(1.0, prog))))
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now
                    optimizer.step()
                    optimizer.zero_grad()
                    opt_step += 1

                if ep_n % 30 == 0 or ep_n == len(order):
                    el = (time.perf_counter() - t_start) / 60.0
                    print(
                        f"  Epoch {epoch}/{args.epochs} | pair {ep_n:3d}/{len(order)} | "
                        f"sft={ep_sft/ep_n:.4f} or={ep_or/ep_n:.4f} margin={ep_m/ep_n:+.2f} "
                        f"acc={100*ep_acc/ep_n:5.1f}% | elapsed={el:.1f}m",
                        flush=True,
                    )

            del cached_chunk
            gc.collect()

        # Save checkpoint at end of each epoch
        OUT_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(OUT_ADAPTER_DIR)
        tokenizer.save_pretrained(OUT_ADAPTER_DIR)
        print(f"Saved Epoch {epoch} checkpoint -> {OUT_ADAPTER_DIR}", flush=True)

    print(f"Finished Adapter B training -> {OUT_ADAPTER_DIR} (total train {(time.perf_counter()-t_start)/60:.1f}m)", flush=True)

    del model, base_model, optimizer, sys_caches
    gc.collect()

    _package_wise_ft_gguf(args.wise_ft)


if __name__ == "__main__":
    main()
