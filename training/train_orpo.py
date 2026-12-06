from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
STAGE2_ADAPTER = Path("models/work/apim-0.5b-v2-adapter")
ORPO_JSONL = Path("training/data/orpo_pairs.jsonl")
ORPO_ADAPTER = Path("models/work/apim-0.5b-v3-orpo-adapter")
ORPO_MERGED = Path("models/work/apim-0.5b-v3-orpo-merged")

EPOCHS = 2
LR = 1.5e-4
LAMBDA_OR = 0.30  # Strong odds-ratio preference alignment against API7 collapse & 1-threat omissions
GRAD_ACCUM = 2
MAX_SEQ_LEN = 640
WISE_FT_ALPHA = 0.94


def _tokenize_completion(tokenizer, system: str, prompt: str, completion: str) -> tuple[list[int], int]:
    msgs_prompt = [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ]
    msgs_full = msgs_prompt + [{"role": "assistant", "content": completion}]
    prompt_str = tokenizer.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    full_str = tokenizer.apply_chat_template(msgs_full, tokenize=False, add_generation_prompt=False)
    prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
    if len(full_ids) > MAX_SEQ_LEN:
        comp_ids = full_ids[len(prompt_ids) :]
        keep_prompt = max(64, MAX_SEQ_LEN - len(comp_ids))
        full_ids = prompt_ids[:keep_prompt] + comp_ids
        prompt_len = keep_prompt
    else:
        prompt_len = len(prompt_ids)
    return full_ids, prompt_len


def _run_top_half_logp(
    qwen,
    lm_head,
    h_bot_fp16: torch.Tensor,
    target_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """Bit-for-bit exact upper-half forward (layers 12..23) + completion-sliced lm_head mean log-prob."""
    h = h_bot_fp16.float()
    seq = h.shape[1]
    pos_ids = torch.arange(seq).unsqueeze(0)
    pos_emb = qwen.rotary_emb(h, pos_ids)
    causal_mask = torch.triu(torch.full((1, 1, seq, seq), float("-inf")), diagonal=1)

    for layer in qwen.layers[12:]:
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb)

    # Slice ONLY completion positions [prompt_len-1 .. seq-2] predicting target_ids [prompt_len .. seq-1]
    h_comp = qwen.norm(h[:, prompt_len - 1 : -1, :])
    logits = lm_head(h_comp)  # [1, comp_len, vocab]
    log_probs = F.log_softmax(logits, dim=-1)
    token_lp = log_probs.gather(-1, target_ids.unsqueeze(0).unsqueeze(-1)).squeeze(-1).squeeze(0)
    return token_lp.mean()


def _orpo_loss(chosen_lp: torch.Tensor, rejected_lp: torch.Tensor, lam: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ORPO objective (Hong et al., EMNLP 2024): L_SFT + lam * L_OR."""
    sft_loss = -chosen_lp
    log_odds_w = chosen_lp - torch.log1p(-torch.exp(chosen_lp.clamp(max=-1e-5)))
    log_odds_l = rejected_lp - torch.log1p(-torch.exp(rejected_lp.clamp(max=-1e-5)))
    margin = log_odds_w - log_odds_l
    or_loss = -F.logsigmoid(margin)
    return sft_loss + lam * or_loss, sft_loss, margin


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    t0 = time.perf_counter()

    print(f"[1/5] Loading Stage-2 Surgical LoRA ({STAGE2_ADAPTER}) on {BASE_MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, STAGE2_ADAPTER, is_trainable=True)
    model.print_trainable_parameters()

    qwen = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    # Precompute frozen layers 0..11 hidden states ONCE in float16 (~100 MB total for 94 sequences!)
    rows = [json.loads(line) for line in ORPO_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"[2/5] Precomputing frozen bottom-half (layers 0..11) cache for {len(rows)} ORPO pairs...", flush=True)
    t_cache = time.perf_counter()
    cached_pairs: list[dict] = []

    model.eval()
    with torch.no_grad():
        for r in rows:
            pair_entry: dict = {}
            for side in ("chosen", "rejected"):
                ids, p_len = _tokenize_completion(tokenizer, r["system"], r["prompt"], r[side])
                x = torch.tensor([ids], dtype=torch.long)
                seq = x.shape[1]
                pos_ids = torch.arange(seq).unsqueeze(0)
                h = qwen.embed_tokens(x)
                pos_emb = qwen.rotary_emb(h, pos_ids)
                causal_mask = torch.triu(torch.full((1, 1, seq, seq), float("-inf")), diagonal=1)
                for layer in qwen.layers[:12]:
                    h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb)
                pair_entry[f"{side}_h"] = h.to(torch.float16).contiguous()
                pair_entry[f"{side}_targets"] = torch.tensor(ids[p_len:], dtype=torch.long)
                pair_entry[f"{side}_plen"] = p_len
            cached_pairs.append(pair_entry)

    print(f"      Cached {len(cached_pairs)} pairs in {time.perf_counter() - t_cache:.1f}s!", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    total_opt_steps = math.ceil((len(cached_pairs) * EPOCHS) / GRAD_ACCUM)
    warmup_steps = max(2, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(
        f"[3/5] Running Exact ORPO Preference Alignment ({EPOCHS} epochs, {len(cached_pairs)} pairs, lambda={LAMBDA_OR})...",
        flush=True,
    )
    model.train()
    gen = torch.Generator().manual_seed(2026)

    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(cached_pairs), generator=gen).tolist()
        ep_loss = 0.0
        ep_sft = 0.0
        ep_margin = 0.0
        ep_hits = 0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for idx, p_idx in enumerate(perm, start=1):
            p = cached_pairs[p_idx]
            w_lp = _run_top_half_logp(qwen, lm_head, p["chosen_h"], p["chosen_targets"], p["chosen_plen"])
            l_lp = _run_top_half_logp(qwen, lm_head, p["rejected_h"], p["rejected_targets"], p["rejected_plen"])
            loss, sft_l, margin = _orpo_loss(w_lp, l_lp, LAMBDA_OR)

            (loss / GRAD_ACCUM).backward()
            ep_loss += loss.item()
            ep_sft += sft_l.item()
            ep_margin += margin.item()
            if margin.item() > 0.0:
                ep_hits += 1

            if idx % GRAD_ACCUM == 0 or idx == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 10 == 0 or idx == len(perm):
                elapsed = time.perf_counter() - ep_t0
                sec_per_pair = elapsed / idx
                rem_pairs = (EPOCHS - epoch) * len(perm) + (len(perm) - idx)
                print(
                    f"      Epoch {epoch}/{EPOCHS} | pair {idx:2d}/{len(perm)} | "
                    f"loss={ep_loss / idx:.4f} sft={ep_sft / idx:.4f} margin={ep_margin / idx:+.2f} "
                    f"pref_acc={100.0 * ep_hits / idx:.1f}% | "
                    f"{sec_per_pair:.1f}s/pair | ETA={rem_pairs * sec_per_pair / 60:.1f}m",
                    flush=True,
                )

    print(f"[4/5] Saving ORPO adapter -> {ORPO_ADAPTER}", flush=True)
    ORPO_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ORPO_ADAPTER)
    tokenizer.save_pretrained(ORPO_ADAPTER)
    del optimizer, scheduler, cached_pairs
    gc.collect()

    print(f"[5/5] Merging ORPO + WiSE-FT interpolation (alpha={WISE_FT_ALPHA}) -> {ORPO_MERGED}", flush=True)
    merged = model.merge_and_unload()
    del model
    gc.collect()
    merged = merged.to(torch.float16)
    gc.collect()

    if WISE_FT_ALPHA < 1.0:
        ref_base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        with torch.no_grad():
            ref_sd = ref_base.state_dict()
            for name, param in merged.named_parameters():
                if name in ref_sd:
                    param.data.mul_(WISE_FT_ALPHA).add_(ref_sd[name], alpha=(1.0 - WISE_FT_ALPHA))
        del ref_base
        gc.collect()

    ORPO_MERGED.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(ORPO_MERGED, safe_serialization=True)
    tokenizer.save_pretrained(ORPO_MERGED)
    print(f"Done! ORPO finished in {(time.perf_counter() - t0) / 60:.1f} min -> {ORPO_MERGED}", flush=True)


if __name__ == "__main__":
    main()
