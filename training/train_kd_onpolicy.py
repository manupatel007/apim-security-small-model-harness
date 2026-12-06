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
STAGE3_ADAPTER = Path("models/work/apim-0.5b-v3-orpo-adapter")
KD_JSON = Path("training/data/teacher_1.5b_kd.json")
ONPOLICY_JSONL = Path("training/data/onpolicy_orpo_pairs.jsonl")
STAGE4_ADAPTER = Path("models/work/apim-0.5b-v4-kd-adapter")

EPOCHS = 2
LR = 1.0e-4
KD_TEMP = 1.5
LAMBDA_OR = 0.35
GRAD_ACCUM = 2
MAX_SEQ_LEN = 640


def _tokenize_prompt_and_comp(tokenizer, system: str, prompt: str, completion: str) -> tuple[list[int], int]:
    msgs_p = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    msgs_f = msgs_p + [{"role": "assistant", "content": completion}]
    p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
    if len(f_ids) > MAX_SEQ_LEN:
        c_ids = f_ids[len(p_ids) :]
        keep_p = max(64, MAX_SEQ_LEN - len(c_ids))
        f_ids = p_ids[:keep_p] + c_ids
        p_len = keep_p
    else:
        p_len = len(p_ids)
    return f_ids, p_len


def _run_bottom_half(qwen, ids: list[int]) -> torch.Tensor:
    x = torch.tensor([ids], dtype=torch.long)
    seq = x.shape[1]
    pos_ids = torch.arange(seq).unsqueeze(0)
    h = qwen.embed_tokens(x)
    pos_emb = qwen.rotary_emb(h, pos_ids)
    causal_mask = torch.triu(torch.full((1, 1, seq, seq), float("-inf")), diagonal=1)
    for layer in qwen.layers[:12]:
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb)
    return h.to(torch.float16).contiguous()


def _run_top_half_logits(qwen, lm_head, h_bot_fp16: torch.Tensor, prompt_len: int) -> torch.Tensor:
    h = h_bot_fp16.float()
    seq = h.shape[1]
    pos_ids = torch.arange(seq).unsqueeze(0)
    pos_emb = qwen.rotary_emb(h, pos_ids)
    causal_mask = torch.triu(torch.full((1, 1, seq, seq), float("-inf")), diagonal=1)
    for layer in qwen.layers[12:]:
        h = layer(h, attention_mask=causal_mask, position_embeddings=pos_emb)
    h_comp = qwen.norm(h[:, prompt_len - 1 : -1, :])
    return lm_head(h_comp).squeeze(0)  # [comp_len, vocab]


def _jsd_top_k_kd_loss(
    student_logits: torch.Tensor,
    target_ids: torch.Tensor,
    top_ids_list: list[list[int]],
    top_lps_list: list[list[float]],
    temp: float = 1.5,
) -> torch.Tensor:
    """Generalized Knowledge Distillation (ICLR 2024): Symmetric JSD over Top-16 Teacher support + CE anchor."""
    n_steps = min(student_logits.shape[0], len(top_ids_list))
    if n_steps == 0:
        return student_logits.sum() * 0.0

    # Small CE anchor on exact teacher token sequence
    ce = F.cross_entropy(student_logits[:n_steps], target_ids[:n_steps])

    jsd_terms: list[torch.Tensor] = []
    for t in range(n_steps):
        t_ids = torch.tensor(top_ids_list[t], dtype=torch.long)
        t_lps = torch.tensor(top_lps_list[t], dtype=torch.float32)
        # Teacher probability distribution over Top-K support at temperature T
        p_t = F.softmax(t_lps / temp, dim=-1)
        # Student logits gathered on exact same Top-K teacher token IDs
        s_logits_k = student_logits[t].index_select(0, t_ids) / temp
        log_p_s = F.log_softmax(s_logits_k, dim=-1)
        p_s = log_p_s.exp()

        # Mixture M = 0.5 * (P_t + P_s) -> JSD = 0.5 * KL(P_t || M) + 0.5 * KL(P_s || M)
        m = (0.5 * (p_t + p_s)).clamp(min=1e-7)
        log_m = m.log()
        kl_tm = (p_t * (p_t.clamp(min=1e-7).log() - log_m)).sum()
        kl_sm = (p_s * (log_p_s - log_m)).sum()
        jsd_terms.append(0.5 * (kl_tm + kl_sm))

    jsd = torch.stack(jsd_terms).mean() * (temp * temp)
    return 0.70 * jsd + 0.30 * ce


def _orpo_loss(w_lp: torch.Tensor, l_lp: torch.Tensor, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    sft = -w_lp
    log_odds_w = w_lp - torch.log1p(-torch.exp(w_lp.clamp(max=-1e-5)))
    log_odds_l = l_lp - torch.log1p(-torch.exp(l_lp.clamp(max=-1e-5)))
    margin = log_odds_w - log_odds_l
    or_loss = -F.logsigmoid(margin)
    return sft + lam * or_loss, margin


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(2027)
    t0 = time.perf_counter()

    print(f"[1/4] Loading Stage-3 ORPO adapter ({STAGE3_ADAPTER}) for White-Box KD + On-Policy ORPO...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, STAGE3_ADAPTER, is_trainable=True)
    model.print_trainable_parameters()

    qwen = model.base_model.model.model
    lm_head = model.base_model.model.lm_head

    # Load verified 1.5B teacher logit trajectories + live on-policy ORPO pairs (all 16 live mistakes + 12 hardened)
    kd_raw = json.loads(KD_JSON.read_text(encoding="utf-8"))
    op_raw = [json.loads(line) for line in ONPOLICY_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
    live_mistakes = [r for r in op_raw if r.get("is_onpolicy_mistake")]
    hardened_pairs = [r for r in op_raw if '"contextual_threats": []' in r["chosen"]][:12]
    selected_orpo = live_mistakes + hardened_pairs

    print(
        f"[2/4] Precomputing frozen bottom-half cache ({len(kd_raw)} 1.5B-KD trajectories + {len(selected_orpo)} On-Policy ORPO pairs)...",
        flush=True,
    )
    t_cache = time.perf_counter()
    tasks: list[dict] = []

    model.eval()
    with torch.no_grad():
        # Cache White-Box 1.5B KD items using EXACT teacher token IDs from llama-server!
        for rec in kd_raw:
            msgs_p = [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["prompt"]}]
            p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
            p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
            t_toks = [int(s["tok_id"]) for s in rec["steps"]]
            top_ids_list = [s["top_ids"] for s in rec["steps"]]
            top_lps_list = [s["top_lps"] for s in rec["steps"]]

            full_ids = p_ids + t_toks
            if len(full_ids) > MAX_SEQ_LEN:
                keep_p = max(64, MAX_SEQ_LEN - len(t_toks))
                full_ids = p_ids[:keep_p] + t_toks
                p_len = keep_p
            else:
                p_len = len(p_ids)

            if len(t_toks) < 5:
                continue
            tasks.append(
                {
                    "kind": "kd",
                    "h": _run_bottom_half(qwen, full_ids),
                    "plen": p_len,
                    "targets": torch.tensor(t_toks, dtype=torch.long),
                    "top_ids": top_ids_list,
                    "top_lps": top_lps_list,
                }
            )

        # Cache On-Policy ORPO pairs
        for r in selected_orpo:
            w_ids, w_plen = _tokenize_prompt_and_comp(tokenizer, r["system"], r["prompt"], r["chosen"])
            l_ids, l_plen = _tokenize_prompt_and_comp(tokenizer, r["system"], r["prompt"], r["rejected"])
            tasks.append(
                {
                    "kind": "orpo",
                    "w_h": _run_bottom_half(qwen, w_ids),
                    "w_plen": w_plen,
                    "w_targets": torch.tensor(w_ids[w_plen:], dtype=torch.long),
                    "l_h": _run_bottom_half(qwen, l_ids),
                    "l_plen": l_plen,
                    "l_targets": torch.tensor(l_ids[l_plen:], dtype=torch.long),
                }
            )

    print(f"      Cached {len(tasks)} joint KD+ORPO tasks in {time.perf_counter() - t_cache:.1f}s!", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    total_opt_steps = math.ceil((len(tasks) * EPOCHS) / GRAD_ACCUM)
    warmup_steps = max(2, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    print(f"[3/4] Running Joint White-Box 1.5B JSD-KD + On-Policy ORPO ({EPOCHS} epochs, {len(tasks)} tasks)...", flush=True)
    model.train()
    gen = torch.Generator().manual_seed(2027)

    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(tasks), generator=gen).tolist()
        kd_losses: list[float] = []
        orpo_losses: list[float] = []
        orpo_margins: list[float] = []
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for idx, t_idx in enumerate(perm, start=1):
            item = tasks[t_idx]
            if item["kind"] == "kd":
                s_logits = _run_top_half_logits(qwen, lm_head, item["h"], item["plen"])
                loss = _jsd_top_k_kd_loss(s_logits, item["targets"], item["top_ids"], item["top_lps"], temp=KD_TEMP)
                kd_losses.append(loss.item())
            else:
                w_logits = _run_top_half_logits(qwen, lm_head, item["w_h"], item["w_plen"])
                l_logits = _run_top_half_logits(qwen, lm_head, item["l_h"], item["l_plen"])
                w_lp = F.log_softmax(w_logits, dim=-1).gather(-1, item["w_targets"].unsqueeze(-1)).squeeze(-1).mean()
                l_lp = F.log_softmax(l_logits, dim=-1).gather(-1, item["l_targets"].unsqueeze(-1)).squeeze(-1).mean()
                loss, margin = _orpo_loss(w_lp, l_lp, LAMBDA_OR)
                orpo_losses.append(loss.item())
                orpo_margins.append(margin.item())

            (loss / GRAD_ACCUM).backward()

            if idx % GRAD_ACCUM == 0 or idx == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 12 == 0 or idx == len(perm):
                elapsed = time.perf_counter() - ep_t0
                sec_per = elapsed / idx
                rem = (EPOCHS - epoch) * len(perm) + (len(perm) - idx)
                avg_kd = sum(kd_losses) / max(1, len(kd_losses))
                avg_or = sum(orpo_losses) / max(1, len(orpo_losses))
                avg_mg = sum(orpo_margins) / max(1, len(orpo_margins))
                print(
                    f"      Epoch {epoch}/{EPOCHS} | task {idx:2d}/{len(perm)} | "
                    f"kd_jsd={avg_kd:.4f} orpo={avg_or:.4f} margin={avg_mg:+.2f} | "
                    f"{sec_per:.1f}s/task | ETA={rem * sec_per / 60:.1f}m",
                    flush=True,
                )

    print(f"[4/4] Saving Stage-4 White-Box KD + On-Policy ORPO adapter -> {STAGE4_ADAPTER}", flush=True)
    STAGE4_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(STAGE4_ADAPTER)
    tokenizer.save_pretrained(STAGE4_ADAPTER)
    del optimizer, scheduler, tasks, model, base_model
    gc.collect()
    print(f"Done! Stage-4 finished in {(time.perf_counter() - t0) / 60:.1f} min -> {STAGE4_ADAPTER}", flush=True)


if __name__ == "__main__":
    main()
