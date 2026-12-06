from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
TRAIN_JSONL = Path("training/data/train.jsonl")
ADAPTER_DIR = Path("models/work/apim-0.5b-surgical-lora-adapter")
MERGED_DIR = Path("models/work/apim-0.5b-surgical-lora-merged")

# Surgical upper-half LoRA (layers 12..23) tuned for CPU AVX2 float32 speed (~8.8s/ex -> ~18-22 min total)
MAX_EXAMPLES = 72
EPOCHS = 2
LR = 3.0e-4
GRAD_ACCUM = 4
MAX_SEQ_LEN = 640
WISE_FT_ALPHA = 0.90  # Task-vector weight interpolation: 90% fine-tuned + 10% base


def _load_tokenized_examples(tokenizer, path: Path, limit: int) -> list[dict[str, torch.Tensor]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Keep balanced subset (approx 30% hardened near-misses + 70% diverse vulnerable)
    hardened = [r for r in rows if '"contextual_threats": []' in r["messages"][2]["content"]]
    vulnerable = [r for r in rows if '"contextual_threats": []' not in r["messages"][2]["content"]]
    n_hard = min(len(hardened), max(18, int(limit * 0.30)))
    n_vuln = min(len(vulnerable), limit - n_hard)
    selected = hardened[:n_hard] + vulnerable[:n_vuln]

    samples: list[dict[str, torch.Tensor]] = []
    for row in selected:
        msgs = row["messages"]
        prompt_only = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

        prompt_ids = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > MAX_SEQ_LEN:
            # Truncate middle of user prompt if ever over budget, keeping completion intact
            comp_ids = full_ids[len(prompt_ids) :]
            keep_prompt = max(64, MAX_SEQ_LEN - len(comp_ids))
            full_ids = prompt_ids[:keep_prompt] + comp_ids
            prompt_len = keep_prompt
        else:
            prompt_len = len(prompt_ids)

        # Completion-only loss masking: ignore system+user prompt tokens (-100)
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        if all(x == -100 for x in labels):
            continue

        samples.append(
            {
                "input_ids": torch.tensor([full_ids], dtype=torch.long),
                "labels": torch.tensor([labels], dtype=torch.long),
            }
        )
    return samples


def main() -> None:
    torch.set_num_threads(8)
    torch.manual_seed(42)

    print(f"[1/5] Loading tokenizer & base model: {BASE_MODEL_ID} (float32 AVX2 CPU)...", flush=True)
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = _load_tokenized_examples(tokenizer, TRAIN_JSONL, MAX_EXAMPLES)
    avg_len = sum(s["input_ids"].shape[1] for s in samples) / len(samples)
    print(f"      Selected {len(samples)} balanced examples (avg seq len: {avg_len:.0f} tokens).", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False

    print("[2/5] Attaching Surgical Upper-Half LoRA (layers 12..23, r=12, alpha=24)...", flush=True)
    lora_cfg = LoraConfig(
        r=12,
        lora_alpha=24,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        layers_to_transform=list(range(12, 24)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    total_opt_steps = math.ceil((len(samples) * EPOCHS) / GRAD_ACCUM)
    warmup_steps = max(2, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.02)

    print(
        f"[3/5] Training Surgical LoRA for {EPOCHS} epochs ({len(samples)} ex, grad_accum={GRAD_ACCUM}, {total_opt_steps} opt steps)...",
        flush=True,
    )
    model.train()
    gen = torch.Generator().manual_seed(42)

    for epoch in range(1, EPOCHS + 1):
        perm = torch.randperm(len(samples), generator=gen).tolist()
        ep_loss = 0.0
        ep_t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        for idx, sample_idx in enumerate(perm, start=1):
            batch = samples[sample_idx]
            out = model(input_ids=batch["input_ids"])
            logits = out.logits[:, :-1, :].contiguous()
            labels = batch["labels"][:, 1:].contiguous()
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            (loss / GRAD_ACCUM).backward()
            ep_loss += loss.item()

            if idx % GRAD_ACCUM == 0 or idx == len(perm):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx % 12 == 0 or idx == len(perm):
                elapsed = time.perf_counter() - ep_t0
                sec_per_ex = elapsed / idx
                rem_ex = (EPOCHS - epoch) * len(perm) + (len(perm) - idx)
                print(
                    f"      Epoch {epoch}/{EPOCHS} | ex {idx:3d}/{len(perm)} | "
                    f"avg_loss={ep_loss / idx:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"{sec_per_ex:.2f}s/ex | ETA={rem_ex * sec_per_ex / 60:.1f}m",
                    flush=True,
                )

    print(f"[4/5] Saving Surgical LoRA adapter -> {ADAPTER_DIR}", flush=True)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER_DIR)
    tokenizer.save_pretrained(ADAPTER_DIR)
    del optimizer, scheduler, samples
    gc.collect()

    print(f"[5/5] Merging LoRA + WiSE-FT weight interpolation (alpha={WISE_FT_ALPHA}) -> {MERGED_DIR}", flush=True)
    merged = model.merge_and_unload()
    del model
    gc.collect()

    # Cast to float16 first (~990 MB) before loading base ref (~990 MB) so peak RAM stays <= 2.2 GB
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

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    print(f"Done! Total time: {(time.perf_counter() - t0) / 60:.1f} min -> {MERGED_DIR}", flush=True)


if __name__ == "__main__":
    main()
