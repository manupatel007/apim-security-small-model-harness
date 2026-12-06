from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
STAGE1_ADAPTER = Path("models/work/apim-0.5b-surgical-lora-adapter")
STAGE2_JSONL = Path("training/data/train_stage2.jsonl")
STAGE2_ADAPTER = Path("models/work/apim-0.5b-v2-adapter")
STAGE2_MERGED = Path("models/work/apim-0.5b-v2-merged")

EPOCHS = 3
LR = 2.5e-4
GRAD_ACCUM = 2
MAX_SEQ_LEN = 660
WISE_FT_ALPHA = 0.92


def _load_examples(tokenizer, path: Path) -> list[dict[str, torch.Tensor]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples: list[dict[str, torch.Tensor]] = []
    for row in rows:
        msgs = row["messages"]
        prompt_only = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tokenizer(prompt_only, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > MAX_SEQ_LEN:
            comp_ids = full_ids[len(prompt_ids) :]
            keep_prompt = max(64, MAX_SEQ_LEN - len(comp_ids))
            full_ids = prompt_ids[:keep_prompt] + comp_ids
            prompt_len = keep_prompt
        else:
            prompt_len = len(prompt_ids)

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
    torch.manual_seed(101)
    t0 = time.perf_counter()

    print(f"[1/4] Resuming from Stage-1 adapter {STAGE1_ADAPTER} on {BASE_MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = _load_examples(tokenizer, STAGE2_JSONL)
    avg_len = sum(s["input_ids"].shape[1] for s in samples) / len(samples)
    print(f"      Loaded {len(samples)} Stage-2 examples (avg seq len: {avg_len:.0f} tokens).", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    model = PeftModel.from_pretrained(base_model, STAGE1_ADAPTER, is_trainable=True)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=0.01,
    )
    total_opt_steps = math.ceil((len(samples) * EPOCHS) / GRAD_ACCUM)
    warmup_steps = max(3, int(0.10 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.01)

    print(
        f"[2/4] Stage-2 Multi-Threat & OWASP Precision Training ({EPOCHS} epochs, {len(samples)} ex, {total_opt_steps} opt steps)...",
        flush=True,
    )
    model.train()
    gen = torch.Generator().manual_seed(101)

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

            if idx % 15 == 0 or idx == len(perm):
                elapsed = time.perf_counter() - ep_t0
                sec_per_ex = elapsed / idx
                rem_ex = (EPOCHS - epoch) * len(perm) + (len(perm) - idx)
                print(
                    f"      Epoch {epoch}/{EPOCHS} | ex {idx:2d}/{len(perm)} | "
                    f"avg_loss={ep_loss / idx:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"{sec_per_ex:.2f}s/ex | ETA={rem_ex * sec_per_ex / 60:.1f}m",
                    flush=True,
                )

    print(f"[3/4] Saving Stage-2 adapter -> {STAGE2_ADAPTER}", flush=True)
    STAGE2_ADAPTER.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(STAGE2_ADAPTER)
    tokenizer.save_pretrained(STAGE2_ADAPTER)
    del optimizer, scheduler, samples
    gc.collect()

    print(f"[4/4] Merging + WiSE-FT interpolation (alpha={WISE_FT_ALPHA}) -> {STAGE2_MERGED}", flush=True)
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

    STAGE2_MERGED.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(STAGE2_MERGED, safe_serialization=True)
    tokenizer.save_pretrained(STAGE2_MERGED)
    print(f"Done! Stage-2 finished in {(time.perf_counter() - t0) / 60:.1f} min -> {STAGE2_MERGED}", flush=True)


if __name__ == "__main__":
    main()
