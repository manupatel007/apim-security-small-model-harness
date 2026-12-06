"""CUDA-optimized Full-2K ORPO Trainer for Kaggle / Colab T4/P100/L4 GPUs.

Trains TWO strictly non-overwriting upgraded 0.5B models:
  1. --task auditor  -> apim-auditor-0.5b-v6-orpo2k-full
     Full 2,000 zero-leakage ORPO pairs, upper-16 layers (8..23), r=16, alpha=32,
     MAX_SEQ_LEN=1024, fp16 base + fp32 LoRA + fp32 ORPO logits + WiSE-FT merge.
  2. --task planner  -> apim-planner-triage-0.5b-v3-orpo-full
     Warm-started from v6-orpo2k-full merged weights (transfer learning!),
     rebalanced hardened_*/PLAN ratio (~15% instead of 28%), full ~1,890 pairs,
     Reasoning-First GBNF schemas + WiSE-FT merge.

Safety: Writes ONLY to models/gpu_runs/<run-name>/ — NEVER touches existing v5 or v2 files.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"


def load_pairs(
    jsonl_path: Path,
    *,
    task: str,
    max_pairs: int | None = None,
    max_hardened_per_archetype: int = 45,
    seed: int = 42,
) -> list[dict[str, Any]]:
    raw = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rng = random.Random(seed)

    if task == "planner":
        # Rebalance PLAN hardened_* archetypes (~15% hardened) so cold/warm planner
        # never develops conservative HARDENED default bias while preserving ALL triage pairs.
        by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in raw:
            by_bucket[(row.get("task", "PLAN"), row.get("archetype", "misc"))].append(row)

        balanced: list[dict[str, Any]] = []
        for (t_name, arch), items in sorted(by_bucket.items()):
            rng.shuffle(items)
            if t_name == "PLAN" and arch.startswith("hardened_"):
                balanced.extend(items[:max_hardened_per_archetype])
            else:
                balanced.extend(items)
        rng.shuffle(balanced)
        pairs = balanced
    else:
        rng.shuffle(raw)
        pairs = raw

    if max_pairs is not None and max_pairs > 0 and max_pairs < len(pairs):
        # Stratified downsample if user requests smaller run
        buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pairs:
            key = f"{row.get('task', 'AUD')}::{row.get('archetype', 'misc')}"
            buckets[key].append(row)
        out: list[dict[str, Any]] = []
        keys = sorted(buckets.keys())
        idx = 0
        while len(out) < max_pairs:
            added = False
            for k in keys:
                if idx < len(buckets[k]) and len(out) < max_pairs:
                    out.append(buckets[k][idx])
                    added = True
            if not added:
                break
            idx += 1
        rng.shuffle(out)
        pairs = out

    return pairs


def encode_pair(
    tokenizer: Any,
    row: dict[str, Any],
    max_seq_len: int,
) -> dict[str, torch.Tensor] | None:
    prompt_msgs = [
        {"role": "system", "content": row["system"]},
        {"role": "user", "content": row["prompt"]},
    ]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    eos = tokenizer.eos_token or "<|im_end|>"
    chosen_ids = tokenizer(row["chosen"] + eos, add_special_tokens=False)["input_ids"]
    rejected_ids = tokenizer(row["rejected"] + eos, add_special_tokens=False)["input_ids"]

    # Reserve enough budget so completion is NEVER truncated
    max_resp = max(len(chosen_ids), len(rejected_ids))
    max_prompt = max_seq_len - max_resp
    if max_prompt < 64:
        return None
    if len(prompt_ids) > max_prompt:
        prompt_ids = prompt_ids[:max_prompt]

    c_ids = (prompt_ids + chosen_ids)[:max_seq_len]
    r_ids = (prompt_ids + rejected_ids)[:max_seq_len]
    p_len = len(prompt_ids)
    if len(c_ids) <= p_len + 2 or len(r_ids) <= p_len + 2:
        return None

    return {
        "c_ids": torch.tensor([c_ids], dtype=torch.long),
        "r_ids": torch.tensor([r_ids], dtype=torch.long),
        "p_len": p_len,
    }


def _avg_logp_fp32(model: Any, input_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Compute mean response token log-prob in fp32 for NaN-free ORPO odds ratios."""
    out = model(input_ids=input_ids, use_cache=False)
    # Slice logits to response positions BEFORE upcasting to fp32 (saves VRAM!)
    resp_logits = out.logits[:, prompt_len - 1 : -1, :].float()
    resp_targets = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    token_lp = log_probs.gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)
    return token_lp.mean()


def wise_ft_merge_and_save(
    base_model_id_or_path: str,
    adapter_dir: Path,
    merged_out_dir: Path,
    wise_alpha: float = 0.95,
) -> None:
    """Merge LoRA adapter with WiSE-FT interpolation (alpha * FT + (1-alpha) * base) in fp16."""
    print(f"\n[Merge] WiSE-FT merge (alpha={wise_alpha}) -> {merged_out_dir}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id_or_path)
    base_ft = AutoModelForCausalLM.from_pretrained(
        base_model_id_or_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    ft_model = PeftModel.from_pretrained(base_ft, str(adapter_dir))
    merged = ft_model.merge_and_unload()

    if 0.0 < wise_alpha < 1.0:
        base_ref = AutoModelForCausalLM.from_pretrained(
            base_model_id_or_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        with torch.no_grad():
            ref_sd = base_ref.state_dict()
            for name, param in merged.named_parameters():
                if name in ref_sd:
                    param.data.mul_(wise_alpha).add_(ref_sd[name].to(param.dtype), alpha=(1.0 - wise_alpha))
        del base_ref
        gc.collect()

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out_dir))
    del merged, ft_model, base_ft
    gc.collect()
    print(f"[Merge] Saved merged HF checkpoint -> {merged_out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="CUDA GPU Full-2K ORPO Trainer (non-overwriting v6 / v3)")
    parser.add_argument("--task", choices=["auditor", "planner"], required=True)
    parser.add_argument("--dataset", type=Path, default=None, help="Path to ORPO JSONL dataset")
    parser.add_argument(
        "--base-model-path",
        default=DEFAULT_BASE_MODEL,
        help="HF model ID or local merged checkpoint path (use v6 merged path to warm-start planner v3!)",
    )
    parser.add_argument("--run-name", default=None, help="Output folder name under models/gpu_runs/")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--orpo-beta", type=float, default=0.10)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--start-layer", type=int, default=8, help="First transformer layer to attach LoRA (0..23)")
    parser.add_argument("--wise-alpha", type=float, default=0.95)
    parser.add_argument("--max-pairs", type=int, default=0, help="0 = use all pairs")
    parser.add_argument("--max-hardened-per-arch", type=int, default=45)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Verify dataset loading & tokenization only")
    args = parser.parse_args()

    dataset_path = args.dataset or (
        ROOT / "training" / "data" / ("orpo_2k_pairs.jsonl" if args.task == "auditor" else "planner_triage_2k_orpo.jsonl")
    )
    run_name = args.run_name or (
        "apim-auditor-0.5b-v6-orpo2k-full" if args.task == "auditor" else "apim-planner-triage-0.5b-v3-orpo-full"
    )
    if any(protected in run_name for protected in ("v5-orpo2k", "v2-orpo")):
        raise ValueError(f"Refusing to use protected release name '{run_name}' — pick a new versioned run name!")

    out_root = ROOT / "models" / "gpu_runs" / run_name
    adapter_dir = out_root / "lora_adapter"
    merged_dir = out_root / "merged_hf"

    pairs = load_pairs(
        dataset_path,
        task=args.task,
        max_pairs=(args.max_pairs if args.max_pairs > 0 else None),
        max_hardened_per_archetype=args.max_hardened_per_arch,
        seed=args.seed,
    )
    print(f"=== GPU Full-2K ORPO [{args.task.upper()}] -> {run_name} ===", flush=True)
    print(f"  Base model : {args.base_model_path}", flush=True)
    print(f"  Dataset    : {dataset_path} ({len(pairs)} pairs selected)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    encoded = []
    skipped = 0
    for row in pairs:
        item = encode_pair(tokenizer, row, args.max_seq_len)
        if item is None:
            skipped += 1
        else:
            encoded.append(item)
    print(f"  Encoded    : {len(encoded)} valid pairs (skipped {skipped}, max_seq_len={args.max_seq_len})", flush=True)

    if args.dry_run:
        max_c = max(e["c_ids"].shape[1] for e in encoded)
        max_r = max(e["r_ids"].shape[1] for e in encoded)
        print(f"  [DRY RUN OK] max chosen len={max_c}, max rejected len={max_r}", flush=True)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    print(f"  Device     : {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})", flush=True)

    torch.manual_seed(args.seed)
    base_dtype = torch.float16 if use_cuda else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        torch_dtype=base_dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    base_model.config.use_cache = False
    if use_cuda:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    num_layers = base_model.config.num_hidden_layers
    target_layers = list(range(args.start_layer, num_layers))
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        layers_to_transform=target_layers,
    )
    model = get_peft_model(base_model, lora_cfg)
    # Keep trainable LoRA weights strictly in fp32 for rock-solid AdamW stability on T4
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    total_opt_steps = max(1, math.ceil(len(encoded) / args.grad_accum) * args.epochs)
    warmup_steps = max(1, int(0.06 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.08, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    rng = random.Random(args.seed)

    t0 = time.perf_counter()
    model.train()
    opt_step = 0

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(encoded)
        ep_sft = ep_or = ep_margin = 0.0
        ep_wins = 0
        optimizer.zero_grad(set_to_none=True)

        for i, ex in enumerate(encoded, 1):
            c_ids = ex["c_ids"].to(device, non_blocking=True)
            r_ids = ex["r_ids"].to(device, non_blocking=True)
            p_len = ex["p_len"]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_cuda):
                lp_c = _avg_logp_fp32(model, c_ids, p_len)
                lp_r = _avg_logp_fp32(model, r_ids, p_len)

            # Pure fp32 ORPO loss (zero fp16 underflow/NaN risk)
            sft_loss = -lp_c
            log_odds_c = lp_c - torch.log1p(-torch.exp(lp_c.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
            log_odds_r = lp_r - torch.log1p(-torch.exp(lp_r.clamp(max=-1e-5)).clamp(max=1.0 - 1e-6))
            log_odds_ratio = log_odds_c - log_odds_r
            or_loss = -F.logsigmoid(log_odds_ratio)
            loss = (sft_loss + args.orpo_beta * or_loss) / args.grad_accum
            loss.backward()

            ep_sft += float(sft_loss.detach().cpu())
            ep_or += float(or_loss.detach().cpu())
            margin = float(log_odds_ratio.detach().cpu())
            ep_margin += margin
            if margin > 0.0:
                ep_wins += 1

            if i % args.grad_accum == 0 or i == len(encoded):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

            if i % 100 == 0 or i == len(encoded):
                elapsed = time.perf_counter() - t0
                print(
                    f"  [Ep {epoch}/{args.epochs} | {i:4d}/{len(encoded)}] "
                    f"sft={ep_sft/i:.4f} or={ep_or/i:.4f} margin={ep_margin/i:+.2f} "
                    f"acc={100.0*ep_wins/i:5.1f}% lr={scheduler.get_last_lr()[0]:.2e} ({elapsed/60:.1f}m)",
                    flush=True,
                )

        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        print(f"  [Checkpoint] Saved LoRA adapter -> {adapter_dir}", flush=True)

    # Free GPU memory cleanly before CPU/RAM fp16 WiSE-FT merge
    del model, base_model, optimizer, scheduler
    if use_cuda:
        torch.cuda.empty_cache()
    gc.collect()

    wise_ft_merge_and_save(
        base_model_id_or_path=args.base_model_path,
        adapter_dir=adapter_dir,
        merged_out_dir=merged_dir,
        wise_alpha=args.wise_alpha,
    )

    meta = {
        "run_name": run_name,
        "task": args.task,
        "base_model": args.base_model_path,
        "pairs_trained": len(encoded),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "start_layer": args.start_layer,
        "wise_alpha": args.wise_alpha,
        "total_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (out_root / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nDONE! Artifacts saved in {out_root}", flush=True)


if __name__ == "__main__":
    main()
