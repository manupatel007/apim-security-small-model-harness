from __future__ import annotations

import gc
import subprocess
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

ADAPTERS = [
    ("v2_sft", Path("models/work/apim-0.5b-v2-adapter"), 0.20),
    ("v3_orpo", Path("models/work/apim-0.5b-v3-orpo-adapter"), 0.30),
    ("v4_kd_onpolicy", Path("models/work/apim-0.5b-v4-kd-adapter"), 0.50),
]

DARE_TRIM_FRAC = 0.15  # Prune bottom 15% smallest-magnitude noisy deltas per task vector
WISE_FT_SCALE = 0.95   # Preserve 5% base fluency anchor

MERGED_DIR = Path("models/work/apim-0.5b-v4-kd-ties-merged")
F16_GGUF = Path("models/work/apim-0.5b-v4-kd-ties-f16.gguf")
IMATRIX_DAT = Path("models/work/apim-0.5b-v4-imatrix.dat")
CALIB_TXT = Path("training/data/imatrix_calib_orpo.txt")
OUT_Q5 = Path("models/apim-auditor-0.5b-v4-kd-ties-imatrix-q5_k_m.gguf")


def _extract_lora_deltas(adapter_dir: Path) -> dict[str, torch.Tensor]:
    """Compute exact dense task vector delta_W = (alpha / r) * (B @ A) for each adapted weight."""
    import json

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    scaling = float(cfg["lora_alpha"]) / float(cfg["r"])
    sd = load_file(str(adapter_dir / "adapter_model.safetensors"))

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if ".lora_A." in k:
            base_key = k.replace("base_model.model.", "").replace(".lora_A.weight", ".weight")
            a_map[base_key] = v.float()
        elif ".lora_B." in k:
            base_key = k.replace("base_model.model.", "").replace(".lora_B.weight", ".weight")
            b_map[base_key] = v.float()

    deltas: dict[str, torch.Tensor] = {}
    for base_key, a_mat in a_map.items():
        b_mat = b_map[base_key]
        deltas[base_key] = (b_mat @ a_mat) * scaling
    return deltas


def _dare_trim(delta: torch.Tensor, trim_frac: float) -> torch.Tensor:
    """DARE-style magnitude trimming + rescaling to remove low-magnitude adapter noise."""
    if trim_frac <= 0.0:
        return delta
    flat = delta.abs().reshape(-1)
    k = int(flat.numel() * trim_frac)
    if k <= 0:
        return delta
    thresh = torch.kthvalue(flat, k).values
    mask = delta.abs() >= thresh
    kept_ratio = mask.float().mean().clamp(min=0.1)
    return (delta * mask) / kept_ratio


def _ties_merge(weighted_deltas: list[tuple[torch.Tensor, float]]) -> torch.Tensor:
    """TIES-Merging (Yadav et al., NeurIPS 2023): Elect majority sign, zero sign-conflicts, disjoint weighted mean."""
    weighted_sum = torch.zeros_like(weighted_deltas[0][0])
    for d, w in weighted_deltas:
        weighted_sum.add_(d, alpha=w)
    elected_sign = torch.sign(weighted_sum)

    num = torch.zeros_like(weighted_sum)
    den = torch.zeros_like(weighted_sum)
    for d, w in weighted_deltas:
        aligned = (torch.sign(d) == elected_sign) & (d != 0)
        num.add_(d * aligned, alpha=w)
        den.add_(aligned.float(), alpha=w)

    return torch.where(den > 0, num / den.clamp(min=1e-8), torch.zeros_like(num))


def main() -> None:
    t0 = time.perf_counter()
    print("[1/4] Extracting & DARE-TIES merging 3 specialized task vectors (SFT + ORPO + 1.5B-KD/OnPolicy)...", flush=True)

    all_deltas: list[tuple[str, dict[str, torch.Tensor], float]] = []
    for name, path, weight in ADAPTERS:
        d = _extract_lora_deltas(path)
        print(f"      Loaded {name:15s} ({len(d)} adapted weight matrices, weight={weight:.2f})", flush=True)
        all_deltas.append((name, d, weight))

    merged_task_vectors: dict[str, torch.Tensor] = {}
    keys = list(all_deltas[0][1].keys())
    sign_agree_ratios: list[float] = []

    for k in keys:
        trimmed = [(_dare_trim(d[k], DARE_TRIM_FRAC), w) for _, d, w in all_deltas]
        # Track sign agreement between v3_orpo and v4_kd_onpolicy for diagnostics
        agree = (torch.sign(trimmed[1][0]) == torch.sign(trimmed[2][0])).float().mean().item()
        sign_agree_ratios.append(agree)
        merged_task_vectors[k] = _ties_merge(trimmed)

    print(
        f"      DARE-TIES merged {len(keys)} weight tensors (avg sign agreement ORPO vs KD: {100*sum(sign_agree_ratios)/len(sign_agree_ratios):.1f}%)",
        flush=True,
    )
    del all_deltas
    gc.collect()

    print(f"[2/4] Injecting DARE-TIES task vector (WiSE-FT scale={WISE_FT_SCALE}) into base {BASE_MODEL_ID}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    applied = 0
    with torch.no_grad():
        for name, param in base_model.named_parameters():
            if name in merged_task_vectors:
                param.data = (param.data.float() + WISE_FT_SCALE * merged_task_vectors[name]).to(torch.float16)
                applied += 1
    assert applied == len(keys), f"Expected {len(keys)} adapted weights, applied {applied}"
    print(f"      Injected {applied}/{len(keys)} weight edits cleanly!", flush=True)

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    del base_model, merged_task_vectors
    gc.collect()

    print("[3/4] Converting DARE-TIES merged model -> F16 GGUF -> APIM imatrix...", flush=True)
    subprocess.run(
        [sys.executable, ".runtime/llama_convert/convert_hf_to_gguf.py", str(MERGED_DIR), "--outfile", str(F16_GGUF), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [
            ".runtime/llama.cpp/llama-imatrix.exe",
            "-m", str(F16_GGUF),
            "-f", str(CALIB_TXT),
            "-o", str(IMATRIX_DAT),
            "-c", "512", "-b", "256", "-ub", "256", "--chunks", "24", "-t", "6",
        ],
        check=True,
    )

    print(f"[4/4] Quantizing with imatrix -> {OUT_Q5}...", flush=True)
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
    print(f"Done in {(time.perf_counter() - t0) / 60:.1f} min -> {OUT_Q5} ({OUT_Q5.stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
