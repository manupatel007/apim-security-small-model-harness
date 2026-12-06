"""Publish the two best APIM SLM models (GGUF + PEFT LoRA adapter + Model Cards) to Hugging Face Hub.

Usage:
    # 1. Dry-run verification (stages model cards locally without uploading):
    python scripts/publish_hf.py --hf-user YOUR_HF_USERNAME --dry-run

    # 2. Authenticate and publish (either set HF_TOKEN env var or pass --token):
    set HF_TOKEN=<YOUR_HF_WRITE_TOKEN>     # Windows cmd
    export HF_TOKEN=<YOUR_HF_WRITE_TOKEN>  # Git Bash / Linux / macOS
    python scripts/publish_hf.py --hf-user YOUR_HF_USERNAME
"""
from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi


ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelReleaseSpec:
    repo_suffix: str
    gguf_path: Path
    adapter_dir: Path
    model_card: str


AUDITOR_MODEL_CARD = """---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - azure-apim
  - api-security
  - owasp-api-top-10
  - orpo
  - lora
  - gguf
  - imatrix
  - cpu-inference
  - small-language-model
  - qwen2.5-coder
---

# `apim-auditor-0.5b-v5-orpo2k` (CI Azure APIM Security Policy Auditor)

A specialized **0.5B-parameter CPU-first Small Language Model** fine-tuned from `Qwen/Qwen2.5-Coder-0.5B-Instruct` to audit **OpenAPI 3.x** specifications and **Azure API Management (APIM)** XML policies, detect subtle OWASP API Security Top 10 semantic vulnerabilities, and emit structured remediation actions.

## Key Artifacts in This Repository
- **`apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf`** (~395 MiB): Task-calibrated `llama-imatrix` `Q5_K_M` GGUF ready for CPU inference via `llama.cpp`.
- **`lora_adapter/`** (~13 MiB): Unmerged PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, tokenizer) trained on upper layers `12..23` (`r=12`, `lora_alpha=24`).

## Training Recipe
- **Base Model:** `Qwen/Qwen2.5-Coder-0.5B-Instruct`
- **Method:** Surgical Upper-Half LoRA (`layers 12..23`) + Zero-Truncation ORPO (`MAX_SEQ_LEN=1024`) + Equal-Length 9-Char OWASP GBNF Enum Codes + WiSE-FT merge (`alpha=0.95`) + domain-calibrated `llama-imatrix` `Q5_K_M` quantization.
- **Zero-Leakage Synthetic Corpus:** Programmatically verified `0` overlapping routes/operationIds against all 46 held-out benchmark operations.

## Held-Out Benchmark Results (CPU-Only: Intel x64, 8 GB RAM, Zero GPU)

### 1. Strictly Held-Out 30-Op Enterprise Suite (`samples_heldout/`, 6 Domains)

| Model | Size | OWASP Recall (42) | SLM Semantic Recall (17) | Hardened FP (10 ops) | JSON / XML Valid | Avg Lat/Op |
|---|---:|---:|---:|---:|---:|---:|
| **`0.5B-v5-orpo2k` (`imatrix Q5_K_M`)** | **395 MiB** | **92.9% (39/42)** | **94.1% (16/17)** | **0.0% (0/10)** | **100% / 100%** | **8.86s** |
| `Qwen2.5-Coder-1.5B-Instruct` (Zero-Shot) | 1,065 MiB | 88.1% (37/42) | 76.5% (13/17) | 0.0% (0/10) | 100% / 100% | 23.4s |
| `Qwen2.5-Coder-0.5B-Instruct` (Zero-Shot) | 469 MiB | 78.6% (33/42) | 35.3% (6/17) | 0.0% (0/10) | 100% / 100% | 8.2s |

### 2. Independent Cross-Model Blind LLM-as-a-Judge Arena (Judged by Google `Gemma-2-2B-it`)
- **Debiased Pairwise Win Rate (`0.5B-v5-orpo2k` vs 3× larger `Qwen1.5B-ZeroShot`, 20 vulnerable ops):**
  - **`0.5B-v5-orpo2k` wins 14/20 (70.0%, avg 7.20/10)** vs `Qwen1.5B` 5/20 (25.0%, avg 5.85/10), 1 tie (5.0%) — zero position bias (8 ALPHA wins, 6 BETA wins).

## Usage with `apim-slm-auditor`
```bash
llama-server -m apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf --port 8080 -c 4096
```
Designed to run inside the neuro-symbolic `apim-slm-auditor` harness with GBNF JSON Schema decoding (`temperature=0.0`, `repeat_penalty=1.1`).
"""


PLANNER_MODEL_CARD = """---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - azure-apim
  - threat-modeling
  - stride
  - compliance-verification
  - api-security
  - orpo
  - lora
  - gguf
  - imatrix
  - cpu-inference
  - qwen2.5-coder
---

# `apim-planner-triage-0.5b-v2-orpo` (Nightly Closed-Loop Compliance Triage & Threat Planner)

A specialized **0.5B-parameter CPU-first Small Language Model** fine-tuned from `Qwen/Qwen2.5-Coder-0.5B-Instruct` as **Adapter B** in the `apim-slm-auditor` neuro-symbolic platform. Built specifically for **defensive nightly compliance verification** in allowlisted non-production environments:
- **`[TASK:TRIAGE]` (Production Highlight):** Classifies non-destructive compliance check observations (`HTTP status`, safe headers, JSON key names only — zero raw PII) into `CONFIRMED_BLINDSPOT`, `BACKEND_MITIGATED`, or `HARDENED_VERIFIED` with an actionable engineering summary.
- **`[TASK:PLAN]`:** Emits typed, non-destructive verification intents (`INT_NOAUT`, `INT_HDRBP`, `INT_BOLA_`, `INT_SCOPE`, `INT_MASSA`, `INT_RATEL`, `INT_PII__`, `INT_CORS_`, `INT_CACHE`) using a **Reasoning-First GBNF JSON schema** (never emits shell commands or exploit payloads).

## Key Artifacts in This Repository
- **`apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf`** (~401 MiB): Task-calibrated `llama-imatrix` `Q5_K_M` GGUF ready for CPU inference via `llama.cpp`.
- **`lora_adapter/`** (~13 MiB): Unmerged PEFT LoRA adapter (`adapter_model.safetensors`, `adapter_config.json`, tokenizer) trained on upper layers `12..23` (`r=12`, `lora_alpha=24`).

## Held-Out Benchmark Results (`samples_heldout/`, 30 Ops + 15 Real Closed-Loop Triage Cases)

| Model | Size | Hardened Specificity (10) | Live Blindspots Found | Closed-Loop Triage Acc (15) | Avg Plan Lat |
|---|---:|---:|---:|---:|---:|
| **`0.5B-AdapterB-v2-ORPO`** | **401 MiB** | **9/10 (90.0%)** | **14** | **12/15 (80.0%)** | **6.63s** |
| `Qwen0.5B-ZeroShot` | 469 MiB | 8/10 (80.0%) | 11 | 7/15 (46.7%) | 7.84s |
| `Qwen1.5B-ZeroShot` | 1,065 MiB | 10/10 (100.0%) | 3 | 4/15 (26.7%) | 9.44s |

## Safety & Intended Use
Strictly for **defensive API gateway compliance verification** inside allowlisted dev/staging environments. Never outputs weaponized exploit payloads or raw CLI/shell commands.
"""


RELEASES_V5_V2: list[ModelReleaseSpec] = [
    ModelReleaseSpec(
        repo_suffix="apim-auditor-0.5b-v5-orpo2k",
        gguf_path=ROOT / "models" / "apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf",
        adapter_dir=ROOT / "models" / "work" / "apim-0.5b-v5-orpo2k-adapter",
        model_card=AUDITOR_MODEL_CARD,
    ),
    ModelReleaseSpec(
        repo_suffix="apim-planner-triage-0.5b-v2-orpo",
        gguf_path=ROOT / "models" / "apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf",
        adapter_dir=ROOT / "models" / "work" / "apim-0.5b-planner-v2-adapter",
        model_card=PLANNER_MODEL_CARD,
    ),
]

AUDITOR_V6_MODEL_CARD = """---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - azure-apim
  - api-security
  - owasp-api-top-10
  - orpo
  - lora
  - gguf
  - imatrix
  - cpu-inference
  - small-language-model
  - qwen2.5-coder
---

# `apim-auditor-0.5b-v6-orpo2k-full` (Full 2,000-Pair GPU ORPO Azure APIM Auditor)

Full-corpus GPU upgrade over `apim-auditor-0.5b-v5-orpo2k` (published separately so `v5-orpo2k` remains intact):
- **Training Scale:** All **2,000 zero-leakage ORPO pairs × 2 epochs** (`layers 8..23`, `r=16`, `lora_alpha=32`, `MAX_SEQ_LEN=1024`, WiSE-FT `alpha=0.95`, `llama-imatrix Q5_K_M`).
- **Artifacts:** `apim-auditor-0.5b-v6-orpo2k-full-imatrix-q5_k_m.gguf` + `lora_adapter/` PEFT safetensors.
"""

PLANNER_V3_MODEL_CARD = """---
base_model: Qwen/Qwen2.5-Coder-0.5B-Instruct
license: apache-2.0
language:
  - en
pipeline_tag: text-generation
tags:
  - azure-apim
  - threat-modeling
  - stride
  - compliance-verification
  - api-security
  - orpo
  - lora
  - gguf
  - imatrix
  - cpu-inference
  - qwen2.5-coder
---

# `apim-planner-triage-0.5b-v3-orpo-full` (Warm-Started Full-2K Nightly Triage & Threat Planner)

Full-corpus GPU upgrade over `apim-planner-triage-0.5b-v2-orpo` (published separately so `v2-orpo` remains intact):
- **Warm-Start Transfer Learning:** Initialized directly from `apim-auditor-0.5b-v6-orpo2k-full`'s APIM security weights rather than cold base `0.5B`.
- **Class Rebalancing:** Rebalanced `[TASK:PLAN]` `hardened_*` ratio (~15%) + all 700 `[TASK:TRIAGE]` pairs × 2 epochs (`MAX_SEQ_LEN=1024`, Reasoning-First GBNF schema, WiSE-FT `alpha=0.95`, `llama-imatrix Q5_K_M`).
- **Artifacts:** `apim-planner-triage-0.5b-v3-orpo-full-imatrix-q5_k_m.gguf` + `lora_adapter/` PEFT safetensors.
"""

RELEASES_GPU_V6_V3: list[ModelReleaseSpec] = [
    ModelReleaseSpec(
        repo_suffix="apim-auditor-0.5b-v6-orpo2k-full",
        gguf_path=ROOT / "models" / "gpu_runs" / "apim-auditor-0.5b-v6-orpo2k-full" / "apim-auditor-0.5b-v6-orpo2k-full-imatrix-q5_k_m.gguf",
        adapter_dir=ROOT / "models" / "gpu_runs" / "apim-auditor-0.5b-v6-orpo2k-full" / "lora_adapter",
        model_card=AUDITOR_V6_MODEL_CARD,
    ),
    ModelReleaseSpec(
        repo_suffix="apim-planner-triage-0.5b-v3-orpo-full",
        gguf_path=ROOT / "models" / "gpu_runs" / "apim-planner-triage-0.5b-v3-orpo-full" / "apim-planner-triage-0.5b-v3-orpo-full-imatrix-q5_k_m.gguf",
        adapter_dir=ROOT / "models" / "gpu_runs" / "apim-planner-triage-0.5b-v3-orpo-full" / "lora_adapter",
        model_card=PLANNER_V3_MODEL_CARD,
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload best APIM SLM models (GGUF + LoRA adapter) to Hugging Face Hub.")
    parser.add_argument("--hf-user", required=True, help="Your Hugging Face username or org (e.g. vishwasp007)")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN"), help="Hugging Face Write token (or set HF_TOKEN env var)")
    parser.add_argument("--private", action="store_true", help="Create private HF repositories instead of public")
    parser.add_argument("--release", choices=["v5-v2", "gpu-v6-v3"], default="v5-v2", help="Which release track to publish (gpu-v6-v3 NEVER overwrites v5/v2)")
    parser.add_argument("--only", choices=["auditor", "planner", "all"], default="all", help="Which model(s) to publish")
    parser.add_argument("--dry-run", action="store_true", help="Verify local files and stage cards without uploading")
    args = parser.parse_args()

    releases = RELEASES_V5_V2 if args.release == "v5-v2" else RELEASES_GPU_V6_V3
    selected = releases
    if args.only == "auditor":
        selected = [releases[0]]
    elif args.only == "planner":
        selected = [releases[1]]

    if args.release == "gpu-v6-v3":
        for spec in selected:
            assert "v5-orpo2k" not in spec.repo_suffix and "v2-orpo" not in spec.repo_suffix, (
                f"SAFETY ABORT: refusing to overwrite protected repo {spec.repo_suffix}"
            )

    for spec in selected:
        if not spec.gguf_path.exists():
            raise FileNotFoundError(f"Missing GGUF artifact: {spec.gguf_path}")
        if not spec.adapter_dir.exists():
            raise FileNotFoundError(f"Missing LoRA adapter directory: {spec.adapter_dir}")

    if args.dry_run:
        print("=== DRY RUN: Verified all local artifacts ===")
        for spec in selected:
            repo_id = f"{args.hf_user}/{spec.repo_suffix}"
            gguf_mb = spec.gguf_path.stat().st_size / (1024 * 1024)
            adapter_files = sorted(p.name for p in spec.adapter_dir.iterdir() if p.is_file())
            print(f"  Repo:    https://huggingface.co/{repo_id} ({'private' if args.private else 'public'})")
            print(f"  GGUF:    {spec.gguf_path.name} ({gguf_mb:.1f} MiB)")
            print(f"  Adapter: {spec.adapter_dir.relative_to(ROOT)} -> {adapter_files}")
            print(f"  Card:    README.md ({len(spec.model_card)} chars)\n")
        return

    api = HfApi(token=args.token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name')}")

    for spec in selected:
        repo_id = f"{args.hf_user}/{spec.repo_suffix}"
        print(f"\n=== Publishing {repo_id} ===")
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            readme_path = Path(tmp) / "README.md"
            readme_path.write_text(spec.model_card.strip() + "\n", encoding="utf-8")
            api.upload_file(
                path_or_fileobj=str(readme_path),
                path_in_repo="README.md",
                repo_id=repo_id,
                repo_type="model",
                commit_message="Add model card with held-out benchmarks",
            )

        print(f"  Uploading GGUF ({spec.gguf_path.name})...")
        api.upload_file(
            path_or_fileobj=str(spec.gguf_path),
            path_in_repo=spec.gguf_path.name,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload {spec.gguf_path.name}",
        )

        print(f"  Uploading PEFT LoRA adapter ({spec.adapter_dir.name}/)...")
        api.upload_folder(
            folder_path=str(spec.adapter_dir),
            path_in_repo="lora_adapter",
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["README.md"],
            commit_message="Upload PEFT LoRA adapter weights",
        )
        print(f"  DONE -> https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
