# Enterprise Securing Small Models — `apim-slm-auditor`

A CPU-first, **0.5B-parameter** neuro-symbolic security platform for **OpenAPI 3.x** specs and **Azure API Management (APIM)** XML policies — proving that a specialized **395 MiB `0.5B` model** running on an 8 GB RAM, zero-GPU laptop outperforms 3×–6× larger zero-shot models (`1.5B` / `3B`) across both static CI policy auditing and nightly closed-loop compliance verification.

## Pre-Trained `0.5B` Models on Hugging Face

| Model | Role | Size (`imatrix Q5_K_M`) | Hugging Face Repo |
|---|---|---:|---|
| **`apim-auditor-0.5b-v5-orpo2k`** *(CI Gate Winner)* | CI Policy & OWASP API Top 10 Auditor (**94.1% sem recall**, **0.0% hardened FP**, **70% blind win rate vs 1.5B**) | 401 MiB (+ 13 MiB LoRA) | [vishwasp007/apim-auditor-0.5b-v5-orpo2k](https://huggingface.co/vishwasp007/apim-auditor-0.5b-v5-orpo2k) |
| **`apim-planner-triage-0.5b-v3-orpo-full`** *(Nightly Winner)* | Warm-Started Full-2K Nightly Threat Planner & Closed-Loop Triage (**86.7% triage acc**, **73.8% STRIDE**, **21 live blindspots**) | 420 MB | [vishwasp007/apim-planner-triage-0.5b-v3-orpo-full](https://huggingface.co/vishwasp007/apim-planner-triage-0.5b-v3-orpo-full) |
| `apim-planner-triage-0.5b-v2-orpo` *(High-Spec Triage)* | High-Specificity CPU Adapter B (**90% hardened spec**, **80.0% triage acc**) | 401 MiB (+ 13 MiB LoRA) | [vishwasp007/apim-planner-triage-0.5b-v2-orpo](https://huggingface.co/vishwasp007/apim-planner-triage-0.5b-v2-orpo) |
| `apim-auditor-0.5b-v6-orpo2k-full` *(Max-Recall Research)* | Full 2K GPU Auditor (**95.2% / 100% OWASP**, **90.9% enterprise sem** — beats 3B recall; higher FP tradeoff, see `CONCLUSIONS.md` §10) | 420 MB (+ LoRA) | [vishwasp007/apim-auditor-0.5b-v6-orpo2k-full](https://huggingface.co/vishwasp007/apim-auditor-0.5b-v6-orpo2k-full) |

---

## Platform Architecture (Two Enterprise Goals)

### Goal (a) — CI Policy Validation Gate (`Adapter A`: `apim-auditor-0.5b-v5-orpo2k`)
1. **Deterministic Ingestion & Policy Flattening (`src/apim_auditor/parser.py`)**
   - Resolves OpenAPI `$ref`, `allOf`, `multipart/form-data`, `additionalProperties`, and `declared_security_scopes`.
   - Flattens Azure APIM hierarchy (`global.xml → product.xml → api.xml → operations/<opId>.xml`) including recursive `<include-fragment>` expansion and omitted `<base />` detection.
2. **Static XML AST Rule Engine (`src/apim_auditor/rules.py`)**
   - Deterministic rules `APIM-001` through `APIM-021` catch baseline & subtle XML misconfigurations (conditional `<choose>` JWT bypass, pre-auth enrichment order bugs, poisoned CORS fragments, SSRF `<send-request>` credential leaks, unsafe caching, etc.) in `0ms` with `0%` hallucination.
3. **Specialized `0.5B` CPU Semantic Auditor + Deterministic XML Patch Synthesizer (`slm.py`, `remediator.py`, `validator.py`)**
   - Surgical Upper-Half LoRA (`layers 12..23`) + Zero-Truncation ORPO (`MAX_SEQ_LEN=1024`) + Equal-Length OWASP GBNF enum codes + WiSE-FT (`0.95`) + task-calibrated `llama-imatrix Q5_K_M` (**395 MiB**).
   - Emits 100% valid JSON and compiles validated Azure APIM `<policies>` XML remediation patches checked against our official APIM tag/attribute schema validator.

### Goal (b) — Nightly Personalized Threat Modeling & Compliance Verification (`Adapter B`: `apim-planner-0.5b-v2-orpo`)
1. **Typed Verification Planner (`src/apim_auditor/verification_models.py`)**
   - Maps policy blindspots into **9 typed, non-destructive compliance intents** (`INT_NOAUT`, `INT_HDRBP`, `INT_BOLA_`, `INT_SCOPE`, `INT_MASSA`, `INT_RATEL`, `INT_PII__`, `INT_CORS_`, `INT_CACHE`) — **never** lets an LLM emit raw shell/`curl` commands or weaponized exploit payloads.
2. **Scope-Gated Dev Compliance Harness & Mock APIM Sandbox (`compliance_harness.py`, `mock_apim.py`)**
   - Hard-locks execution to allowlisted non-production hosts (`127.0.0.1` / `localhost` by default), sends bounded negative contract checks, and logs **only `(status_code, safe_headers, json_keys_only)`** (zero raw PII logging).
3. **Closed-Loop Evidence Triage (`0.5B-AdapterB-v2-ORPO`, Reasoning-First GBNF Schema)**
   - Separates real **`CONFIRMED_BLINDSPOT`** issues from **`BACKEND_MITIGATED`** (where backend RBAC already blocked the request) and **`HARDENED_VERIFIED`** regression checks.

---

## Verified CPU Benchmarks (Intel x64, 8 Cores, 8 GB RAM, Zero GPU)

### 1. Goal (a) — Strictly Held-Out 30-Op Enterprise Suite (`samples_heldout/`, 6 Domains, 0% Leakage)

| Model | Size | OWASP Recall (42) | SLM Semantic Recall (17) | Hardened FP (10 ops) | JSON / XML Valid | Avg Lat/Op |
|---|---:|---:|---:|---:|---:|---:|
| **`0.5B-v5-orpo2k` (`imatrix Q5_K_M`)** | **395 MiB** | **92.9% (39/42)** | **94.1% (16/17)** | **0.0% (0/10)** | **100% / 100%** | **8.86s** |
| `Qwen2.5-Coder-1.5B-Instruct` (Zero-Shot) | 1,065 MiB | 88.1% (37/42) | 76.5% (13/17) | 0.0% (0/10) | 100% / 100% | 23.4s |
| `Qwen2.5-Coder-0.5B-Instruct` (Zero-Shot) | 469 MiB | 78.6% (33/42) | 35.3% (6/17) | 0.0% (0/10) | 100% / 100% | 8.2s |

### 2. Independent Cross-Model Blind LLM-as-a-Judge Arena (`eval/llm_judge_arena.py`)
Evaluated blindly by Google **`Gemma-2-2B-it`** (different model family to eliminate Qwen self-preference) across all 30 held-out ops with alternating ALPHA/BETA positions:
- **Pointwise Leaderboard:** #1 **`0.5B-v5-orpo2k` (58.9%)** > #2 `Qwen1.5B-ZeroShot` (58.0%) > #3 `Qwen0.5B-ZeroShot` (48.7%)
- **Debiased Pairwise Arena (`0.5B-v5-orpo2k` vs 3× larger `Qwen1.5B-ZeroShot`, 20 vulnerable ops):**
  - **`0.5B-v5-orpo2k` wins 14/20 (70.0%, avg 7.20/10)** vs `Qwen1.5B` 5/20 (25.0%, avg 5.85/10), 1 tie (5.0%) — **zero position bias** (8 ALPHA wins, 6 BETA wins).

### 3. Goal (b) — Nightly Compliance Harness & Phase-2 `0.5B Adapter B` (`samples_heldout/`)
- **Phase-1 Deterministic Verification Dry Run (`eval/run_nightly_verification.py`):** 35 compliance checks executed → **21 confirmed blindspots**, **1 backend-mitigated** (`iotDeviceCommandBola`), **13 hardened verified**, **0/10 hardened FPs**.
- **Phase-2 `0.5B-AdapterB-v2-ORPO` Closed-Loop Triage Benchmark (`eval/benchmark_planner_triage.py`):**

| Model | Size | Intent F1 | STRIDE Acc | Hardened Specificity (10) | Live Blindspots Found | Closed-Loop Triage Acc (15) | Avg Plan Lat |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`0.5B-AdapterB-v3-ORPO-Full` (Kaggle 2K)** | **420 MB** | **40.7%** | **73.8%** | 6/10 (60.0%) | **21** | **13/15 (86.7%)** | 12.93s |
| **`0.5B-AdapterB-v2-ORPO` (CPU 105)** | **401 MiB** | 15.0% | 28.6% | **9/10 (90.0%)** | 14 | 12/15 (80.0%) | **6.63s** |
| `Qwen0.5B-ZeroShot` | 469 MiB | 13.8% | 0.0% | 8/10 (80.0%) | 11 | 7/15 (46.7%) | 7.84s |
| `Qwen1.5B-ZeroShot` | 1,065 MiB | 6.9% | 0.0% | 10/10 (100.0%) | 3 | 4/15 (26.7%) | 9.44s |

---

## Quick Start

### 1. Install Package & Run Unit Tests
```bash
pip install -e .
python -m unittest discover -s tests -v
```

### 2. Run the Unified Nightly Compliance Verification CLI (Zero-GPU, Instant)
```bash
# Deterministic + local MockAPIMGateway compliance verification (works in CI too!)
python -m apim_auditor verify \
  --openapi samples_heldout/openapi.yaml \
  --policies samples_heldout/policies \
  --skip-slm \
  --backend-mitigated iotDeviceCommandBola \
  --out-md reports/nightly-compliance-heldout.md \
  --out-json reports/nightly-compliance-heldout.json

# Or add --triage-model-path models/apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf
# for Adapter B closed-loop AI triage summaries, and --fail-on-blindspot for CI gating!
```

### 3. Run CI Policy Audit & Benchmark with `0.5B-v5-orpo2k`
Download the quantized GGUF from Hugging Face into `models/` and place `llama-server` under `.runtime/llama.cpp/` (or pass `--backend openai --base-url ...`):
```bash
# Download Adapter A (CI Policy Auditor)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('vishwasp007/apim-auditor-0.5b-v5-orpo2k', 'apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf', local_dir='models')"

# (Optional) Download Adapter B (Nightly Triage & Threat Planner)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('vishwasp007/apim-planner-triage-0.5b-v2-orpo', 'apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf', local_dir='models')"

python -m apim_auditor benchmark \
  --openapi samples_heldout/openapi.yaml \
  --policies samples_heldout/policies \
  --ground-truth samples_heldout/ground_truth.json \
  --backend llamacpp \
  --model-path models/apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf \
  --out-md reports/heldout-v5-orpo2k-0.5b.md \
  --out-sarif reports/heldout-v5-orpo2k-0.5b.sarif
```

### 4. Launch the Interactive Local HTML Playground (Hybrid Audit + Nightly Verify Mode)
```bash
python ui/server.py
# Open http://127.0.0.1:8787
# Click any Policy Card in "Hybrid Audit" (0.5B-v5) or switch to "Nightly Verify"
# to run live allowlisted MockAPIMGateway compliance checks & closed-loop triage!
```

### 5. Run the Cross-Model Blind Judge Arena
```bash
# Local Gemma-2-2B judge (default) or any cloud OpenAI-compatible judge (--judge-api-url)
python eval/llm_judge_arena.py
```

---

## Reproducing Training from Scratch (CPU-Only Supported)

All synthetic training datasets are programmatically verified for **0% route/operationId overlap** against `samples/`, `samples_enterprise/`, and `samples_heldout/`:

```bash
# Goal (a) — Stage 5 Auditor (0.5B-v5-orpo2k)
python training/build_2k_dataset.py
python training/train_orpo_2k.py --max-pairs 162 --epochs 1

# Goal (b) — Phase 2 Nightly Triage & Planner (0.5B-AdapterB-v2)
python training/build_planner_dataset.py
python training/train_planner_orpo.py --max-pairs 105 --epochs 2
```

---

## Repository Layout

- `src/apim_auditor/` — Core package (`parser.py`, `rules.py`, `slm.py`, `remediator.py`, `validator.py`, `pipeline.py`, `verification_models.py`, `mock_apim.py`, `compliance_harness.py`)
- `samples/`, `samples_enterprise/`, `samples_heldout/` — 46 total held-out OpenAPI + APIM XML operations with ground truth
- `training/` — Zero-leakage dataset generators + CPU-optimized Surgical Upper-Half LoRA / ORPO / WiSE-FT / `imatrix` packaging scripts
- `eval/` — Blind LLM-as-a-Judge Arena, STRIDE generalization test, nightly compliance runner, and Phase-2 planner/triage benchmark
- `ui/` — Zero-dependency stdlib interactive HTML policy playground
- `scripts/publish_hf.py` — One-command publisher for Hugging Face model cards, GGUFs, and LoRA adapters
- `docs/MODEL_CONTRACTS.md` — Exact input prompt formats, GBNF JSON output schemas, enum lookup tables, and real examples for both Adapter A and Adapter B
- `CONCLUSIONS.md` — Full empirical research log & ablations across all 10 stages
