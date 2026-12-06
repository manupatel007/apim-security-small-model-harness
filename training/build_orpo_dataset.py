from __future__ import annotations

import copy
import json
import random
from pathlib import Path

from apim_auditor.models import SLMAnalysisOutput
from apim_auditor.parser import parse_openapi
from apim_auditor.slm import OWASP_API_CODES, OWASP_CODE_TO_FULL, SYSTEM_PROMPT

STAGE2_JSONL = Path("training/data/train_stage2.jsonl")
OUT_ORPO = Path("training/data/orpo_pairs.jsonl")
OUT_CALIB = Path("training/data/imatrix_calib_orpo.txt")


def _to_short_codes(obj: dict) -> dict:
    out = copy.deepcopy(obj)
    for t in out.get("contextual_threats", []):
        code = t["owasp_api"].split()[0]
        assert code in OWASP_API_CODES, f"Invalid OWASP code: {code}"
        t["owasp_api"] = code
    # Validate full expansion passes Pydantic
    expanded = copy.deepcopy(out)
    for t in expanded.get("contextual_threats", []):
        t["owasp_api"] = OWASP_CODE_TO_FULL[t["owasp_api"]]
    SLMAnalysisOutput.model_validate(expanded)
    return out


def _make_rejected(user_prompt: str, chosen: dict, rng: random.Random) -> dict:
    """Construct a high-contrast rejected completion targeting observed 0.5B failure modes."""
    threats = chosen.get("contextual_threats", [])

    # Case 1: Hardened near-miss -> Rejected hallucinates a false positive!
    if not threats:
        fp_pool = [
            {
                "title": "Potential Authentication or Policy Misconfiguration",
                "severity": "high",
                "owasp_api": "API2:2023",
                "description": "Endpoint may lack strict gateway authentication or allow unauthorized access.",
                "recommendation": "Add validate-jwt and rate-limit-by-key to inbound policy.",
            },
            {
                "title": "Potential Excessive Data Exposure in Response",
                "severity": "medium",
                "owasp_api": "API3:2023",
                "description": "Response fields could expose sensitive attributes if backend returns unmasked data.",
                "recommendation": "Filter response fields in outbound policy.",
            },
            {
                "title": "Potential Security Misconfiguration in Gateway Policy",
                "severity": "medium",
                "owasp_api": "API8:2023",
                "description": "Inbound policy transformation or caching may expose backend routes or data.",
                "recommendation": "Review rewrite-uri and cache-lookup configuration.",
            },
        ]
        return {
            "contextual_threats": [rng.choice(fp_pool)],
            "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key"],
            "priority_summary": "Endpoint requires additional gateway authentication and response filtering.",
        }

    # Case 2: Multi-threat (2 bugs) -> Rejected drops the 2nd threat AND mis-tags with API7:2023 (or generic parrot)!
    if len(threats) == 2:
        t0 = copy.deepcopy(threats[0])
        if t0["owasp_api"] != "API7:2023":
            t0["owasp_api"] = "API7:2023"  # directly penalizes API7 collapse + 1-threat truncation!
            t0["title"] = "Gateway Policy Misconfiguration"
        return {
            "contextual_threats": [t0],
            "remediation_actions": chosen.get("remediation_actions", ["enable_strict_jwt"])[:1],
            "recommended_rate_limit_rpm": chosen.get("recommended_rate_limit_rpm", 30),
            "priority_summary": "Endpoint requires gateway policy remediation and rate limiting.",
        }

    # Case 3: Single-threat non-SSRF -> Rejected mis-tags as API7:2023 and uses generic deterministic parroting!
    t0 = copy.deepcopy(threats[0])
    wrong_owasp = "API10:2023" if t0["owasp_api"] == "API7:2023" else "API7:2023"
    rej_threat = {
        "title": "Missing Gateway Rate Limiting or Schema Validation",
        "severity": t0["severity"],
        "owasp_api": wrong_owasp,
        "description": "Endpoint lacks baseline gateway controls and may be vulnerable to abuse or misconfiguration.",
        "recommendation": "Add rate limiting and schema validation to inbound policy.",
    }
    rej = {
        "contextual_threats": [rej_threat],
        "remediation_actions": chosen.get("remediation_actions", ["add_rate_limit_by_key"])[:1],
        "priority_summary": "Endpoint lacks gateway controls; apply baseline remediation.",
    }
    if "recommended_rate_limit_rpm" in chosen:
        rej["recommended_rate_limit_rpm"] = chosen["recommended_rate_limit_rpm"]
    return rej


def main() -> None:
    rng = random.Random(2026)
    s2_rows = [json.loads(line) for line in STAGE2_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Verify ZERO leakage against both held-out benchmarks
    heldout_ops: set[str] = set()
    heldout_paths: set[str] = set()
    for spec_file in (Path("samples_enterprise/openapi.yaml"), Path("samples_heldout/openapi.yaml")):
        if spec_file.exists():
            _, _, ops = parse_openapi(spec_file)
            for op in ops:
                heldout_ops.add(op.operation_id)
                heldout_paths.add(f"{op.method} {op.path}")

    pairs: list[dict] = []
    calib_chunks: list[str] = []

    for row in s2_rows:
        user_prompt = row["messages"][1]["content"]
        first_line = user_prompt.splitlines()[0]
        for op_id in heldout_ops:
            assert f"id={op_id})" not in first_line, f"Leakage: {op_id}"
        for mp in heldout_paths:
            assert f"OPERATION: {mp} " not in first_line, f"Leakage: {mp}"

        chosen_obj = _to_short_codes(json.loads(row["messages"][2]["content"]))
        rejected_obj = _to_short_codes(_make_rejected(user_prompt, chosen_obj, rng))

        chosen_str = json.dumps(chosen_obj, ensure_ascii=False)
        rejected_str = json.dumps(rejected_obj, ensure_ascii=False)
        pairs.append(
            {
                "system": SYSTEM_PROMPT,
                "prompt": user_prompt,
                "chosen": chosen_str,
                "rejected": rejected_str,
            }
        )
        calib_chunks.append(f"### AUDIT INPUT\n{user_prompt}\n### AUDIT OUTPUT\n{chosen_str}\n")

    with OUT_ORPO.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    OUT_CALIB.write_text("\n".join(calib_chunks), encoding="utf-8")
    n_hard = sum(1 for p in pairs if '"contextual_threats": []' in p["chosen"])
    n_multi = sum(1 for p in pairs if len(json.loads(p["chosen"])["contextual_threats"]) == 2)
    print(f"Built {len(pairs)} zero-leakage ORPO preference pairs ({n_hard} hardened FP-rejection, {len(pairs)-n_hard} vuln, {n_multi} multi-threat) -> {OUT_ORPO}")


if __name__ == "__main__":
    main()
