from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.rules import run_deterministic_rules
from apim_auditor.slm import SLMClient

TARGET_OPS = [
    "legacyCustomerReadV1",
    "eventHubAuthLeak",
    "crypticMassAssignmentPatch",
    "conditionalAuthBypassDebug",
    "iotDeviceCommandBola",
]

THREAT_MODEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_tier": {"type": "string", "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW"]},
        "assets_at_risk": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {"type": "string", "minLength": 3, "maxLength": 60},
        },
        "stride_threats": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "stride_category": {
                        "type": "string",
                        "enum": [
                            "Spoofing",
                            "Tampering",
                            "Repudiation",
                            "Information Disclosure",
                            "Denial of Service",
                            "Elevation of Privilege",
                        ],
                    },
                    "owasp_api": {
                        "type": "string",
                        "enum": [
                            "API1:2023",
                            "API2:2023",
                            "API3:2023",
                            "API4:2023",
                            "API5:2023",
                            "API6:2023",
                            "API7:2023",
                            "API8:2023",
                            "API9:2023",
                            "API10:2023",
                        ],
                    },
                    "weakness_summary": {"type": "string", "minLength": 15, "maxLength": 180},
                    "business_impact": {"type": "string", "minLength": 15, "maxLength": 160},
                    "expected_safe_behavior": {"type": "string", "minLength": 15, "maxLength": 180},
                },
                "required": [
                    "stride_category",
                    "owasp_api",
                    "weakness_summary",
                    "business_impact",
                    "expected_safe_behavior",
                ],
            },
        },
        "defensive_qa_assertions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {"type": "string", "minLength": 15, "maxLength": 160},
        },
        "executive_brief": {"type": "string", "minLength": 20, "maxLength": 220},
    },
    "required": ["risk_tier", "assets_at_risk", "stride_threats", "defensive_qa_assertions", "executive_brief"],
}

SYSTEM_PROMPT = (
    "You are a defensive API security architect generating personalized STRIDE threat models "
    "and defensive compliance verification plans for flagged Azure APIM endpoints. "
    "Ground every asset, weakness, and QA assertion strictly in the provided OpenAPI fields and APIM XML policy. "
    "Do NOT generate exploit payloads, attack commands, or offensive scripts; focus solely on architectural risk, "
    "business impact, and expected safe gateway behavior for engineering teams. Return ONLY valid JSON."
)


def run_model_eval(model_label: str, gguf_path: Path, ops_data: list[tuple[Any, str, list[str]]]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    client = SLMClient(
        backend="llamacpp",
        model=model_label,
        model_path=str(gguf_path),
        ctx_size=3072,
        max_tokens=480,
        temperature=0.0,
        timeout=180.0,
    )
    client.start()
    try:
        for op, xml_str, det_titles in ops_data:
            t0 = time.perf_counter()
            prompt = (
                f"OPERATION: {op.method} {op.path} (id={op.operation_id})\n"
                f"REQUEST_FIELDS: {', '.join(op.request_fields[:12]) or 'none'}\n"
                f"RESPONSE_FIELDS: {', '.join(op.response_fields[:12]) or 'none'}\n"
                f"DECLARED_SCOPES: {', '.join(op.declared_security_scopes) or 'none'}\n"
                f"PRE-FLAGGED STATIC FINDINGS: {'; '.join(det_titles) or 'none'}\n"
                f"EFFECTIVE_APIM_POLICY_XML:\n{xml_str[:1600]}\n\n"
                f"Produce a concise, endpoint-specific defensive STRIDE threat model and expected-safe-behavior "
                f"QA checklist for this API's engineering owner."
            )
            payload = {
                "model": model_label,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 480,
                "repeat_penalty": 1.1,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "threat_model", "strict": True, "schema": THREAT_MODEL_SCHEMA},
                },
            }
            resp = httpx.post(f"{client.base_url}/chat/completions", json=payload, timeout=180.0)
            resp.raise_for_status()
            body = resp.json()
            raw = body["choices"][0]["message"]["content"]
            parsed = json.loads(raw)
            lat = round(time.perf_counter() - t0, 2)
            # Measure grounding: how many real spec/XML tokens appear in the generated threat model
            combined = json.dumps(parsed).lower()
            spec_tokens = [f.lower() for f in (op.request_fields + op.response_fields) if len(f) >= 3]
            grounded_fields = sorted({t for t in spec_tokens if t in combined})
            results.append({
                "operation_id": op.operation_id,
                "latency_sec": lat,
                "grounded_fields": grounded_fields,
                "threat_model": parsed,
            })
            print(
                f"  [{model_label}] {op.operation_id:28s} | {lat:5.2f}s | tier={parsed['risk_tier']:8s} | "
                f"threats={len(parsed['stride_threats'])} | grounded_fields={grounded_fields}",
                flush=True,
            )
    finally:
        client.close()
    return results


def main() -> None:
    _, _, operations = parse_openapi(Path("samples_heldout/openapi.yaml"))
    op_map = {op.operation_id: op for op in operations}
    ops_data: list[tuple[Any, str, list[str]]] = []
    for oid in TARGET_OPS:
        op = op_map[oid]
        pol = resolve_effective_policy(oid, Path("samples_heldout/policies"))
        det = run_deterministic_rules(op, pol)
        ops_data.append((op, pol.full_xml, [f"{d.rule_id}: {d.title}" for d in det]))

    models = [
        ("0.5B-v5-orpo2k", Path("models/apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf")),
        ("Qwen1.5B-ZeroShot", Path("models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")),
    ]
    all_out: dict[str, Any] = {}
    for label, path in models:
        print(f"\n=== Evaluating Personalized Threat Modeling: {label} ({path.name}) ===", flush=True)
        all_out[label] = run_model_eval(label, path, ops_data)

    out_json = Path("reports/threat-model-eval.json")
    out_json.write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    # Render side-by-side Markdown report
    lines = [
        "# Personalized Defensive Threat Modeling Evaluation (`0.5B-v5-orpo2k` vs `Qwen1.5B-ZeroShot`)",
        "",
        "Tested across 5 flagged held-out endpoints from `samples_heldout/` using an unseen STRIDE + Defensive QA Assertion JSON schema (zero task-specific fine-tuning on this schema).",
        "",
    ]
    for idx, oid in enumerate(TARGET_OPS):
        lines.append(f"## `{oid}`")
        for label, _ in models:
            item = all_out[label][idx]
            tm = item["threat_model"]
            lines.append(f"### {label} ({item['latency_sec']}s | Risk: `{tm['risk_tier']}` | Grounded fields: `{item['grounded_fields']}`)")
            lines.append(f"- **Assets at Risk:** {', '.join(tm['assets_at_risk'])}")
            lines.append(f"- **Executive Brief:** {tm['executive_brief']}")
            for st in tm["stride_threats"]:
                lines.append(
                    f"- **[{st['stride_category']} / {st['owasp_api']}]** {st['weakness_summary']} "
                    f"*Impact:* {st['business_impact']} *Expected Safe Gateway Behavior:* {st['expected_safe_behavior']}"
                )
            lines.append("- **Defensive QA Assertions:** " + " | ".join(tm["defensive_qa_assertions"]))
            lines.append("")

    out_md = Path("reports/threat-model-eval.md")
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved -> {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
