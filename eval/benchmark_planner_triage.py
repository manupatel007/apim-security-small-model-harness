from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apim_auditor.compliance_harness import ComplianceHarness
from apim_auditor.mock_apim import MockAPIMGateway
from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.rules import run_deterministic_rules
from apim_auditor.slm import SLMClient
from apim_auditor.verification_models import (
    INTENT_METADATA,
    PLANNER_JSON_SCHEMA,
    PLANNER_SYSTEM_PROMPT,
    TRIAGE_JSON_SCHEMA,
    TRIAGE_SYSTEM_PROMPT,
    ThreatVerificationPlan,
    VerificationIntent,
    build_verification_plan,
)
from eval.llm_judge_arena import parse_audit_markdown
from training.build_planner_dataset import format_planner_user_prompt, format_triage_user_prompt


def _call_json(base_url: str, model: str, sys_prompt: str, user_prompt: str, schema: dict[str, Any], max_tokens: int) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "repeat_penalty": 1.1,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "eval_out", "strict": True, "schema": schema},
        },
    }
    resp = httpx.post(f"{base_url}/chat/completions", json=payload, timeout=180.0)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def evaluate_model(
    label: str,
    gguf_path: Path,
    operations: list[Any],
    policies: dict[str, Any],
    gt_plans: dict[str, ThreatVerificationPlan],
    triage_cases: list[dict[str, Any]],
    mock_gw: MockAPIMGateway,
    llama_server_bin: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    client = SLMClient(
        backend="llamacpp",
        model=label,
        model_path=str(gguf_path),
        llama_server_bin=llama_server_bin,
        ctx_size=3072,
        max_tokens=360,
        temperature=0.0,
        timeout=180.0,
    )
    client.start()
    harness = ComplianceHarness(base_url=mock_gw.base_url)

    tp, fp, fn = 0, 0, 0
    stride_ok, stride_total = 0, 0
    hardened_total, hardened_correct = 0, 0
    live_blindspots_found = 0
    live_false_checks_on_hardened = 0
    plan_latencies: list[float] = []
    plan_details: list[dict[str, Any]] = []

    triage_correct = 0
    triage_details: list[dict[str, Any]] = []

    try:
        # 1. [TASK:PLAN] across all 30 strictly held-out operations + live MockAPIMGateway execution!
        for op in operations:
            pol = policies[op.operation_id]
            gt_plan = gt_plans[op.operation_id]
            gt_is_hardened = (gt_plan.risk_tier == "HARDENED")
            gt_codes = set() if gt_is_hardened else {i.intent_code for i in gt_plan.intents}

            det_signals = [f"{d.rule_id}: {d.title}" for d in run_deterministic_rules(op, pol)]
            prompt = format_planner_user_prompt(
                op.method,
                op.path,
                op.operation_id,
                op.request_fields[:12],
                op.response_fields[:12],
                op.declared_security_scopes,
                pol.full_xml[:1500],
                static_signals=det_signals,
            )
            ts = time.perf_counter()
            out = _call_json(client.base_url, label, PLANNER_SYSTEM_PROMPT, prompt, PLANNER_JSON_SCHEMA, max_tokens=420)
            plan_latencies.append(time.perf_counter() - ts)
            if out is None:
                out = {"policy_analysis": "truncated", "intents": [], "risk_tier": "LOW"}

            pred_intents_raw = out.get("intents", [])
            pred_codes = {it["intent_code"] for it in pred_intents_raw}

            if gt_is_hardened:
                hardened_total += 1
                if out.get("risk_tier") == "HARDENED" and len(pred_codes) == 0:
                    hardened_correct += 1
                else:
                    live_false_checks_on_hardened += len(pred_codes)
            else:
                tp += len(pred_codes & gt_codes)
                fp += len(pred_codes - gt_codes)
                fn += len(gt_codes - pred_codes)

            # Check STRIDE accuracy on emitted intents (comparing against canonical INTENT_METADATA stride)
            for it in pred_intents_raw:
                code = it["intent_code"]
                if code in INTENT_METADATA:
                    stride_total += 1
                    if it["stride_code"] == INTENT_METADATA[code]["stride"]:
                        stride_ok += 1

            # Compile model's planned intents & run LIVE against MockAPIMGateway!
            mock_gw.reset_counters()
            compiled_intents = [
                VerificationIntent(
                    intent_id=f"{op.operation_id}::{it['intent_code']}::{j}",
                    intent_code=it["intent_code"],
                    stride_code=it["stride_code"],
                    owasp_code=it["owasp_code"],
                    hypothesis=it["hypothesis"],
                    target_headers=it.get("target_headers", []),
                    target_fields=it.get("target_fields", []),
                )
                for j, it in enumerate(pred_intents_raw)
            ]
            exec_plan = ThreatVerificationPlan(
                operation_id=op.operation_id,
                method=op.method,
                path=op.path,
                risk_tier=out["risk_tier"],
                intents=compiled_intents,
            )
            rep = harness.run_plan(exec_plan)
            if not gt_is_hardened:
                live_blindspots_found += rep.confirmed_blindspots

            plan_details.append({
                "operation_id": op.operation_id,
                "gt_hardened": gt_is_hardened,
                "gt_codes": sorted(gt_codes),
                "pred_risk_tier": out["risk_tier"],
                "pred_codes": sorted(pred_codes),
                "live_confirmed_blindspots": rep.confirmed_blindspots,
            })

        # 2. [TASK:TRIAGE] across 15 real closed-loop observations (5 CONFIRMED, 5 BACKEND_MITIGATED, 5 HARDENED)
        for tc in triage_cases:
            prompt = format_triage_user_prompt(
                tc["method"],
                tc["path"],
                tc["op_id"],
                tc["intent_code"],
                tc["hypothesis"],
                tc["request_summary"],
                tc["observed_status"],
                tc["observed_headers"],
                tc["observed_json_keys"],
            )
            out = _call_json(client.base_url, label, TRIAGE_SYSTEM_PROMPT, prompt, TRIAGE_JSON_SCHEMA, max_tokens=220)
            if out is None:
                out = {"verdict": "INCONCLUSIVE", "priority": "NONE", "executive_summary": "truncated"}
            ok = (out["verdict"] == tc["expected_verdict"])
            if ok:
                triage_correct += 1
            triage_details.append({
                "op_id": tc["op_id"],
                "intent_code": tc["intent_code"],
                "expected": tc["expected_verdict"],
                "predicted": out["verdict"],
                "priority": out["priority"],
                "ok": ok,
                "summary": out["executive_summary"],
            })
    finally:
        client.close()

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    stride_acc = stride_ok / max(1, stride_total)
    hard_spec = hardened_correct / max(1, hardened_total)
    triage_acc = triage_correct / max(1, len(triage_cases))

    metrics = {
        "model": label,
        "size_mb": round(gguf_path.stat().st_size / (1024 * 1024), 1),
        "intent_precision_pct": round(100.0 * prec, 1),
        "intent_recall_pct": round(100.0 * rec, 1),
        "intent_f1_pct": round(100.0 * f1, 1),
        "stride_accuracy_pct": round(100.0 * stride_acc, 1),
        "hardened_specificity_pct": round(100.0 * hard_spec, 1),
        "hardened_correct": f"{hardened_correct}/{hardened_total}",
        "live_blindspots_discovered": live_blindspots_found,
        "triage_accuracy_pct": round(100.0 * triage_acc, 1),
        "triage_correct": f"{triage_correct}/{len(triage_cases)}",
        "avg_plan_latency_sec": round(sum(plan_latencies) / max(1, len(plan_latencies)), 2),
        "wall_time_sec": round(time.perf_counter() - t0, 1),
        "plan_details": plan_details,
        "triage_details": triage_details,
    }
    print(
        f"  [{label:22s}] Intent F1={metrics['intent_f1_pct']:5.1f}% (P={metrics['intent_precision_pct']:5.1f}% R={metrics['intent_recall_pct']:5.1f}%) | "
        f"STRIDE={metrics['stride_accuracy_pct']:5.1f}% | Hardened={metrics['hardened_correct']} ({metrics['hardened_specificity_pct']:5.1f}%) | "
        f"LiveBlindspots={live_blindspots_found} | Triage={metrics['triage_correct']} ({metrics['triage_accuracy_pct']:5.1f}%) | "
        f"AvgLat={metrics['avg_plan_latency_sec']:.2f}s",
        flush=True,
    )
    return metrics


def _build_real_triage_cases(
    operations: list[Any],
    policies: dict[str, Any],
    gt_plans: dict[str, ThreatVerificationPlan],
) -> list[dict[str, Any]]:
    """Harvest 15 real closed-loop HTTP observations from MockAPIMGateway (5 per verdict)."""
    confirmed: list[dict[str, Any]] = []
    mitigated: list[dict[str, Any]] = []
    hardened: list[dict[str, Any]] = []

    bola_ops = {
        op.operation_id
        for op in operations
        if any(i.intent_code == "INT_BOLA_" for i in gt_plans[op.operation_id].intents)
    }
    with MockAPIMGateway(operations, policies, backend_mitigated_ops=bola_ops) as gw:
        harness = ComplianceHarness(base_url=gw.base_url)
        for op in operations:
            plan = gt_plans[op.operation_id]
            imap = {i.intent_id: i for i in plan.intents}
            rep = harness.run_plan(plan)
            for obs in rep.observations:
                it = imap[obs.intent_id]
                entry = {
                    "op_id": op.operation_id,
                    "method": op.method,
                    "path": op.path,
                    "intent_code": obs.intent_code,
                    "hypothesis": it.hypothesis,
                    "request_summary": obs.request_summary,
                    "observed_status": obs.observed_status,
                    "observed_headers": obs.observed_headers,
                    "observed_json_keys": obs.observed_json_keys,
                    "expected_verdict": obs.verdict,
                }
                if obs.verdict == "CONFIRMED_BLINDSPOT" and len(confirmed) < 5:
                    confirmed.append(entry)
                elif obs.verdict == "BACKEND_MITIGATED" and len(mitigated) < 5:
                    mitigated.append(entry)
                elif obs.verdict == "HARDENED_VERIFIED" and len(hardened) < 5:
                    hardened.append(entry)
    return confirmed + mitigated + hardened


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark Adapter B ([TASK:PLAN] + [TASK:TRIAGE]) on samples_heldout/.")
    parser.add_argument("--model-path", type=Path, default=None, help="Evaluate a single custom GGUF model path")
    parser.add_argument("--model-label", default="0.5B-AdapterB-v3-ORPO-Full", help="Label for --model-path")
    parser.add_argument("--llama-server", default=None, help="Optional explicit llama-server binary path")
    parser.add_argument("--slm-report", type=Path, default=Path("reports/heldout-v5-orpo2k-0.5b.md"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/planner-triage-benchmark.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/planner-triage-benchmark.json"))
    args = parser.parse_args()

    _, _, operations = parse_openapi(Path("samples_heldout/openapi.yaml"))
    policies = {op.operation_id: resolve_effective_policy(op.operation_id, Path("samples_heldout/policies")) for op in operations}
    slm_parsed = parse_audit_markdown(args.slm_report) if args.slm_report.exists() else {}

    gt_plans: dict[str, ThreatVerificationPlan] = {}
    for op in operations:
        pol = policies[op.operation_id]
        det = run_deterministic_rules(op, pol)
        slm_txt = slm_parsed[op.operation_id].raw_block if op.operation_id in slm_parsed else ""
        gt_plans[op.operation_id] = build_verification_plan(op, pol, det, slm_summary_text=slm_txt)

    triage_cases = _build_real_triage_cases(operations, policies, gt_plans)
    print(f"Prepared 30 held-out PLAN ops + {len(triage_cases)} real closed-loop TRIAGE cases.\n", flush=True)

    if args.model_path is not None:
        candidates = [(args.model_label, args.model_path)]
    else:
        candidates = [
            ("0.5B-AdapterB-v2-ORPO", Path("models/apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf")),
            ("Qwen0.5B-ZeroShot", Path("models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf")),
            ("Qwen1.5B-ZeroShot", Path("models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")),
        ]

    all_metrics: list[dict[str, Any]] = []
    with MockAPIMGateway(operations, policies, backend_mitigated_ops={"iotDeviceCommandBola"}) as mock_gw:
        for label, path in candidates:
            all_metrics.append(
                evaluate_model(label, path, operations, policies, gt_plans, triage_cases, mock_gw, llama_server_bin=args.llama_server)
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")

    lines = [
        "# Phase-2 Benchmark: `0.5B Adapter B` (`[TASK:PLAN]` + `[TASK:TRIAGE]`) on `samples_heldout/`",
        "",
        "Evaluated on all **30 strictly held-out operations** (`samples_heldout/`) with live execution against `MockAPIMGateway` + **15 real closed-loop triage cases** (5 `CONFIRMED_BLINDSPOT`, 5 `BACKEND_MITIGATED`, 5 `HARDENED_VERIFIED`).",
        "",
        "| Model | Size | Intent F1 | Precision / Recall | STRIDE Acc | Hardened Specificity (10 ops) | Live Blindspots Found | Triage Verdict Acc (15) | Avg Plan Lat |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in all_metrics:
        lines.append(
            f"| **{m['model']}** | {m['size_mb']} MiB | **{m['intent_f1_pct']}%** | "
            f"{m['intent_precision_pct']}% / {m['intent_recall_pct']}% | **{m['stride_accuracy_pct']}%** | "
            f"**{m['hardened_correct']} ({m['hardened_specificity_pct']}%)** | **{m['live_blindspots_discovered']}** | "
            f"**{m['triage_correct']} ({m['triage_accuracy_pct']}%)** | {m['avg_plan_latency_sec']}s |"
        )

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out_md} and {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
