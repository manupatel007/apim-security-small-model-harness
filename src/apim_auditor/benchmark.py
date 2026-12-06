from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import AuditReport


def evaluate_report(report: AuditReport, ground_truth_path: str | Path) -> dict[str, Any]:
    """Compare an AuditReport against labeled ground truth to benchmark SLM effectiveness."""
    gt = json.loads(Path(ground_truth_path).read_text(encoding="utf-8"))
    gt_ops: dict[str, Any] = gt.get("operations", gt) if isinstance(gt, dict) else {}

    total_expected_owasp = 0
    matched_expected_owasp = 0
    total_semantic_checks = 0
    matched_semantic_checks = 0
    clean_ops_total = 0
    clean_ops_with_fp = 0

    json_valid_count = 0
    xml_emitted_count = 0
    xml_valid_count = 0
    latencies: list[float] = []
    tps_values: list[float] = []

    per_op_details: list[dict[str, Any]] = []

    for op_res in report.operations:
        op_id = op_res.operation.operation_id
        if op_res.slm_raw_json_valid:
            json_valid_count += 1
        if op_res.remediation_xml:
            xml_emitted_count += 1
            if (
                op_res.remediation_validation is not None
                and op_res.remediation_validation.is_well_formed
                and op_res.remediation_validation.is_valid_apim_tags
            ):
                xml_valid_count += 1

        latencies.append(op_res.slm_latency_sec)
        if op_res.slm_tokens_per_sec is not None:
            tps_values.append(op_res.slm_tokens_per_sec)

        expected = gt_ops.get(op_id)
        if not isinstance(expected, dict):
            continue

        raw_owasp = expected.get("expected_owasp_codes", expected.get("expected_owasp_prefixes", []))
        expected_owasp = [code.upper() for code in raw_owasp]
        is_hardened = bool(expected.get("is_hardened", expected.get("hardened", False)))

        found_owasp_text = " ".join(f.owasp_api.upper() for f in op_res.all_findings)
        found_rule_ids = [f.rule_id for f in op_res.all_findings]

        matched = [code for code in expected_owasp if code in found_owasp_text]
        total_expected_owasp += len(expected_owasp)
        matched_expected_owasp += len(matched)

        # Pure-SLM semantic checks (evaluate only SLM findings + priority summary)
        slm_text = " ".join(
            [op_res.priority_summary]
            + [f"{f.title} {f.description} {f.recommendation}" for f in op_res.slm_findings]
        ).lower()
        sem_checks = expected.get("slm_semantic_checks", [])
        sem_matched: list[str] = []
        sem_missed: list[str] = []
        for chk in sem_checks:
            total_semantic_checks += 1
            kws = [kw.lower() for kw in chk.get("any_keywords", [])]
            if any(kw in slm_text for kw in kws):
                matched_semantic_checks += 1
                sem_matched.append(chk["name"])
            else:
                sem_missed.append(chk["name"])

        fp_triggered = False
        if is_hardened:
            clean_ops_total += 1
            if len(op_res.all_findings) > 0:
                clean_ops_with_fp += 1
                fp_triggered = True

        per_op_details.append(
            {
                "operation_id": op_id,
                "is_hardened": is_hardened,
                "expected_owasp": expected_owasp,
                "matched_owasp": matched,
                "missed_owasp": [c for c in expected_owasp if c not in matched],
                "semantic_matched": sem_matched,
                "semantic_missed": sem_missed,
                "finding_count": len(op_res.all_findings),
                "det_count": len(op_res.deterministic_findings),
                "slm_count": len(op_res.slm_findings),
                "rule_ids": found_rule_ids,
                "false_positive_on_hardened": fp_triggered,
                "xml_valid": (
                    op_res.remediation_validation.is_well_formed
                    and op_res.remediation_validation.is_valid_apim_tags
                    if op_res.remediation_validation
                    else None
                ),
                "slm_latency_sec": op_res.slm_latency_sec,
            }
        )

    num_ops = max(len(report.operations), 1)
    recall = round((matched_expected_owasp / total_expected_owasp) * 100, 1) if total_expected_owasp else 100.0
    sem_recall = (
        round((matched_semantic_checks / total_semantic_checks) * 100, 1)
        if total_semantic_checks
        else None
    )
    fp_rate = round((clean_ops_with_fp / clean_ops_total) * 100, 1) if clean_ops_total else 0.0
    json_rate = round((json_valid_count / num_ops) * 100, 1)
    xml_rate = round((xml_valid_count / xml_emitted_count) * 100, 1) if xml_emitted_count else 100.0
    avg_latency = round(sum(latencies) / num_ops, 2)
    avg_tps = round(sum(tps_values) / len(tps_values), 2) if tps_values else None

    return {
        "model": report.model_name,
        "backend": report.backend,
        "operations_evaluated": len(report.operations),
        "owasp_recall_pct": recall,
        "slm_semantic_recall_pct": sem_recall,
        "slm_semantic_matched": matched_semantic_checks,
        "slm_semantic_total": total_semantic_checks,
        "hardened_false_positive_rate_pct": fp_rate,
        "slm_json_validity_pct": json_rate,
        "remediation_xml_validity_pct": xml_rate,
        "avg_slm_latency_sec": avg_latency,
        "avg_tokens_per_sec": avg_tps,
        "total_duration_sec": report.total_duration_sec,
        "per_operation": per_op_details,
    }


def format_benchmark_summary(metrics: dict[str, Any]) -> str:
    lines = [
        f"=== Benchmark Summary: {metrics['model']} ({metrics['backend']}) ===",
        f"  Operations Evaluated         : {metrics['operations_evaluated']}",
        f"  OWASP Threat Recall          : {metrics['owasp_recall_pct']}%",
    ]
    if metrics.get("slm_semantic_recall_pct") is not None:
        lines.append(
            f"  SLM Semantic Bug Recall      : {metrics['slm_semantic_recall_pct']}% "
            f"({metrics['slm_semantic_matched']}/{metrics['slm_semantic_total']})"
        )
    lines.extend(
        [
            f"  Hardened Op False Positives  : {metrics['hardened_false_positive_rate_pct']}%",
            f"  SLM JSON Validity            : {metrics['slm_json_validity_pct']}%",
            f"  Valid APIM XML Remediations  : {metrics['remediation_xml_validity_pct']}%",
            f"  Avg SLM Latency / Operation  : {metrics['avg_slm_latency_sec']}s",
            f"  Avg CPU Throughput           : {metrics['avg_tokens_per_sec'] or 'N/A'} tok/s",
            f"  Total Wall-Clock Time        : {metrics['total_duration_sec']}s",
            "",
            "Per-Operation Breakdown:",
        ]
    )
    for item in metrics["per_operation"]:
        status = (
            "HARDENED"
            if item["is_hardened"]
            else f"owasp {len(item['matched_owasp'])}/{len(item['expected_owasp'])}"
        )
        sem_total = len(item.get("semantic_matched", [])) + len(item.get("semantic_missed", []))
        sem_info = f" sem {len(item['semantic_matched'])}/{sem_total}" if sem_total > 0 else ""
        missed = f" | missed_owasp={item['missed_owasp']}" if item["missed_owasp"] else ""
        missed_sem = f" | missed_sem={item['semantic_missed']}" if item.get("semantic_missed") else ""
        fp = " | FALSE POSITIVE" if item["false_positive_on_hardened"] else ""
        lines.append(
            f"  - {item['operation_id']:<24} [{status}{sem_info}] det={item['det_count']} slm={item['slm_count']} "
            f"xml={item['xml_valid']} lat={item['slm_latency_sec']}s{missed}{missed_sem}{fp}"
        )
    return "\n".join(lines)
