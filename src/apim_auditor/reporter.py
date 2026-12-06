from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .models import AuditReport, Severity

SARIF_LEVEL_MAP = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
    Severity.INFO: "note",
}

SEVERITY_RANK = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def has_blocking_findings(report: AuditReport, fail_on_severity: str | None) -> bool:
    if not fail_on_severity:
        return False
    threshold = SEVERITY_RANK[Severity(fail_on_severity.lower())]
    return any(
        SEVERITY_RANK.get(f.severity, 0) >= threshold
        for op in report.operations
        for f in op.all_findings
    )


def render_pr_comment(
    report: AuditReport,
    fail_on_severity: str | None = "high",
) -> tuple[str, bool]:
    """Render a concise, developer-friendly PR comment / GitHub Step Summary.

    Returns (markdown_text, should_block). Developers are never gated when
    no findings meet or exceed fail_on_severity.
    """
    threshold = SEVERITY_RANK[Severity((fail_on_severity or "high").lower())]
    all_findings = [f for op in report.operations for f in op.all_findings]
    blocking = [f for f in all_findings if SEVERITY_RANK.get(f.severity, 0) >= threshold]
    advisory = [f for f in all_findings if SEVERITY_RANK.get(f.severity, 0) < threshold]
    should_block = len(blocking) > 0

    lines: list[str] = ["<!-- apim-slm-policy-gate -->"]
    if should_block:
        lines.extend(
            [
                f"## :x: Azure APIM Policy Gate — Action Required ({len(blocking)} blocking finding{'s' if len(blocking) != 1 else ''})",
                "",
                f"Audited **{len(report.operations)}** operation(s) in **{report.total_duration_sec:.1f}s** using `{report.model_name}` (`{report.backend}`). "
                f"Blocking threshold: **`{(fail_on_severity or 'high').upper()}+`**.",
            ]
        )
    else:
        lines.extend(
            [
                "## :white_check_mark: Azure APIM Policy Gate — Passed (Cleared to Merge)",
                "",
                f"Audited **{len(report.operations)}** operation(s) in **{report.total_duration_sec:.1f}s** using `{report.model_name}` (`{report.backend}`). "
                f"**0 blocking issues** found (threshold: `{(fail_on_severity or 'high').upper()}+`).",
            ]
        )

    lines.extend(
        [
            "",
            "| Operation | Route | Status | Findings (Det / SLM) | Latency |",
            "|---|---|---|---|---:|",
        ]
    )
    for op_res in report.operations:
        op = op_res.operation
        op_blocking = [f for f in op_res.all_findings if SEVERITY_RANK.get(f.severity, 0) >= threshold]
        if op_blocking:
            status_str = f":x: **BLOCKED** ({len(op_blocking)})"
        elif op_res.all_findings:
            status_str = f":information_source: Advisory ({len(op_res.all_findings)})"
        else:
            status_str = ":white_check_mark: Clean"
        lines.append(
            f"| `{op.operation_id}` | `{op.method} {op.path}` | {status_str} | "
            f"{len(op_res.deterministic_findings)} / {len(op_res.slm_findings)} | {op_res.slm_latency_sec:.1f}s |"
        )

    if should_block:
        lines.append("")
        lines.append("### Actionable Findings & Validated APIM XML Fixes")
        for op_res in report.operations:
            op_blocking = [f for f in op_res.all_findings if SEVERITY_RANK.get(f.severity, 0) >= threshold]
            if not op_blocking:
                continue
            op = op_res.operation
            lines.extend(["", f"#### `{op.method} {op.path}` (`{op.operation_id}`)"])
            if op_res.priority_summary:
                lines.append(f"> **Summary:** {op_res.priority_summary}")
                lines.append("")
            for f in op_blocking:
                lines.append(
                    f"- **[{f.severity.value.upper()}] `{f.rule_id}` ({f.source}) — {f.title}** *({f.owasp_api})*"
                )
                lines.append(f"  - **Why it matters:** {f.description}")
                if f.recommendation:
                    lines.append(f"  - **How to fix:** {f.recommendation}")
            if op_res.remediation_xml:
                val = op_res.remediation_validation
                badge = (
                    "Schema-Validated APIM XML"
                    if (val and val.is_well_formed and val.is_valid_apim_tags)
                    else "Suggested APIM XML"
                )
                lines.extend(
                    [
                        "",
                        f"<details><summary>Copy-pasteable Remediation Patch ({badge})</summary>",
                        "",
                        "```xml",
                        op_res.remediation_xml,
                        "```",
                        "</details>",
                    ]
                )
    elif advisory:
        lines.extend(
            [
                "",
                f"<details><summary>Non-blocking advisory notes ({len(advisory)}) — does NOT gate merge</summary>",
                "",
            ]
        )
        for op_res in report.operations:
            for f in op_res.all_findings:
                lines.append(
                    f"- `{op_res.operation.operation_id}` **[{f.severity.value.upper()}] `{f.rule_id}`**: {f.title} — {f.recommendation}"
                )
        lines.append("</details>")

    return "\n".join(lines) + "\n", should_block


def render_markdown(report: AuditReport) -> str:
    all_findings = [f for op in report.operations for f in op.all_findings]
    sev_counts = Counter(f.severity.value for f in all_findings)

    lines: list[str] = [
        f"# Azure APIM Security Audit Report - {report.api_title} (v{report.api_version})",
        "",
        f"- **Model:** `{report.model_name}` (`{report.backend}`)",
        f"- **Operations Audited:** {len(report.operations)}",
        f"- **Total Findings:** {len(all_findings)} "
        f"(Critical: {sev_counts['critical']}, High: {sev_counts['high']}, "
        f"Medium: {sev_counts['medium']}, Low: {sev_counts['low']})",
        f"- **Total Duration:** {report.total_duration_sec:.2f}s",
        "",
        "## Summary Table",
        "",
        "| Operation | Method | Path | Det. Findings | SLM Findings | XML Valid | SLM Latency |",
        "|-----------|--------|------|---------------|--------------|-----------|-------------|",
    ]

    for op_res in report.operations:
        val_status = "N/A"
        if op_res.remediation_validation is not None:
            if op_res.remediation_validation.is_well_formed and op_res.remediation_validation.is_valid_apim_tags:
                val_status = "PASS"
            else:
                val_status = f"FAIL ({op_res.remediation_validation.error})"
        lat = f"{op_res.slm_latency_sec:.2f}s"
        if op_res.slm_tokens_per_sec:
            lat += f" ({op_res.slm_tokens_per_sec} tok/s)"
        lines.append(
            f"| `{op_res.operation.operation_id}` | `{op_res.operation.method}` | `{op_res.operation.path}` "
            f"| {len(op_res.deterministic_findings)} | {len(op_res.slm_findings)} | {val_status} | {lat} |"
        )

    lines.append("")
    lines.append("## Detailed Findings by Operation")

    for op_res in report.operations:
        op = op_res.operation
        lines.extend(
            [
                "",
                f"### `{op.method} {op.path}` (`{op.operation_id}`)",
                f"- **Policy Inheritance Chain:** {', '.join(op_res.policy_sources) or 'none'}",
            ]
        )
        if op_res.priority_summary:
            lines.append(f"- **Priority Summary:** {op_res.priority_summary}")
        if op_res.slm_error:
            lines.append(f"- **SLM Error:** `{op_res.slm_error}`")

        if not op_res.all_findings:
            lines.append("- **Status:** No security issues identified.")
        else:
            lines.append("")
            for f in op_res.all_findings:
                lines.append(
                    f"- **[{f.severity.value.upper()}] `{f.rule_id}` ({f.source}) - {f.title}** *(OWASP: {f.owasp_api})*"
                )
                lines.append(f"  - {f.description}")
                if f.evidence:
                    lines.append(f"  - *Evidence:* `{f.evidence}`")
                if f.recommendation:
                    lines.append(f"  - *Recommendation:* {f.recommendation}")

        if op_res.remediation_xml:
            val_note = ""
            if op_res.remediation_validation is not None:
                ok = op_res.remediation_validation.is_well_formed and op_res.remediation_validation.is_valid_apim_tags
                val_note = " (Schema Validated)" if ok else f" (Validation Warning: {op_res.remediation_validation.error})"
            lines.extend(
                [
                    "",
                    f"**Suggested Azure APIM Policy Patch{val_note}:**",
                    "```xml",
                    op_res.remediation_xml,
                    "```",
                ]
            )

    return "\n".join(lines) + "\n"


def render_sarif(report: AuditReport, openapi_uri: str = "openapi.yaml") -> str:
    """Render findings in SARIF 2.1.0 format for CI/CD security dashboards."""
    rules_by_id: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []

    for op_res in report.operations:
        op = op_res.operation
        for f in op_res.all_findings:
            if f.rule_id not in rules_by_id:
                rules_by_id[f.rule_id] = {
                    "id": f.rule_id,
                    "name": f.title,
                    "shortDescription": {"text": f.title},
                    "fullDescription": {"text": f.description},
                    "properties": {"tags": [f.owasp_api, f.source]},
                }
            results.append(
                {
                    "ruleId": f.rule_id,
                    "level": SARIF_LEVEL_MAP.get(f.severity, "warning"),
                    "message": {
                        "text": f"[{op.method} {op.path}] {f.description} Recommendation: {f.recommendation}"
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": openapi_uri},
                            },
                            "logicalLocations": [
                                {
                                    "fullyQualifiedName": f"{op.method} {op.path}",
                                    "name": op.operation_id,
                                    "kind": "operation",
                                }
                            ],
                        }
                    ],
                }
            )

    sarif_doc = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "apim-slm-auditor",
                        "version": "0.1.0",
                        "informationUri": "https://owasp.org/API-Security/",
                        "rules": list(rules_by_id.values()),
                    }
                },
                "results": results,
            }
        ],
    }
    return json.dumps(sarif_doc, indent=2)
