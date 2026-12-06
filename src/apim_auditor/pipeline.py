from __future__ import annotations

import time
from pathlib import Path

from .models import AuditReport, Finding, OperationAuditResult
from .parser import parse_openapi, resolve_effective_policy
from .remediator import synthesize_apim_patch
from .rules import run_cross_operation_rules, run_deterministic_rules
from .slm import SLMClient
from .validator import clean_xml_snippet, validate_apim_xml


def run_audit(
    openapi_path: str | Path,
    policy_dir: str | Path,
    slm_client: SLMClient | None = None,
    skip_slm: bool = False,
) -> AuditReport:
    """Execute end-to-end OpenAPI + Azure APIM hybrid security audit."""
    t_start = time.perf_counter()
    api_title, api_version, operations = parse_openapi(openapi_path)

    results: list[OperationAuditResult] = []
    use_slm = not skip_slm and slm_client is not None

    policies_by_op = {op.operation_id: resolve_effective_policy(op.operation_id, policy_dir) for op in operations}
    cross_op_findings = run_cross_operation_rules(operations, policies_by_op)

    if use_slm and slm_client is not None:
        slm_client.start()

    try:
        for op in operations:
            effective_policy = policies_by_op[op.operation_id]
            det_findings = [
                *run_deterministic_rules(op, effective_policy),
                *cross_op_findings.get(op.operation_id, []),
            ]

            slm_findings: list[Finding] = []
            remediation_xml = ""
            remediation_val = None
            priority_summary = ""
            slm_latency = 0.0
            slm_tps = None
            raw_json_valid = True
            slm_error = ""

            if use_slm and slm_client is not None:
                slm_res = slm_client.analyze(op, effective_policy, det_findings)
                slm_latency = slm_res.latency_sec
                slm_tps = slm_res.tokens_per_sec
                raw_json_valid = slm_res.raw_json_valid
                slm_error = slm_res.error

                if slm_res.output is not None:
                    policy_lower = effective_policy.full_xml.lower()
                    for idx, threat in enumerate(slm_res.output.contextual_threats, start=1):
                        threat_text = f"{threat.title} {threat.description}".lower()
                        # Grounding guard 1: filter hallucinated request-body findings on bodyless operations
                        if not op.has_request_body and "request body" in threat_text:
                            continue
                        # Grounding guard 2: filter hallucinated response-body leakage on response-less operations
                        if not op.response_fields and any(
                            phrase in threat_text
                            for phrase in ("response_fields", "returned in the response", "in the response body", "response exposes")
                        ):
                            continue
                        # Grounding guard 3: filter hallucinated APIM policy tag references not present in XML
                        hallucinated_tag = False
                        for guarded_tag in ("rewrite-uri", "send-request", "cache-lookup", "cache-store", "log-to-eventhub"):
                            if guarded_tag in threat_text and f"<{guarded_tag}" not in policy_lower:
                                hallucinated_tag = True
                                break
                        if hallucinated_tag:
                            continue
                        slm_findings.append(
                            Finding(
                                rule_id=f"SLM-{idx:03d}",
                                title=threat.title,
                                severity=threat.severity,
                                owasp_api=threat.owasp_api,
                                source="slm",
                                description=threat.description,
                                recommendation=threat.recommendation,
                            )
                        )
                    if slm_res.output.remediation_xml:
                        remediation_xml = clean_xml_snippet(slm_res.output.remediation_xml)
                    elif det_findings or slm_findings:
                        remediation_xml = synthesize_apim_patch(
                            op=op,
                            policy=effective_policy,
                            det_findings=det_findings,
                            slm_actions=slm_res.output.remediation_actions,
                            rate_limit_calls=slm_res.output.recommended_rate_limit_rpm,
                        )
                    if remediation_xml:
                        remediation_val = validate_apim_xml(remediation_xml)
                    if not det_findings and not slm_findings:
                        priority_summary = "Endpoint is properly hardened; no gateway remediation required."
                    else:
                        priority_summary = slm_res.output.priority_summary
                elif det_findings:
                    remediation_xml = synthesize_apim_patch(
                        op=op,
                        policy=effective_policy,
                        det_findings=det_findings,
                        slm_actions=[],
                        rate_limit_calls=None,
                    )
                    if remediation_xml:
                        remediation_val = validate_apim_xml(remediation_xml)

            results.append(
                OperationAuditResult(
                    operation=op,
                    policy_sources=effective_policy.sources,
                    effective_policy_xml=effective_policy.full_xml,
                    deterministic_findings=det_findings,
                    slm_findings=slm_findings,
                    remediation_xml=remediation_xml,
                    remediation_validation=remediation_val,
                    priority_summary=priority_summary,
                    slm_latency_sec=slm_latency,
                    slm_tokens_per_sec=slm_tps,
                    slm_raw_json_valid=raw_json_valid,
                    slm_error=slm_error,
                )
            )
    finally:
        if use_slm and slm_client is not None:
            slm_client.close()

    return AuditReport(
        api_title=api_title,
        api_version=api_version,
        model_name="none" if (skip_slm or slm_client is None) else slm_client.model,
        backend="deterministic-only" if (skip_slm or slm_client is None) else slm_client.backend,
        operations=results,
        total_duration_sec=round(time.perf_counter() - t_start, 3),
    )
