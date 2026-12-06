from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .compliance_harness import (
    DEFAULT_ALLOWED_HOSTS,
    ComplianceHarness,
    render_nightly_verification_markdown,
)
from .mock_apim import MockAPIMGateway
from .parser import parse_openapi, resolve_effective_policy
from .pipeline import run_audit
from .remediator import synthesize_apim_patch
from .rules import run_deterministic_rules
from .slm import SLMClient
from .validator import validate_apim_xml
from .verification_models import (
    TRIAGE_JSON_SCHEMA,
    TRIAGE_SYSTEM_PROMPT,
    EndpointVerificationReport,
    build_verification_plan,
)


@dataclass
class VerificationRunResult:
    suite_name: str
    target_env: str
    reports: list[EndpointVerificationReport]
    remediation_xml_by_op: dict[str, str] = field(default_factory=dict)
    triage_notes_by_check: dict[str, dict[str, Any]] = field(default_factory=dict)
    duration_sec: float = 0.0

    @property
    def total_checks(self) -> int:
        return sum(len(r.observations) for r in self.reports)

    @property
    def confirmed_blindspots(self) -> int:
        return sum(r.confirmed_blindspots for r in self.reports)

    @property
    def backend_mitigated(self) -> int:
        return sum(r.backend_mitigated for r in self.reports)

    @property
    def hardened_verified(self) -> int:
        return sum(r.hardened_verified for r in self.reports)

    @property
    def hardened_false_positives(self) -> int:
        return sum(1 for r in self.reports if r.risk_tier == "HARDENED" and r.confirmed_blindspots > 0)

    def to_markdown(self) -> str:
        base_md = render_nightly_verification_markdown(
            self.reports,
            suite_name=self.suite_name,
            target_env=self.target_env,
        )
        if not self.triage_notes_by_check and not self.remediation_xml_by_op:
            return base_md

        lines = [base_md, "---", "## Actionable Remediation & AI Triage Annex", ""]
        for rep in self.reports:
            op_id = rep.operation_id
            op_triage = [
                (k, v) for k, v in self.triage_notes_by_check.items() if k.startswith(f"{op_id}::")
            ]
            rem_xml = self.remediation_xml_by_op.get(op_id)
            if not op_triage and not rem_xml:
                continue
            lines.append(f"### `{op_id}` (`{rep.method} {rep.path}`)")
            for key, note in op_triage:
                intent = key.split("::", 1)[1]
                lines.append(
                    f"- **Adapter B Triage (`{intent}`):** `{note.get('verdict', 'UNKNOWN')}` "
                    f"(priority `{note.get('priority', 'P2')}`) — {note.get('executive_summary', '')}"
                )
            if rem_xml:
                lines.append("")
                lines.append("```xml")
                lines.append(rem_xml)
                lines.append("```")
            lines.append("")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "target_env": self.target_env,
            "duration_sec": round(self.duration_sec, 3),
            "summary": {
                "operations": len(self.reports),
                "total_checks": self.total_checks,
                "confirmed_blindspots": self.confirmed_blindspots,
                "backend_mitigated": self.backend_mitigated,
                "hardened_verified": self.hardened_verified,
                "hardened_false_positives": self.hardened_false_positives,
            },
            "endpoints": [r.model_dump() for r in self.reports],
            "triage_notes": self.triage_notes_by_check,
            "remediation_xml": self.remediation_xml_by_op,
        }


def _run_adapter_b_triage(
    triage_client: SLMClient,
    reports: list[EndpointVerificationReport],
) -> dict[str, dict[str, Any]]:
    """Run optional Adapter B [TASK:TRIAGE] over each compliance check observation."""
    import httpx

    notes: dict[str, dict[str, Any]] = {}
    triage_client._ensure_server()  # noqa: SLF001
    url = f"{triage_client.base_url.rstrip('/')}/chat/completions"

    with httpx.Client(timeout=triage_client.timeout) as http:
        for rep in reports:
            intent_map = {it.intent_id: it for it in rep.plan.intents}
            for obs in rep.observations:
                it = intent_map.get(obs.intent_id)
                hypothesis = it.hypothesis if it is not None else obs.evidence_note
                user_msg = (
                    f"OPERATION: {rep.method} {rep.path} (id={rep.operation_id})\n"
                    f"PLANNED_INTENT: {obs.intent_code}\n"
                    f"HYPOTHESIS: {hypothesis}\n"
                    f"CHECK_EXECUTED: {obs.request_summary}\n"
                    f"OBSERVED_STATUS: {obs.observed_status}\n"
                    f"OBSERVED_HEADERS: {json.dumps(obs.observed_headers, sort_keys=True)}\n"
                    f"OBSERVED_JSON_KEYS: {', '.join(obs.observed_json_keys) or 'none'}\n\n"
                    "Classify the verification outcome and produce the Triage JSON."
                )
                payload = {
                    "model": triage_client.model,
                    "temperature": 0.0,
                    "max_tokens": 220,
                    "repeat_penalty": 1.1,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "apim_triage_output",
                            "strict": True,
                            "schema": TRIAGE_JSON_SCHEMA,
                        },
                    },
                    "messages": [
                        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                }
                try:
                    resp = http.post(url, json=payload)
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    if isinstance(parsed, dict):
                        notes[f"{rep.operation_id}::{obs.intent_code}"] = parsed
                except Exception as exc:
                    notes[f"{rep.operation_id}::{obs.intent_code}"] = {
                        "verdict": obs.verdict,
                        "priority": "P1",
                        "executive_summary": f"Fallback to deterministic verdict ({exc}).",
                    }
    return notes


def run_verification(
    openapi_path: str | Path,
    policy_dir: str | Path,
    *,
    slm_client: SLMClient | None = None,
    triage_client: SLMClient | None = None,
    skip_slm: bool = True,
    target_url: str | None = None,
    allowed_hosts: set[str] | frozenset[str] = DEFAULT_ALLOWED_HOSTS,
    backend_mitigated_ops: set[str] | None = None,
    user_a_token: str = "Bearer dev-user-a-valid",
    admin_token: str = "Bearer dev-admin-valid",
    rate_limit_probes: int = 5,
    timeout: float = 10.0,
) -> VerificationRunResult:
    """Unified Goal (a) + Goal (b) nightly policy-aware compliance verification pipeline."""
    t0 = time.perf_counter()
    openapi_path = Path(openapi_path)
    policy_dir = Path(policy_dir)

    title, _, operations = parse_openapi(openapi_path)
    policies = {op.operation_id: resolve_effective_policy(op.operation_id, policy_dir) for op in operations}

    slm_summary_by_op: dict[str, str] = {}
    slm_actions_by_op: dict[str, list[str]] = {}
    slm_rpm_by_op: dict[str, int] = {}

    if not skip_slm and slm_client is not None:
        audit_report = run_audit(
            openapi_path=openapi_path,
            policy_dir=policy_dir,
            slm_client=slm_client,
            skip_slm=False,
        )
        for op_rep in audit_report.operations:
            chunks = [op_rep.priority_summary] + [
                f"{f.title}: {f.description} ({f.owasp_api})" for f in op_rep.slm_findings
            ]
            slm_summary_by_op[op_rep.operation.operation_id] = " ".join(c for c in chunks if c)
            slm_actions_by_op[op_rep.operation.operation_id] = list(op_rep.remediation_actions)
            if op_rep.recommended_rate_limit_rpm:
                slm_rpm_by_op[op_rep.operation.operation_id] = op_rep.recommended_rate_limit_rpm

    det_findings_by_op = {
        op.operation_id: run_deterministic_rules(op, policies[op.operation_id])
        for op in operations
    }
    plans = [
        build_verification_plan(
            op,
            policies[op.operation_id],
            det_findings_by_op[op.operation_id],
            slm_summary_text=slm_summary_by_op.get(op.operation_id, ""),
        )
        for op in operations
    ]

    if target_url:
        harness = ComplianceHarness(
            base_url=target_url,
            allowed_hosts=allowed_hosts,
            user_a_token=user_a_token,
            admin_token=admin_token,
            rate_limit_probes=rate_limit_probes,
            timeout=timeout,
        )
        reports = [harness.run_plan(plan) for plan in plans]
        target_env = target_url
    else:
        with MockAPIMGateway(
            operations=operations,
            policies=policies,
            backend_mitigated_ops=backend_mitigated_ops or set(),
        ) as mock_gw:
            harness = ComplianceHarness(
                base_url=mock_gw.base_url,
                allowed_hosts=DEFAULT_ALLOWED_HOSTS,
                user_a_token=user_a_token,
                admin_token=admin_token,
                rate_limit_probes=rate_limit_probes,
                timeout=timeout,
            )
            reports = [harness.run_plan(plan) for plan in plans]
            target_env = f"local-mock-apim ({mock_gw.base_url})"

    # Synthesize schema-validated APIM XML patches for endpoints with confirmed blindspots
    remediation_xml_by_op: dict[str, str] = {}
    op_map = {op.operation_id: op for op in operations}
    for rep in reports:
        if rep.confirmed_blindspots > 0:
            op = op_map[rep.operation_id]
            xml_patch = synthesize_apim_patch(
                op=op,
                policy=policies[rep.operation_id],
                det_findings=det_findings_by_op[rep.operation_id],
                slm_actions=slm_actions_by_op.get(rep.operation_id, []),
                rate_limit_calls=slm_rpm_by_op.get(rep.operation_id, 60),
            )
            if xml_patch:
                val = validate_apim_xml(xml_patch)
                if val.is_well_formed and val.is_valid_apim_tags:
                    remediation_xml_by_op[rep.operation_id] = xml_patch

    triage_notes: dict[str, dict[str, Any]] = {}
    if triage_client is not None:
        try:
            triage_notes = _run_adapter_b_triage(triage_client, reports)
        finally:
            triage_client.close()

    return VerificationRunResult(
        suite_name=title,
        target_env=target_env,
        reports=reports,
        remediation_xml_by_op=remediation_xml_by_op,
        triage_notes_by_check=triage_notes,
        duration_sec=time.perf_counter() - t0,
    )
