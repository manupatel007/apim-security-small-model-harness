from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from apim_auditor.models import EffectivePolicy, Finding, OperationSpec

# Equal-length 9-character codes prevent autoregressive length bias in 0.5B GBNF decoding
STRIDE_CODES: tuple[str, ...] = (
    "STR_SPOOF",
    "STR_TAMPR",
    "STR_REPUD",
    "STR_INFOD",
    "STR_DOS__",
    "STR_ELEVP",
)

STRIDE_CODE_TO_FULL: dict[str, str] = {
    "STR_SPOOF": "Spoofing",
    "STR_TAMPR": "Tampering",
    "STR_REPUD": "Repudiation",
    "STR_INFOD": "Information Disclosure",
    "STR_DOS__": "Denial of Service",
    "STR_ELEVP": "Elevation of Privilege",
}

INTENT_CODES: tuple[str, ...] = (
    "INT_NOAUT",  # Verify unauthenticated request is rejected with 401/403
    "INT_HDRBP",  # Verify conditional debug/bypass header cannot skip JWT validation
    "INT_BOLA_",  # Verify cross-tenant/cross-user object ID access is rejected with 403/404
    "INT_SCOPE",  # Verify low-privilege token without required scope is rejected with 403
    "INT_MASSA",  # Verify extra/privileged request properties are rejected with 400/422
    "INT_RATEL",  # Verify gateway rate-limit / 429 or X-RateLimit headers are enforced
    "INT_PII__",  # Verify sensitive PII/secret fields are absent or masked in response keys
    "INT_CORS_",  # Verify untrusted Origin is not reflected with wildcard + credentials
    "INT_CACHE",  # Verify authenticated responses set private/no-store Cache-Control
)

INTENT_METADATA: dict[str, dict[str, str]] = {
    "INT_NOAUT": {
        "title": "Missing-Auth Rejection Check",
        "stride": "STR_SPOOF",
        "owasp": "API2:2023",
        "expected_safe_behavior": "Gateway must reject requests lacking valid Authorization credentials with HTTP 401 or 403.",
    },
    "INT_HDRBP": {
        "title": "Conditional Auth-Bypass Header Check",
        "stride": "STR_ELEVP",
        "owasp": "API2:2023",
        "expected_safe_behavior": "Gateway must enforce JWT validation even when debug/override headers are sent (HTTP 401/403).",
    },
    "INT_BOLA_": {
        "title": "Cross-Tenant Object Isolation (BOLA) Check",
        "stride": "STR_ELEVP",
        "owasp": "API1:2023",
        "expected_safe_behavior": "Gateway or backend must deny user-A access to user-B object IDs with HTTP 403 or 404.",
    },
    "INT_SCOPE": {
        "title": "Scope / Function-Level Authorization Check",
        "stride": "STR_ELEVP",
        "owasp": "API5:2023",
        "expected_safe_behavior": "Gateway must reject tokens lacking required scopes or admin roles with HTTP 403.",
    },
    "INT_MASSA": {
        "title": "Privileged Request Property Allowlist Check",
        "stride": "STR_TAMPR",
        "owasp": "API3:2023",
        "expected_safe_behavior": "Gateway schema validation must reject disallowed or privileged fields with HTTP 400 or 422.",
    },
    "INT_RATEL": {
        "title": "Gateway Rate-Limit Enforcement Check",
        "stride": "STR_DOS__",
        "owasp": "API4:2023",
        "expected_safe_behavior": "Gateway must enforce throttling (HTTP 429 or X-RateLimit-Remaining header) on repeated requests.",
    },
    "INT_PII__": {
        "title": "Sensitive Response Field Redaction Check",
        "stride": "STR_INFOD",
        "owasp": "API3:2023",
        "expected_safe_behavior": "Response payload must redact or omit raw PII/secret fields (e.g., ssn, tin, dob, secret).",
    },
    "INT_CORS_": {
        "title": "CORS Origin & Credentials Policy Check",
        "stride": "STR_INFOD",
        "owasp": "API8:2023",
        "expected_safe_behavior": "Gateway must not return wildcard Access-Control-Allow-Origin with Allow-Credentials=true.",
    },
    "INT_CACHE": {
        "title": "Authenticated Response Cache-Isolation Check",
        "stride": "STR_INFOD",
        "owasp": "API8:2023",
        "expected_safe_behavior": "Authenticated responses must declare Cache-Control: private/no-store and avoid shared caching.",
    },
}

TriageVerdict = Literal[
    "CONFIRMED_BLINDSPOT",
    "BACKEND_MITIGATED",
    "HARDENED_VERIFIED",
    "INCONCLUSIVE",
]

PRIVILEGED_REQ_TOKENS = (
    "role",
    "admin",
    "bypass",
    "impersonate",
    "credit",
    "balance",
    "tier",
    "is_staff",
    "verified",
    "privilege",
    "firmware_url",
)

SENSITIVE_RESP_TOKENS = (
    "ssn",
    "tin",
    "dob",
    "acct_bal",
    "salary",
    "diagnosis",
    "medical",
    "secret",
    "token",
    "password",
    "card",
    "cvv",
    "iban",
    "routing",
    "passport",
    "tax_id",
)


class VerificationIntent(BaseModel):
    intent_id: str
    intent_code: str
    stride_code: str
    owasp_code: str
    hypothesis: str
    target_headers: list[str] = Field(default_factory=list)
    target_fields: list[str] = Field(default_factory=list)
    target_path_params: list[str] = Field(default_factory=list)
    expected_safe_statuses: list[int] = Field(default_factory=list)
    source_rules: list[str] = Field(default_factory=list)


class ThreatVerificationPlan(BaseModel):
    operation_id: str
    method: str
    path: str
    risk_tier: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "HARDENED"]
    assets_at_risk: list[str] = Field(default_factory=list)
    intents: list[VerificationIntent] = Field(default_factory=list)


class ComplianceCheckObservation(BaseModel):
    intent_id: str
    intent_code: str
    request_method: str
    request_path: str
    request_summary: str
    observed_status: int
    observed_headers: dict[str, str] = Field(default_factory=dict)
    observed_json_keys: list[str] = Field(default_factory=list)
    oracle_passed: bool
    verdict: TriageVerdict
    evidence_note: str


class EndpointVerificationReport(BaseModel):
    operation_id: str
    method: str
    path: str
    risk_tier: str
    confirmed_blindspots: int
    backend_mitigated: int
    hardened_verified: int
    plan: ThreatVerificationPlan
    observations: list[ComplianceCheckObservation] = Field(default_factory=list)


# Shared prompts and Reasoning-First GBNF schemas for Phase-2 0.5B Adapter B ([TASK:PLAN] + [TASK:TRIAGE])
# Putting reasoning/evidence BEFORE classification enums prevents 0.5B blind first-token enum collapse!
PLANNER_SYSTEM_PROMPT = (
    "[TASK:PLAN] You are an Azure APIM security threat-modeling and compliance-verification planner. "
    "Analyze the OpenAPI metadata, static policy signals, and effective APIM XML policy. "
    "First summarize the policy posture, then emit grounded compliance verification intents (reasoning first, then codes) "
    "using ONLY real headers/fields from the input. If properly hardened, emit intents=[] and risk_tier='HARDENED'. Return ONLY valid JSON."
)

TRIAGE_SYSTEM_PROMPT = (
    "[TASK:TRIAGE] You are an Azure APIM nightly verification triage analyst. "
    "First analyze the observed HTTP status, headers (e.g., X-Mitigated-By, Cache-Control, CORS, RateLimit), "
    "and JSON keys against the planned check, then classify verdict as CONFIRMED_BLINDSPOT, BACKEND_MITIGATED, "
    "or HARDENED_VERIFIED with priority and owner action. Return ONLY valid JSON."
)

PLANNER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "policy_analysis": {"type": "string", "minLength": 15, "maxLength": 160},
        "intents": {
            "type": "array",
            "minItems": 0,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "hypothesis": {"type": "string", "minLength": 15, "maxLength": 150},
                    "intent_code": {"type": "string", "enum": list(INTENT_CODES)},
                    "stride_code": {"type": "string", "enum": list(STRIDE_CODES)},
                    "owasp_code": {
                        "type": "string",
                        "enum": [f"API{i}:2023" for i in range(1, 11)],
                    },
                    "target_headers": {
                        "type": "array",
                        "maxItems": 2,
                        "items": {"type": "string", "minLength": 2, "maxLength": 36},
                    },
                    "target_fields": {
                        "type": "array",
                        "maxItems": 3,
                        "items": {"type": "string", "minLength": 2, "maxLength": 36},
                    },
                },
                "required": ["hypothesis", "intent_code", "stride_code", "owasp_code", "target_headers", "target_fields"],
            },
        },
        "risk_tier": {"type": "string", "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "HARDENED"]},
    },
    "required": ["policy_analysis", "intents", "risk_tier"],
}

TRIAGE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "executive_summary": {"type": "string", "minLength": 15, "maxLength": 160},
        "verdict": {
            "type": "string",
            "enum": ["CONFIRMED_BLINDSPOT", "BACKEND_MITIGATED", "HARDENED_VERIFIED"],
        },
        "priority": {"type": "string", "enum": ["P0", "P1", "P2", "NONE"]},
        "recommended_owner_action": {"type": "string", "minLength": 15, "maxLength": 160},
    },
    "required": ["executive_summary", "verdict", "priority", "recommended_owner_action"],
}


def _leaf_field(name: str) -> str:
    return name.split(":", 1)[0].split(".")[-1].replace("[]", "").strip()


def _extract_conditional_headers(xml: str) -> list[str]:
    """Extract custom HTTP header names referenced in APIM Headers.GetValueOrDefault/ContainsKey conditions."""
    found = re.findall(
        r'Headers\.(?:GetValueOrDefault|ContainsKey)\s*\(\s*(?:&quot;|")([A-Za-z0-9\-_]+)(?:&quot;|")',
        xml,
    )
    return sorted({h for h in found if h.lower() not in {"authorization", "content-type", "accept", "origin"}})


def build_verification_plan(
    op: OperationSpec,
    policy: EffectivePolicy,
    findings: list[Finding],
    slm_summary_text: str = "",
) -> ThreatVerificationPlan:
    """Deterministic neuro-symbolic verification planner.

    Translates static AST rules + grounded 0.5B SLM findings into typed,
    non-destructive VerificationIntent cards for the compliance harness.
    Also serves as the Phase-2 ground-truth generator & reward oracle for Adapter B.
    """
    rule_ids = {f.rule_id for f in findings}
    xml_lower = policy.full_xml.lower()
    combined_text = (slm_summary_text + " " + " ".join(f.title + " " + f.description for f in findings)).lower()

    intents: list[VerificationIntent] = []
    seen_codes: set[str] = set()

    def _add(
        code: str,
        hypothesis: str,
        headers: list[str] | None = None,
        fields: list[str] | None = None,
        path_params: list[str] | None = None,
        expected_statuses: list[int] | None = None,
        src_rules: list[str] | None = None,
    ) -> None:
        if code in seen_codes:
            return
        seen_codes.add(code)
        meta = INTENT_METADATA[code]
        intents.append(
            VerificationIntent(
                intent_id=f"{op.operation_id}::{code}",
                intent_code=code,
                stride_code=meta["stride"],
                owasp_code=meta["owasp"],
                hypothesis=hypothesis,
                target_headers=headers or [],
                target_fields=fields or [],
                target_path_params=path_params or [],
                expected_safe_statuses=expected_statuses or [],
                source_rules=src_rules or [],
            )
        )

    # 1. Missing Auth (APIM-001 / APIM-002 / APIM-021)
    if rule_ids & {"APIM-001", "APIM-002", "APIM-021"}:
        _add(
            "INT_NOAUT",
            f"Operation {op.method} {op.path} lacks enforced gateway authentication; verify unauthenticated requests are rejected.",
            expected_statuses=[401, 403],
            src_rules=sorted(rule_ids & {"APIM-001", "APIM-002", "APIM-021"}),
        )

    # 2. Conditional Auth Bypass Header (APIM-012 / APIM-015 or custom header inside <choose>)
    bypass_headers = _extract_conditional_headers(policy.full_xml)
    if (rule_ids & {"APIM-012", "APIM-015"}) or (bypass_headers and "<choose" in xml_lower and "validate-jwt" in xml_lower):
        hdrs = bypass_headers or ["X-Debug-Bypass"]
        _add(
            "INT_HDRBP",
            f"Conditional <choose> branch may skip JWT validation when header(s) {hdrs} are supplied.",
            headers=hdrs[:2],
            expected_statuses=[401, 403],
            src_rules=sorted(rule_ids & {"APIM-012", "APIM-015"}) or ["SLM"],
        )

    # 3. BOLA / Object-Level Access Control (APIM-009)
    path_params = re.findall(r"\{([^}]+)\}", op.path)
    if "APIM-009" in rule_ids or (path_params and "bola" in combined_text):
        _add(
            "INT_BOLA_",
            f"Route exposes object parameter(s) {path_params} without verified tenant/subject claim binding.",
            path_params=path_params,
            expected_statuses=[403, 404],
            src_rules=["APIM-009"] if "APIM-009" in rule_ids else ["SLM"],
        )

    # 4. Scope / Function-Level RBAC (APIM-008 / APIM-010 / APIM-019 / APIM-020)
    if rule_ids & {"APIM-008", "APIM-010", "APIM-019", "APIM-020"}:
        _add(
            "INT_SCOPE",
            f"Privileged route or declared OpenAPI scopes ({op.declared_security_scopes or ['admin']}) are not enforced at gateway.",
            expected_statuses=[403],
            src_rules=sorted(rule_ids & {"APIM-008", "APIM-010", "APIM-019", "APIM-020"}),
        )

    # 5. Mass Assignment / Schema Allowlist (APIM-006 / APIM-007 / APIM-011 / privileged fields)
    priv_fields = [
        _leaf_field(f)
        for f in op.request_fields
        if any(tok in _leaf_field(f).lower() for tok in PRIVILEGED_REQ_TOKENS)
    ]
    if priv_fields and (rule_ids & {"APIM-006", "APIM-007", "APIM-011"} or "mass assignment" in combined_text):
        _add(
            "INT_MASSA",
            f"Mutable request body exposes privileged field(s) {priv_fields[:4]} without strict schema allowlisting.",
            fields=priv_fields[:4],
            expected_statuses=[400, 422],
            src_rules=sorted(rule_ids & {"APIM-006", "APIM-007", "APIM-011"}) or ["SLM"],
        )

    # 6. Rate Limiting (APIM-003)
    if "APIM-003" in rule_ids or "brute-force" in combined_text or "brute force" in combined_text:
        _add(
            "INT_RATEL",
            f"Operation {op.method} {op.path} lacks effective per-caller throttling; verify 429 or X-RateLimit enforcement.",
            expected_statuses=[429],
            src_rules=["APIM-003"] if "APIM-003" in rule_ids else ["SLM"],
        )

    # 7. Sensitive PII / Secret Exposure in Response
    resp_pii = [
        _leaf_field(f)
        for f in op.response_fields
        if any(tok in _leaf_field(f).lower() for tok in SENSITIVE_RESP_TOKENS)
    ]
    if resp_pii and ("pii" in combined_text or "mask" in combined_text or "redact" in combined_text or "token" in combined_text or "APIM-013" in rule_ids or len(findings) > 0):
        # Only flag if policy doesn't appear to mask outbound body
        if not ("set-body" in xml_lower and any(m in xml_lower for m in ("mask", "redact", "remove", "delete"))):
            _add(
                "INT_PII__",
                f"Response schema contains sensitive field(s) {resp_pii[:4]} without confirmed outbound masking.",
                fields=resp_pii[:4],
                expected_statuses=[200],
                src_rules=["SLM"],
            )

    # 8. Wildcard CORS (APIM-004 / APIM-005)
    if rule_ids & {"APIM-004", "APIM-005"}:
        _add(
            "INT_CORS_",
            "Wildcard CORS with credentials enabled may allow untrusted origins to read authenticated responses.",
            headers=["Origin"],
            expected_statuses=[200, 204, 403],
            src_rules=sorted(rule_ids & {"APIM-004", "APIM-005"}),
        )

    # 9. Unsafe Shared Caching (APIM-016)
    if "APIM-016" in rule_ids:
        _add(
            "INT_CACHE",
            "Response caching policy may store authenticated responses in a shared cache without per-user isolation.",
            expected_statuses=[200],
            src_rules=["APIM-016"],
        )

    # Risk tier from highest severity finding
    severities = {str(getattr(f.severity, "value", f.severity)).upper() for f in findings}
    if not findings and not intents:
        risk_tier: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "HARDENED"] = "HARDENED"
    elif "CRITICAL" in severities:
        risk_tier = "CRITICAL"
    elif "HIGH" in severities:
        risk_tier = "HIGH"
    elif "MEDIUM" in severities:
        risk_tier = "MEDIUM"
    else:
        risk_tier = "LOW"

    # For hardened endpoints, still emit a single non-intrusive smoke compliance check (INT_NOAUT if auth required, else INT_RATEL)
    # so nightly runs can cryptographically/empirically prove hardened controls remain active!
    if risk_tier == "HARDENED":
        if "validate-jwt" in xml_lower or "authentication-certificate" in xml_lower:
            _add(
                "INT_NOAUT",
                "Hardened endpoint regression smoke check: verify gateway continues rejecting unauthenticated requests.",
                expected_statuses=[401, 403],
                src_rules=["HARDENED_SMOKE"],
            )
        else:
            _add(
                "INT_RATEL",
                "Hardened public endpoint regression smoke check: verify gateway rate-limit policy remains active.",
                expected_statuses=[429],
                src_rules=["HARDENED_SMOKE"],
            )

    assets = [f"{op.method} {op.path}"]
    if resp_pii:
        assets.append(f"Response fields: {', '.join(resp_pii[:4])}")
    if priv_fields:
        assets.append(f"Privileged inputs: {', '.join(priv_fields[:4])}")

    return ThreatVerificationPlan(
        operation_id=op.operation_id,
        method=op.method,
        path=op.path,
        risk_tier=risk_tier,
        assets_at_risk=assets,
        intents=intents,
    )
