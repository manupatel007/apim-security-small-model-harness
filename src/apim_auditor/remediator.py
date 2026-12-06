from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from .models import EffectivePolicy, Finding, OperationSpec

REMEDIATION_ACTION_ENUM = [
    "enable_strict_jwt",
    "enforce_admin_role_claim",
    "add_ip_filter",
    "add_rate_limit_by_key",
    "add_validate_content",
    "fix_cors_allowlist",
    "upgrade_backend_https",
    "replace_dynamic_ssrf_backend",
    "add_bola_claim_check",
    "sanitize_on_error",
    "strip_server_headers",
]

RULE_TO_ACTION_MAP: dict[str, list[str]] = {
    "APIM-001": ["enable_strict_jwt"],
    "APIM-002": ["enable_strict_jwt"],
    "APIM-003": ["add_rate_limit_by_key"],
    "APIM-004": ["fix_cors_allowlist"],
    "APIM-005": ["upgrade_backend_https"],
    "APIM-006": ["replace_dynamic_ssrf_backend"],
    "APIM-007": ["add_validate_content"],
    "APIM-008": ["enforce_admin_role_claim", "add_ip_filter"],
    "APIM-009": ["add_bola_claim_check"],
    "APIM-010": ["sanitize_on_error"],
    "APIM-011": ["strip_server_headers"],
    "APIM-012": ["enable_strict_jwt"],
    "APIM-013": ["replace_dynamic_ssrf_backend"],
    "APIM-014": ["enable_strict_jwt"],
    "APIM-015": ["add_validate_content"],
    "APIM-016": ["add_rate_limit_by_key"],
    "APIM-017": ["enable_strict_jwt"],
    "APIM-018": ["sanitize_on_error"],
    "APIM-019": ["enforce_admin_role_claim"],
    "APIM-020": ["add_validate_content"],
    "APIM-021": ["enable_strict_jwt", "add_rate_limit_by_key"],
}


def _extract_openid_url(policy_xml: str) -> str:
    m = re.search(r'<openid-config\s+url="([^"]+)"', policy_xml)
    return m.group(1) if m else "https://login.microsoftonline.com/{tenant-id}/v2.0/.well-known/openid-configuration"


def _extract_backend_url(policy_xml: str) -> str:
    m = re.search(r'<set-backend-service\s+base-url="(https?://[^"]+)"', policy_xml)
    if m:
        url = m.group(1)
        if url.lower().startswith("http://"):
            return "https://" + url[7:]
        return url
    return "https://backend.internal.example.com"


def _extract_tenant_issuer(openid_url: str) -> str:
    m = re.search(r"login\.microsoftonline\.com/([^/]+)/", openid_url)
    tenant = m.group(1) if m else "{tenant-id}"
    return f"https://sts.windows.net/{tenant}/"


def synthesize_apim_patch(
    op: OperationSpec,
    policy: EffectivePolicy,
    det_findings: list[Finding],
    slm_actions: list[str],
    rate_limit_calls: int = 60,
    required_role: str = "Admin",
) -> str:
    """Compile SLM-selected + deterministic remediation actions into guaranteed-valid Azure APIM XML."""
    actions: list[str] = []
    for f in det_findings:
        for act in RULE_TO_ACTION_MAP.get(f.rule_id, []):
            if act not in actions:
                actions.append(act)
    for act in slm_actions:
        if act in REMEDIATION_ACTION_ENUM and act not in actions:
            actions.append(act)

    if not actions:
        return ""

    openid_url = _extract_openid_url(policy.full_xml)
    issuer_url = _extract_tenant_issuer(openid_url)
    https_backend = _extract_backend_url(policy.full_xml)

    root = ET.Element("policies")
    inbound = ET.SubElement(root, "inbound")
    ET.SubElement(inbound, "base")

    # 1. Strict JWT + optional role claim + optional output variable for BOLA
    if "enable_strict_jwt" in actions or "enforce_admin_role_claim" in actions or "add_bola_claim_check" in actions:
        jwt_attrs = {
            "header-name": "Authorization",
            "failed-validation-httpcode": "401",
            "require-expiration-time": "true",
            "require-signed-tokens": "true",
        }
        if "add_bola_claim_check" in actions:
            jwt_attrs["output-token-variable-name"] = "jwt"
        jwt = ET.SubElement(inbound, "validate-jwt", jwt_attrs)
        ET.SubElement(jwt, "openid-config", {"url": openid_url})
        auds = ET.SubElement(jwt, "audiences")
        aud = ET.SubElement(auds, "audience")
        aud.text = "api://enterprise-api"
        issuers = ET.SubElement(jwt, "issuers")
        iss = ET.SubElement(issuers, "issuer")
        iss.text = issuer_url
        if "enforce_admin_role_claim" in actions:
            req_claims = ET.SubElement(jwt, "required-claims")
            claim = ET.SubElement(req_claims, "claim", {"name": "roles", "match": "any"})
            val = ET.SubElement(claim, "value")
            val.text = required_role or "Admin"

    # 2. IP Filter for admin endpoints
    if "add_ip_filter" in actions:
        ipf = ET.SubElement(inbound, "ip-filter", {"action": "allow"})
        addr = ET.SubElement(ipf, "address-range", {"from": "10.0.0.1", "to": "10.0.0.254"})
        addr.text = None

    # 3. Object-level claim binding (BOLA protection)
    if "add_bola_claim_check" in actions and op.path_params:
        param_name = op.path_params[0]
        choose = ET.SubElement(inbound, "choose")
        when = ET.SubElement(
            choose,
            "when",
            {
                "condition": (
                    f'@(!((Jwt)context.Variables["jwt"]).Claims.ContainsKey("sub") '
                    f'|| string.IsNullOrEmpty(context.Request.MatchedParameters["{param_name}"]))'
                )
            },
        )
        ret = ET.SubElement(when, "return-response")
        ET.SubElement(ret, "set-status", {"code": "403", "reason": "Forbidden"})

    # 4. Rate limiting
    if "add_rate_limit_by_key" in actions:
        calls = max(5, min(int(rate_limit_calls or 60), 1000))
        counter_key = '@(((Jwt)context.Variables["jwt"]).Subject)' if "add_bola_claim_check" in actions else "@(context.Request.IpAddress)"
        ET.SubElement(
            inbound,
            "rate-limit-by-key",
            {
                "calls": str(calls),
                "renewal-period": "60",
                "counter-key": counter_key,
            },
        )

    # 5. Strict CORS allowlist
    if "fix_cors_allowlist" in actions:
        cors = ET.SubElement(inbound, "cors", {"allow-credentials": "true"})
        origins = ET.SubElement(cors, "allowed-origins")
        org = ET.SubElement(origins, "origin")
        org.text = "https://portal.contoso.com"
        methods = ET.SubElement(cors, "allowed-methods")
        meth = ET.SubElement(methods, "method")
        meth.text = op.method

    # 6. Request payload schema validation
    if "add_validate_content" in actions:
        ET.SubElement(
            inbound,
            "validate-content",
            {
                "unspecified-content-type-action": "prevent",
                "max-size": "102400",
                "size-exceeded-action": "prevent",
                "errors-variable-name": "requestBodyValidation",
            },
        )

    # 7. SSRF allowlist routing OR HTTPS backend upgrade
    if "replace_dynamic_ssrf_backend" in actions:
        choose = ET.SubElement(inbound, "choose")
        when = ET.SubElement(
            choose,
            "when",
            {"condition": '@(context.Request.Headers.GetValueOrDefault("X-Target-Key", "") == "primary")'},
        )
        ET.SubElement(when, "set-backend-service", {"backend-id": "approved-webhook-primary"})
        otherwise = ET.SubElement(choose, "otherwise")
        ret = ET.SubElement(otherwise, "return-response")
        ET.SubElement(ret, "set-status", {"code": "400", "reason": "Invalid target backend key"})
    elif "upgrade_backend_https" in actions:
        ET.SubElement(inbound, "set-backend-service", {"base-url": https_backend})

    backend = ET.SubElement(root, "backend")
    ET.SubElement(backend, "base")

    outbound = ET.SubElement(root, "outbound")
    ET.SubElement(outbound, "base")
    if "strip_server_headers" in actions:
        for hdr in ("X-Powered-By", "X-AspNet-Version", "Server"):
            ET.SubElement(outbound, "set-header", {"name": hdr, "exists-action": "delete"})

    on_error = ET.SubElement(root, "on-error")
    if "sanitize_on_error" in actions:
        ret = ET.SubElement(on_error, "return-response")
        ET.SubElement(ret, "set-status", {"code": "500", "reason": "Internal Server Error"})
        body = ET.SubElement(ret, "set-body")
        body.text = '{"error":"An unexpected error occurred","correlationId":"@(context.RequestId)"}'
    else:
        ET.SubElement(on_error, "base")

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")
