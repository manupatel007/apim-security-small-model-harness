from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from .models import EffectivePolicy, Finding, OperationSpec, Severity

PUBLIC_PATH_PATTERNS = (
    re.compile(r"^/healthz?$", re.IGNORECASE),
    re.compile(r"^/readyz?$", re.IGNORECASE),
    re.compile(r"^/status$", re.IGNORECASE),
    re.compile(r"^/ping$", re.IGNORECASE),
)

ADMIN_PATH_PATTERN = re.compile(r"/(admin|internal|debug|manage|management|audit)", re.IGNORECASE)
OBJECT_ID_PARAM_PATTERN = re.compile(r"(^id$|_id$|id$)", re.IGNORECASE)
SECRET_HEADER_PATTERN = re.compile(r"(api[-_]?key|secret|token|password|auth)", re.IGNORECASE)

AUTH_TAGS = {
    "validate-jwt",
    "validate-azure-ad-token",
    "validate-client-certificate",
    "authentication-certificate",
    "authentication-basic",
    "authentication-managed-identity",
}

RATE_LIMIT_TAGS = {
    "rate-limit",
    "rate-limit-by-key",
    "quota",
    "quota-by-key",
    "azure-openai-token-limit",
}

VALIDATION_TAGS = {
    "validate-content",
    "validate-parameters",
    "validate-headers",
    "validate-status-code",
    "validate-graphql-request",
}

SENSITIVE_LOG_PATTERN = re.compile(
    r"(Authorization|Cookie|Request\.Body|api[-_]?key|password|secret|ssn)",
    re.IGNORECASE,
)
VERSION_PREFIX_PATTERN = re.compile(r"^(/api)?/v(\d+)(/.*)$", re.IGNORECASE)


def _is_public_health_endpoint(op: OperationSpec) -> bool:
    return op.method == "GET" and any(p.match(op.path) for p in PUBLIC_PATH_PATTERNS)


def _iter_elements_by_tag(root: ET.Element, tags: set[str]) -> list[ET.Element]:
    return [elem for elem in root.iter() if elem.tag in tags]


def run_deterministic_rules(op: OperationSpec, policy: EffectivePolicy) -> list[Finding]:
    """Run fast, deterministic static security rules against effective APIM XML + OpenAPI operation."""
    findings: list[Finding] = []
    root = ET.fromstring(policy.full_xml)
    inbound = root.find("inbound")
    if inbound is None:
        inbound = ET.Element("inbound")
    outbound = root.find("outbound")
    if outbound is None:
        outbound = ET.Element("outbound")
    on_error = root.find("on-error")
    if on_error is None:
        on_error = ET.Element("on-error")

    is_health = _is_public_health_endpoint(op)
    is_admin_path = bool(ADMIN_PATH_PATTERN.search(op.path))
    is_mutating = op.method in {"POST", "PUT", "PATCH", "DELETE"}

    # APIM-001: Missing authentication policy
    inbound_raw_for_auth = ET.tostring(inbound, encoding="unicode")
    has_hmac_auth = (
        ("HMACSHA256" in inbound_raw_for_auth or "ComputeHash" in inbound_raw_for_auth)
        and ("401" in inbound_raw_for_auth or "403" in inbound_raw_for_auth)
    )
    auth_elems = _iter_elements_by_tag(inbound, AUTH_TAGS)
    if not auth_elems and not has_hmac_auth and not is_health:
        severity = Severity.CRITICAL if (is_admin_path or is_mutating or op.sensitive_field_hints) else Severity.HIGH
        findings.append(
            Finding(
                rule_id="APIM-001",
                title="Missing Gateway Authentication Policy",
                severity=severity,
                owasp_api="API2:2023 Broken Authentication",
                source="deterministic",
                description=(
                    f"Operation {op.method} {op.path} has no token or certificate validation policy "
                    "(<validate-jwt>, <validate-azure-ad-token>, or <authentication-certificate>) in <inbound>."
                ),
                evidence="No authentication policy element found in effective <inbound>.",
                recommendation=(
                    "Add <validate-jwt> or <validate-azure-ad-token> in <inbound> with strict issuer, audience, "
                    "signature, and expiration checks."
                ),
            )
        )

    # APIM-002: Weak validate-jwt configuration
    for jwt in _iter_elements_by_tag(inbound, {"validate-jwt"}):
        weak_reasons: list[str] = []
        if jwt.attrib.get("require-signed-tokens", "true").lower() == "false":
            weak_reasons.append("require-signed-tokens is disabled ('false')")
        if jwt.attrib.get("require-expiration-time", "false").lower() != "true":
            weak_reasons.append("require-expiration-time is not explicitly set to 'true'")
        if jwt.find("audiences") is None:
            weak_reasons.append("missing <audiences> validation")
        if jwt.find("issuers") is None:
            weak_reasons.append("missing <issuers> validation")
        has_key_source = any(
            jwt.find(tag) is not None for tag in ("openid-config", "issuer-signing-keys", "decryption-keys")
        )
        if not has_key_source:
            weak_reasons.append("missing <openid-config> or <issuer-signing-keys>")

        if weak_reasons:
            sev = Severity.CRITICAL if "require-signed-tokens is disabled ('false')" in weak_reasons else Severity.HIGH
            findings.append(
                Finding(
                    rule_id="APIM-002",
                    title="Weak JWT Validation Policy Configuration",
                    severity=sev,
                    owasp_api="API2:2023 Broken Authentication",
                    source="deterministic",
                    description=f"<validate-jwt> has weak verification settings: {'; '.join(weak_reasons)}.",
                    evidence=ET.tostring(jwt, encoding="unicode").strip()[:300],
                    recommendation=(
                        "Set require-signed-tokens='true', require-expiration-time='true', and configure "
                        "<openid-config>, <audiences>, and <issuers>."
                    ),
                )
            )

    # APIM-003: Missing rate limiting / quota
    rate_elems = _iter_elements_by_tag(inbound, RATE_LIMIT_TAGS)
    if not rate_elems and not is_health:
        findings.append(
            Finding(
                rule_id="APIM-003",
                title="Missing Rate Limiting or Quota Policy",
                severity=Severity.HIGH if (is_mutating or op.sensitive_field_hints) else Severity.MEDIUM,
                owasp_api="API4:2023 Unrestricted Resource Consumption",
                source="deterministic",
                description=(
                    f"Operation {op.method} {op.path} has no <rate-limit>, <rate-limit-by-key>, or <quota-by-key> "
                    "policy in <inbound>."
                ),
                evidence="No rate limiting policy element found in effective <inbound>.",
                recommendation=(
                    "Enforce <rate-limit-by-key> keyed by caller identity (JWT sub/oid claim or client IP) "
                    "to prevent abuse and denial-of-wallet."
                ),
            )
        )

    # APIM-004: Overly permissive CORS
    for cors in _iter_elements_by_tag(inbound, {"cors"}):
        allow_creds = cors.attrib.get("allow-credentials", "false").lower() == "true"
        origins = [(o.text or "").strip() for o in cors.findall(".//allowed-origins/origin")]
        has_wildcard = any(o == "*" for o in origins)
        if has_wildcard and allow_creds:
            findings.append(
                Finding(
                    rule_id="APIM-004",
                    title="Wildcard CORS Combined With allow-credentials='true'",
                    severity=Severity.CRITICAL,
                    owasp_api="API8:2023 Security Misconfiguration",
                    source="deterministic",
                    description=(
                        "<cors> allows wildcard origin '*' while allow-credentials='true', exposing authenticated "
                        "cross-origin requests to untrusted domains."
                    ),
                    evidence=ET.tostring(cors, encoding="unicode").strip()[:250],
                    recommendation="Replace '*' with an explicit allowlist of trusted HTTPS origins.",
                )
            )
        elif has_wildcard and not is_health:
            findings.append(
                Finding(
                    rule_id="APIM-004",
                    title="Overly Permissive Wildcard CORS Origin",
                    severity=Severity.MEDIUM,
                    owasp_api="API8:2023 Security Misconfiguration",
                    source="deterministic",
                    description="<cors> permits wildcard origin '*' on a non-public API operation.",
                    evidence="allowed-origins contains '*'",
                    recommendation="Restrict <allowed-origins> to explicit enterprise frontend domains.",
                )
            )

    # APIM-005 & APIM-006: Backend service URL transport & dynamic SSRF routing
    for backend_svc in _iter_elements_by_tag(root, {"set-backend-service"}):
        base_url = backend_svc.attrib.get("base-url", "")
        if base_url.lower().startswith("http://"):
            findings.append(
                Finding(
                    rule_id="APIM-005",
                    title="Unencrypted HTTP Backend URL",
                    severity=Severity.HIGH,
                    owasp_api="API8:2023 Security Misconfiguration",
                    source="deterministic",
                    description=f"<set-backend-service> forwards traffic over plaintext HTTP: {base_url}",
                    evidence=f'base-url="{base_url}"',
                    recommendation="Use HTTPS (TLS 1.2+) for all backend service URLs and enforce certificate validation.",
                )
            )
        if ("context.Request" in base_url) and ("@(" in base_url or "@{" in base_url):
            findings.append(
                Finding(
                    rule_id="APIM-006",
                    title="Dynamic Backend Routing Controlled by Request Input (SSRF Risk)",
                    severity=Severity.CRITICAL,
                    owasp_api="API7:2023 Server Side Request Forgery",
                    source="deterministic",
                    description=(
                        "<set-backend-service> computes base-url dynamically using context.Request data, "
                        "creating a severe SSRF / internal routing hijack risk."
                    ),
                    evidence=f'base-url="{base_url[:220]}"',
                    recommendation=(
                        "Never interpolate raw request parameters/headers into backend URLs. Map allowed keys to a "
                        "static allowlist of named APIM backend IDs via <choose>/<when>."
                    ),
                )
            )

    # APIM-007: Missing request validation on mutating operations with bodies
    if is_mutating and op.has_request_body:
        val_elems = _iter_elements_by_tag(inbound, VALIDATION_TAGS)
        if not val_elems:
            findings.append(
                Finding(
                    rule_id="APIM-007",
                    title="Missing Gateway Schema / Payload Validation",
                    severity=Severity.MEDIUM,
                    owasp_api="API3:2023 Broken Object Property Level Authorization",
                    source="deterministic",
                    description=(
                        f"{op.method} {op.path} accepts a request body ({len(op.request_fields)} fields) "
                        "without <validate-content> or <validate-parameters> in <inbound>."
                    ),
                    evidence=f"Request fields: {', '.join(op.request_fields[:8])}",
                    recommendation=(
                        "Add <validate-content unspecified-content-type-action='prevent' max-size='102400' "
                        "size-exceeded-action='prevent' errors-variable-name='requestBodyValidation' /> "
                        "to enforce OpenAPI schema boundaries and prevent mass assignment / oversized payloads."
                    ),
                )
            )

    # APIM-008: Admin/Internal path missing RBAC claims or IP restriction
    if is_admin_path:
        has_required_claims = bool(_iter_elements_by_tag(inbound, {"required-claims"}))
        has_ip_filter = bool(_iter_elements_by_tag(inbound, {"ip-filter"}))
        if not has_required_claims and not has_ip_filter:
            findings.append(
                Finding(
                    rule_id="APIM-008",
                    title="Administrative Endpoint Missing Role Claims and IP Filtering",
                    severity=Severity.HIGH,
                    owasp_api="API5:2023 Broken Function Level Authorization",
                    source="deterministic",
                    description=(
                        f"Privileged route {op.method} {op.path} enforces neither <required-claims> "
                        "(role/scope check) nor <ip-filter> at the gateway."
                    ),
                    evidence=f"Path '{op.path}' matches privileged pattern without role/IP restrictions.",
                    recommendation=(
                        "Enforce explicit admin role/scope checks inside <validate-jwt><required-claims> "
                        "and restrict management routes using <ip-filter action='allow'>."
                    ),
                )
            )

    # APIM-009: Object ID path parameter without claim-level binding (BOLA indicator)
    object_id_params = [p for p in op.path_params if OBJECT_ID_PARAM_PATTERN.search(p)]
    if object_id_params and not is_health:
        inbound_text = ET.tostring(inbound, encoding="unicode")
        checks_matched_params = any(p in inbound_text for p in object_id_params)
        has_jwt_var = "output-token-variable-name" in inbound_text or "Claims" in inbound_text
        if not (checks_matched_params and has_jwt_var):
            findings.append(
                Finding(
                    rule_id="APIM-009",
                    title="Potential BOLA / Missing Object-Level Claim Check",
                    severity=Severity.MEDIUM if auth_elems else Severity.HIGH,
                    owasp_api="API1:2023 Broken Object Level Authorization",
                    source="deterministic",
                    description=(
                        f"Route {op.method} {op.path} accesses object identifier(s) {object_id_params} "
                        "without gateway-level binding between JWT subject/tenant claims and the requested ID."
                    ),
                    evidence=f"Object path params: {object_id_params}; no JWT claim-to-param check detected.",
                    recommendation=(
                        "Capture JWT via output-token-variable-name and verify caller ownership/tenant claim "
                        "against route parameters (or verify backend enforces strict object-level RBAC)."
                    ),
                )
            )

    # APIM-010: Verbose error leakage in <on-error>
    on_error_text = ET.tostring(on_error, encoding="unicode")
    if "context.LastError.Message" in on_error_text or "context.LastError.Reason" in on_error_text:
        findings.append(
            Finding(
                rule_id="APIM-010",
                title="Verbose Internal Error Details Exposed in <on-error>",
                severity=Severity.MEDIUM,
                owasp_api="API8:2023 Security Misconfiguration",
                source="deterministic",
                description=(
                    "<on-error> returns context.LastError.Message or Reason directly to callers, which can leak "
                    "internal stack details, backend hostnames, or policy logic."
                ),
                evidence="Found context.LastError.Message/Reason in <on-error>.",
                recommendation=(
                    "Return a generic error message and correlation ID to the client while logging detailed "
                    "diagnostics to Application Insights / Event Hub."
                ),
            )
        )

    # APIM-011: Outbound sensitive server headers not stripped
    outbound_text = ET.tostring(outbound, encoding="unicode")
    deletes_server_headers = (
        'exists-action="delete"' in outbound_text
        and ("X-Powered-By" in outbound_text or "X-AspNet-Version" in outbound_text or "Server" in outbound_text)
    )
    if not deletes_server_headers and not is_health:
        findings.append(
            Finding(
                rule_id="APIM-011",
                title="Backend Fingerprint Headers Not Stripped in <outbound>",
                severity=Severity.LOW,
                owasp_api="API8:2023 Security Misconfiguration",
                source="deterministic",
                description="Effective <outbound> policy does not remove server fingerprinting headers (X-Powered-By, Server, X-AspNet-Version).",
                evidence="No header deletion policy found in <outbound>.",
                recommendation="Add <set-header name='X-Powered-By' exists-action='delete' /> and <set-header name='X-AspNet-Version' exists-action='delete' /> in <outbound>.",
            )
        )

    # APIM-012: Conditional Authentication Bypass (<validate-jwt> nested inside <choose> with unauthenticated fallthrough)
    def _branch_enforces_auth(branch_el: ET.Element) -> bool:
        if _iter_elements_by_tag(branch_el, AUTH_TAGS):
            return True
        for rr in _iter_elements_by_tag(branch_el, {"return-response"}):
            rr_txt = ET.tostring(rr, encoding="unicode")
            if 'code="401"' in rr_txt or 'code="403"' in rr_txt:
                return True
        return False

    for choose_el in _iter_elements_by_tag(inbound, {"choose"}):
        nested_auth = _iter_elements_by_tag(choose_el, {"validate-jwt", "validate-azure-ad-token"})
        if nested_auth:
            when_branches = [c for c in choose_el if c.tag == "when"]
            otherwise_el = next((c for c in choose_el if c.tag == "otherwise"), None)
            all_branches_protected = (
                otherwise_el is not None
                and _branch_enforces_auth(otherwise_el)
                and all(_branch_enforces_auth(wb) for wb in when_branches)
            )
            if not all_branches_protected:
                when_conds = [w.attrib.get("condition", "") for w in when_branches]
                findings.append(
                    Finding(
                        rule_id="APIM-012",
                        title="Conditional Authentication Bypass Inside <choose> Policy",
                        severity=Severity.CRITICAL,
                        owasp_api="API2:2023 Broken Authentication",
                        source="deterministic",
                        description=(
                            f"Authentication policy <{nested_auth[0].tag}> on {op.method} {op.path} is wrapped inside "
                            "<choose> without enforcing authentication on every branch, allowing callers to bypass auth."
                        ),
                        evidence=f"Conditional auth branch: {'; '.join(when_conds)[:220]}",
                        recommendation=(
                            "Move <validate-jwt> to top-level <inbound> unconditionally or ensure every <when> "
                            "and <otherwise> branch enforces strong authentication or returns 401."
                        ),
                    )
                )
                break

    # APIM-013: Outbound <send-request> SSRF & Credential Forwarding
    for sr_el in _iter_elements_by_tag(inbound, {"send-request"}):
        url_elems = _iter_elements_by_tag(sr_el, {"set-url"})
        url_text = " ".join((u.text or "").strip() for u in url_elems)
        if "context.Request" in url_text:
            sr_text = ET.tostring(sr_el, encoding="unicode")
            leaks_auth = "Authorization" in sr_text
            extra = " and forwards the caller's Authorization header to the attacker-controlled URL" if leaks_auth else ""
            findings.append(
                Finding(
                    rule_id="APIM-013",
                    title="Outbound <send-request> SSRF" + (" With Authorization Header Leakage" if leaks_auth else ""),
                    severity=Severity.CRITICAL,
                    owasp_api="API7:2023 Server Side Request Forgery",
                    source="deterministic",
                    description=(
                        f"<send-request> on {op.method} {op.path} dynamically builds its target URL from "
                        f"request input{extra}, enabling SSRF against internal services or credential exfiltration."
                    ),
                    evidence=f"<set-url>{url_text[:200]}</set-url>",
                    recommendation=(
                        "Restrict <send-request> URLs to an explicit allowlist of trusted HTTPS hosts/paths "
                        "and never forward caller Authorization tokens to untrusted external URLs."
                    ),
                )
            )

    # APIM-014: Hardcoded Secret / API Key Literal in APIM XML Policy
    for hdr_el in _iter_elements_by_tag(inbound, {"set-header"}):
        hdr_name = hdr_el.attrib.get("name", "")
        if not SECRET_HEADER_PATTERN.search(hdr_name):
            continue
        for val_el in _iter_elements_by_tag(hdr_el, {"value"}):
            val = (val_el.text or "").strip()
            if val and not val.startswith("@(") and not val.startswith("@{") and "{{" not in val:
                findings.append(
                    Finding(
                        rule_id="APIM-014",
                        title="Hardcoded Secret or API Key Literal in APIM Policy XML",
                        severity=Severity.HIGH,
                        owasp_api="API8:2023 Security Misconfiguration",
                        source="deterministic",
                        description=(
                            f"<set-header name='{hdr_name}'> embeds a plaintext secret literal directly in "
                            "APIM policy XML instead of referencing an Azure Key Vault-backed Named Value."
                        ),
                        evidence=f'<set-header name="{hdr_name}"><value>{val[:40]}</value></set-header>',
                        recommendation=(
                            "Move the secret into Azure Key Vault and reference it via an APIM Named Value "
                            "expression (e.g., {{InternalApiKey}}) or switch to Managed Identity authentication."
                        ),
                    )
                )

    # APIM-015: Unsanitized Request Concatenation in <rewrite-uri>
    for rw_el in _iter_elements_by_tag(inbound, {"rewrite-uri"}):
        tpl = rw_el.attrib.get("template", "")
        if "context.Request" in tpl and "+" in tpl and "EscapeDataString" not in tpl and "UrlEncode" not in tpl:
            findings.append(
                Finding(
                    rule_id="APIM-015",
                    title="Unsanitized Request Input Concatenation in <rewrite-uri>",
                    severity=Severity.HIGH,
                    owasp_api="API8:2023 Security Misconfiguration",
                    source="deterministic",
                    description=(
                        f"<rewrite-uri> on {op.method} {op.path} concatenates raw request input into the "
                        "backend URI template without URL encoding or allowlist validation, enabling query/filter injection."
                    ),
                    evidence=f'template="{tpl[:200]}"',
                    recommendation=(
                        "Validate query parameters against a strict regex allowlist and URL-encode values "
                        "with Uri.EscapeDataString() before embedding them in <rewrite-uri>."
                    ),
                )
            )

    # APIM-016: Unsafe Shared Response Caching on Authenticated / Mutating Endpoints
    cache_lookups = _iter_elements_by_tag(inbound, {"cache-lookup"})
    if cache_lookups and (auth_elems or op.method in {"POST", "PUT", "PATCH", "DELETE"}):
        for cl_el in cache_lookups:
            vary_dev = cl_el.attrib.get("vary-by-developer", "").lower()
            allow_priv = cl_el.attrib.get("allow-private-response-caching", "").lower()
            vary_headers = [(vh.text or "").strip().lower() for vh in _iter_elements_by_tag(cl_el, {"vary-by-header"})]
            properly_isolated_get = (
                op.method == "GET"
                and vary_dev == "true"
                and allow_priv != "true"
                and any(h in {"authorization", "x-tenant-id", "x-user-id"} for h in vary_headers)
            )
            if not properly_isolated_get and (
                vary_dev == "false" or allow_priv == "true" or op.method in {"POST", "PUT", "PATCH"}
            ):
                findings.append(
                    Finding(
                        rule_id="APIM-016",
                        title="Unsafe Shared Response Caching on Authenticated/Mutating Endpoint",
                        severity=Severity.HIGH,
                        owasp_api="API8:2023 Security Misconfiguration",
                        source="deterministic",
                        description=(
                            f"<cache-lookup> on {op.method} {op.path} enables shared caching across callers "
                            "(vary-by-developer='false' or allow-private-response-caching='true'), risking cross-user PII leakage or cache poisoning."
                        ),
                        evidence=ET.tostring(cl_el, encoding="unicode").strip()[:220],
                        recommendation=(
                            "Disable gateway caching on authenticated/mutating endpoints or scope cache keys "
                            "explicitly by caller identity (<vary-by-header>Authorization</vary-by-header>) with allow-private-response-caching='false'."
                        ),
                    )
                )

    # APIM-017: Inbound Policy Ordering Violation (routing/outbound call before authentication)
    inbound_children = list(inbound)
    first_auth_idx: int | None = None
    first_preauth_action: tuple[int, str] | None = None
    for idx, child in enumerate(inbound_children):
        is_auth_node = child.tag in AUTH_TAGS or bool(_iter_elements_by_tag(child, AUTH_TAGS))
        if is_auth_node and first_auth_idx is None:
            first_auth_idx = idx
        if child.tag in {"send-request", "set-backend-service"} and first_preauth_action is None:
            first_preauth_action = (idx, child.tag)
    if first_auth_idx is not None and first_preauth_action is not None and first_preauth_action[0] < first_auth_idx:
        findings.append(
            Finding(
                rule_id="APIM-017",
                title=f"Inbound Policy Ordering Violation: <{first_preauth_action[1]}> Executes Before Authentication",
                severity=Severity.HIGH,
                owasp_api="API2:2023 Broken Authentication",
                source="deterministic",
                description=(
                    f"In <inbound> on {op.method} {op.path}, <{first_preauth_action[1]}> runs before token/certificate "
                    "authentication, exposing downstream services or side effects to unauthenticated callers."
                ),
                evidence=f"<{first_preauth_action[1]}> at index {first_preauth_action[0]} precedes auth at index {first_auth_idx}.",
                recommendation=(
                    "Place <validate-jwt> / <validate-azure-ad-token> as the first security gate in <inbound> "
                    "before any <send-request> or <set-backend-service> policies."
                ),
            )
        )

    # APIM-018: Sensitive Telemetry / Credential Logging in <log-to-eventhub> or <trace>
    for log_el in _iter_elements_by_tag(root, {"log-to-eventhub", "trace"}):
        log_txt = ET.tostring(log_el, encoding="unicode")
        m_sens = SENSITIVE_LOG_PATTERN.search(log_txt)
        if m_sens:
            findings.append(
                Finding(
                    rule_id="APIM-018",
                    title="Sensitive Credentials or Request Body Logged via APIM Telemetry Policy",
                    severity=Severity.HIGH,
                    owasp_api="API8:2023 Security Misconfiguration",
                    source="deterministic",
                    description=(
                        f"<{log_el.tag}> on {op.method} {op.path} logs sensitive material ('{m_sens.group(0)}'), "
                        "risking credential or PII leakage into downstream logging sinks."
                    ),
                    evidence=log_txt.strip()[:220],
                    recommendation=(
                        "Scrub Authorization headers, cookies, API keys, and raw request bodies before emitting "
                        "telemetry to Event Hub or Application Insights."
                    ),
                )
            )

    # APIM-019: OpenAPI vs. APIM OAuth Scope Drift
    if op.declared_security_scopes and auth_elems:
        inbound_str = ET.tostring(inbound, encoding="unicode")
        has_scope_check = (
            "<required-claims" in inbound_str
            and any(k in inbound_str for k in ("scp", "scope", "roles", *op.declared_security_scopes))
        ) or any(sc in inbound_str for sc in op.declared_security_scopes)
        if not has_scope_check:
            findings.append(
                Finding(
                    rule_id="APIM-019",
                    title="OpenAPI-to-APIM Authorization Scope Drift",
                    severity=Severity.HIGH,
                    owasp_api="API5:2023 Broken Function Level Authorization",
                    source="deterministic",
                    description=(
                        f"OpenAPI declares required OAuth scope(s) {op.declared_security_scopes} on {op.method} {op.path}, "
                        "but the effective APIM policy validates only a generic token without enforcing those scopes."
                    ),
                    evidence=f"Declared scopes: {op.declared_security_scopes}; no matching <required-claims> in <inbound>.",
                    recommendation=(
                        "Add <required-claims><claim name='scp' match='any'>...</claim></required-claims> inside "
                        "<validate-jwt> to enforce the exact scopes declared in OpenAPI."
                    ),
                )
            )

    # APIM-020: Liquid Template Injection in <set-body template="liquid">
    for sb_el in _iter_elements_by_tag(root, {"set-body"}):
        if sb_el.attrib.get("template", "").lower() == "liquid":
            body_txt = (sb_el.text or "").strip()
            if "context.Request" in body_txt and "Escape" not in body_txt and "replace" not in body_txt.lower():
                findings.append(
                    Finding(
                        rule_id="APIM-020",
                        title="Unsanitized Request Input in Liquid <set-body> Template",
                        severity=Severity.HIGH,
                        owasp_api="API8:2023 Security Misconfiguration",
                        source="deterministic",
                        description=(
                            f"<set-body template='liquid'> on {op.method} {op.path} interpolates raw request input "
                            "directly into a Liquid payload template without escaping, enabling JSON/template injection."
                        ),
                        evidence=body_txt[:220],
                        recommendation=(
                            "Avoid direct raw request interpolation in Liquid templates; use JSON-escaped filters "
                            "or strict schema validation via <validate-content> beforehand."
                        ),
                    )
                )

    return findings


def run_cross_operation_rules(
    operations: list[OperationSpec],
    policies_by_op: dict[str, EffectivePolicy],
) -> dict[str, list[Finding]]:
    """API-level cross-operation rules (e.g., OWASP API9:2023 shadow/legacy version drift)."""
    extra_findings: dict[str, list[Finding]] = {}

    groups: dict[tuple[str, str], list[tuple[int, OperationSpec, bool]]] = {}
    for op in operations:
        m = VERSION_PREFIX_PATTERN.match(op.path)
        if not m:
            continue
        ver_num = int(m.group(2))
        norm_path = re.sub(r"\{[^}]+\}", "{}", m.group(3).lower())
        policy = policies_by_op.get(op.operation_id)
        has_auth = False
        if policy:
            try:
                root = ET.fromstring(policy.full_xml)
                inbound = root.find("inbound")
                if inbound is not None and _iter_elements_by_tag(inbound, AUTH_TAGS):
                    has_auth = True
            except ET.ParseError:
                pass
        groups.setdefault((op.method, norm_path), []).append((ver_num, op, has_auth))

    for (_method, norm_path), entries in groups.items():
        if len(entries) < 2:
            continue
        max_ver = max(e[0] for e in entries)
        newer_has_auth = any(e[2] for e in entries if e[0] == max_ver)
        if not newer_has_auth:
            continue
        for ver_num, op, has_auth in entries:
            if ver_num < max_ver and not has_auth:
                extra_findings.setdefault(op.operation_id, []).append(
                    Finding(
                        rule_id="APIM-021",
                        title="Shadow / Legacy API Version Lacks Authentication Enforced on Newer Version",
                        severity=Severity.CRITICAL,
                        owasp_api="API9:2023 Improper Inventory Management",
                        source="deterministic",
                        description=(
                            f"Legacy route {op.method} {op.path} (v{ver_num}) omits gateway authentication while "
                            f"newer version v{max_ver} of '{norm_path}' enforces strict auth, creating a shadow API bypass."
                        ),
                        evidence=f"v{ver_num} ({op.path}) unauthenticated vs v{max_ver} authenticated.",
                        recommendation=(
                            f"Retire deprecated v{ver_num} route or enforce identical <validate-jwt> and rate-limit "
                            f"policies matching v{max_ver}."
                        ),
                    )
                )

    return extra_findings
