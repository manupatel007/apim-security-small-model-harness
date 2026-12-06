from __future__ import annotations

import json
import random
from pathlib import Path

from apim_auditor.models import SLMAnalysisOutput
from apim_auditor.parser import parse_openapi
from apim_auditor.remediator import REMEDIATION_ACTION_ENUM
from apim_auditor.slm import OWASP_API_TOP_10, SYSTEM_PROMPT

OUT_DIR = Path("training/data")

OWASP_MAP = {tag.split()[0]: tag for tag in OWASP_API_TOP_10}
ACTION_MAP = {
    "add_jwt_validation": "enable_strict_jwt",
    "enforce_rbac_claims": "enforce_admin_role_claim",
    "add_rate_limit": "add_rate_limit_by_key",
    "add_content_validation": "add_validate_content",
    "add_graphql_validation": "add_validate_content",
    "restrict_cors": "fix_cors_allowlist",
    "restrict_ssrf_targets": "replace_dynamic_ssrf_backend",
    "filter_response_fields": "add_bola_claim_check",
    "add_security_headers": "strip_server_headers",
    "sanitize_rewrite_uri": "add_validate_content",
    "use_named_value_secret": "enable_strict_jwt",
    "reorder_auth_first": "enable_strict_jwt",
    "sanitize_telemetry_logging": "sanitize_on_error",
    "replace_liquid_template": "add_validate_content",
    "remove_unsafe_cache": "add_rate_limit_by_key",
}


def _normalize_target(obj: dict) -> dict:
    norm = dict(obj)
    threats = []
    for t in norm.get("contextual_threats", []):
        t2 = dict(t)
        t2["owasp_api"] = OWASP_MAP.get(t2["owasp_api"], t2["owasp_api"])
        assert t2["owasp_api"] in OWASP_API_TOP_10, f"Invalid OWASP: {t2['owasp_api']}"
        threats.append(t2)
    norm["contextual_threats"] = threats
    mapped_actions = []
    for a in norm.get("remediation_actions", []):
        ma = ACTION_MAP.get(a, a)
        assert ma in REMEDIATION_ACTION_ENUM, f"Invalid action: {ma}"
        if ma not in mapped_actions:
            mapped_actions.append(ma)
    norm["remediation_actions"] = mapped_actions
    SLMAnalysisOutput.model_validate(norm)
    return norm


def _make_prompt(
    method: str,
    path: str,
    op_id: str,
    summary: str,
    path_params: list[str],
    query_params: list[str],
    req_fields: list[str],
    resp_fields: list[str],
    sensitive_hints: list[str],
    xml: str,
    gaps: list[str],
    flags: list[str] | None = None,
) -> str:
    lines = [
        f"OPERATION: {method} {path} (id={op_id})",
        f"SUMMARY: {summary}",
        f"PATH_PARAMS: {', '.join(path_params) or 'none'} | QUERY_PARAMS: {', '.join(query_params) or 'none'}",
        f"REQUEST_FIELDS: {', '.join(req_fields) or 'none'}",
        f"RESPONSE_FIELDS: {', '.join(resp_fields) or 'none'}",
        f"SENSITIVE_HINTS: {', '.join(sensitive_hints) or 'none'}",
    ]
    if flags:
        lines.append(f"OPENAPI_FLAGS: {' | '.join(flags)}")
    lines.extend(["", "EFFECTIVE_APIM_POLICY_XML:", xml.strip(), ""])
    if gaps:
        lines.append("CONFIRMED_GATEWAY_GAPS:")
        lines.extend([f"- {g}" for g in gaps])
        lines.extend(
            [
                "",
                "TASK:",
                "1. Report 1-2 semantic/business-logic threats referencing exact fields/params/headers from THIS operation.",
                "2. Choose all applicable remediation_actions and a safe recommended_rate_limit_rpm for this endpoint.",
                "3. Write a concise 1-2 sentence priority_summary specific to this endpoint.",
            ]
        )
    else:
        lines.extend(
            [
                "CONFIRMED_GATEWAY_GAPS: none (passed baseline deterministic checks).",
                "",
                "TASK:",
                "Inspect EFFECTIVE_APIM_POLICY_XML and OpenAPI fields for any subtle hidden vulnerability. Return contextual_threats: [] and remediation_actions: [] if properly hardened.",
            ]
        )
    return "\n".join(lines)


def _example(prompt: str, response_obj: dict) -> dict:
    clean_obj = _normalize_target(response_obj)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(clean_obj, ensure_ascii=False)},
        ]
    }


def _hardened_examples() -> list[dict]:
    """Contrastive hard-negative / adversarial near-miss hardened endpoints (0% FP discipline)."""
    examples: list[dict] = []

    # 1. Dual-auth JWT OR mTLS
    xml1 = """<policies><inbound><choose>
      <when condition="@(context.Request.Headers.ContainsKey(&quot;Authorization&quot;))">
        <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      </when>
      <otherwise><validate-client-certificate validate-revocation="true" /></otherwise>
    </choose><rate-limit-by-key calls="40" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound>
    <outbound><set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header></outbound></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/v3/clearing/batches/{batchId}", "getClearingBatch", "Retrieve clearing batch",
                ["batchId"], [], [], ["batchId", "status", "totalUsd"], [], xml1, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened with dual JWT/mTLS authentication and rate limiting.",
            },
        )
    )

    # 2. Outbound masked PII (tax_id / dob / bank_acct masked in C# outbound)
    xml2 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.User.Id)" />
    </inbound><outbound><set-body>@{
      var j = context.Response.Body.As<JObject>();
      j.Remove("tax_id"); j.Remove("bday"); j.Remove("bank_acct");
      return j.ToString();
    }</set-body></outbound></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/v2/beneficiaries/{benId}", "getBeneficiarySafe", "Fetch beneficiary details",
                ["benId"], [], [], ["benId", "displayName", "tax_id", "bday", "bank_acct"],
                ["tax_id", "bday", "bank_acct"], xml2, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened; outbound policy strips tax_id, bday, and bank_acct before returning.",
            },
        )
    )

    # 3. URL-encoded rewrite-uri with Uri.EscapeDataString
    xml3 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <rewrite-uri template="@(&quot;/catalog/items/&quot; + System.Uri.EscapeDataString(context.Request.MatchedParameters[&quot;sku&quot;]))" />
    </inbound><outbound><set-header name="Strict-Transport-Security" exists-action="override"><value>max-age=31536000</value></set-header></outbound></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/v2/catalog/{sku}", "getCatalogItem", "Fetch SKU metadata",
                ["sku"], [], [], ["sku", "title", "priceCents"], [], xml3, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened; rewrite-uri safely encodes sku via Uri.EscapeDataString.",
            },
        )
    )

    # 4. Caller-isolated GET cache-lookup with vary-by-header Authorization
    xml4 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      <rate-limit-by-key calls="50" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <cache-lookup vary-by-developer="false" vary-by-developer-groups="false">
        <vary-by-header>Authorization</vary-by-header>
      </cache-lookup>
    </inbound><outbound><cache-store duration="30" /></outbound></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/v2/subscribers/{subId}/entitlements", "getEntitlements", "List subscriber entitlements",
                ["subId"], [], [], ["subId", "tier", "features"], [], xml4, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened; GET cache is isolated per caller via Authorization header.",
            },
        )
    )

    # 5. Named-value backend secret (not hardcoded)
    xml5 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      <rate-limit-by-key calls="25" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <validate-content max-size="16384" unspecified-content-type-action="prevent" />
      <set-header name="X-Upstream-Key" exists-action="override"><value>{{upstream-vault-secret}}</value></set-header>
    </inbound><outbound /></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "POST", "/v2/shipments/dispatch", "dispatchShipment", "Dispatch parcel",
                [], [], ["parcelId", "carrierCode", "weightGrams"], ["trackingId", "status"], [], xml5, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened using Named Value secret injection, JWT auth, and content validation.",
            },
        )
    )

    # 6. HMAC webhook receiver with content validation + rate limit
    xml6 = """<policies><inbound>
      <rate-limit-by-key calls="120" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <validate-content max-size="32768" unspecified-content-type-action="prevent" />
      <choose><when condition="@(!context.Request.Headers.ContainsKey(&quot;X-Signature-256&quot;))">
        <return-response><set-status code="401" reason="Unauthorized" /></return-response>
      </when></choose>
    </inbound><outbound /></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "POST", "/v2/events/carrier-hook", "receiveCarrierHook", "Carrier webhook ingest",
                [], [], ["eventId", "parcelId", "timestamp"], [], [], xml6, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened with HMAC signature verification, rate limiting, and size limits.",
            },
        )
    )

    # 7. Public health endpoint with rate limit and security headers
    xml7 = """<policies><inbound>
      <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <return-response><set-status code="200" reason="OK" /><set-body>{"status":"up"}</set-body></return-response>
    </inbound><outbound><set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header></outbound></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/status/ready", "getReadiness", "Service readiness check",
                [], [], [], ["status"], [], xml7, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened for public health probing with rate limiting.",
            },
        )
    )

    # 8. Hardened GraphQL with validate-graphql-request + JWT + rate limit
    xml8 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401" />
      <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <validate-content max-size="32768" unspecified-content-type-action="prevent" />
      <validate-graphql-request max-size="32768" max-depth="5" />
    </inbound><outbound /></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "POST", "/v2/gql/catalog", "queryCatalogGql", "Catalog GraphQL query",
                [], [], ["query", "variables"], ["data"], [], xml8, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened with JWT validation, rate limits, and GraphQL depth/size enforcement.",
            },
        )
    )

    # 9. Hardened POST with RESPONSE_FIELDS: none (202 Accepted)
    xml9 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401">
        <required-claims><claim name="scp"><value>jobs.submit</value></claim></required-claims>
      </validate-jwt>
      <rate-limit-by-key calls="20" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
      <validate-content max-size="8192" unspecified-content-type-action="prevent" />
    </inbound><outbound /></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "POST", "/v2/batch/jobs", "submitBatchJob", "Enqueue batch job",
                [], [], ["jobType", "priority"], [], [], xml9, [], flags=["declared_oauth_scopes=jobs.submit"]
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened with OAuth scope enforcement, content limits, and throttling.",
            },
        )
    )

    # 10. Hardened with expanded admin fragment
    xml10 = """<policies><inbound>
      <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" failed-validation-httpcode="401">
        <required-claims><claim name="roles"><value>OrgAdmin</value></claim></required-claims>
      </validate-jwt>
      <rate-limit-by-key calls="20" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
    </inbound><outbound /></policies>"""
    examples.append(
        _example(
            _make_prompt(
                "GET", "/v2/org/compliance/summary", "getComplianceSummary", "Compliance summary",
                [], [], [], ["compliantCount", "failedCount", "evaluatedAt"], [], xml10, []
            ),
            {
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "Endpoint is properly hardened via inherited admin JWT role validation and rate limiting.",
            },
        )
    )

    # 11-16: Six more varied hardened controls across Insurance, Telecom, Aviation, Biotech, Energy, GovTech
    more_hardened = [
        ("GET", "/v2/flights/{flightNo}/gate", "getFlightGate", "Flight gate info", ["flightNo"], [], [], ["flightNo", "terminal", "gate"], xml4),
        ("POST", "/v2/meters/{meterId}/readings", "ingestMeterReading", "Submit smart meter reading", ["meterId"], [], ["kwh", "measuredAt"], [], xml9),
        ("GET", "/v2/policies/{policyNo}/coverage", "getPolicyCoverage", "Policy coverage summary", ["policyNo"], [], [], ["policyNo", "planTier", "deductible"], xml1),
        ("POST", "/v2/courses/{courseId}/enroll", "enrollStudent", "Enroll student", ["courseId"], [], ["studentId", "termCode"], ["enrollmentId"], xml5),
        ("GET", "/v2/samples/{sampleId}/qc", "getSampleQc", "Lab sample QC status", ["sampleId"], [], [], ["sampleId", "passed", "assayType"], xml2),
        ("GET", "/v2/permits/{permitId}", "getPermitStatus", "Permit status lookup", ["permitId"], [], [], ["permitId", "stage", "updatedAt"], xml3),
    ]
    for method, path, op_id, summary, pparams, qparams, reqf, respf, xml in more_hardened:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pparams, qparams, reqf, respf, [], xml, []),
                {
                    "contextual_threats": [],
                    "remediation_actions": [],
                    "priority_summary": "Endpoint is properly hardened; no gateway remediation required.",
                },
            )
        )

    return examples


def _vulnerable_examples() -> list[dict]:
    """Rich synthetic vulnerable examples across 12 non-heldout domains + cryptic abbreviations."""
    examples: list[dict] = []

    # --- GROUP A: Cryptic PII / PHI / HR / Financial Excessive Data Exposure (API3:2023) ---
    pii_scenarios = [
        (
            "GET", "/v2/payroll/employees/{empId}", "getEmployeePayroll", "Fetch employee payroll record",
            ["empId"], [], ["empId", "fullName", "sal_band", "ssn_last4", "home_zip", "bank_routing"],
            ["ssn_last4", "bank_routing"],
            "Payroll response exposes sensitive HR and financial fields (sal_band, ssn_last4, home_zip, bank_routing) without outbound filtering.",
            "Strip sal_band, ssn_last4, home_zip, and bank_routing in APIM outbound policy or restrict to authorized HR claims.",
            ["APIM-003 (high, API4:2023): Missing rate limiting."],
            ["add_rate_limit", "filter_response_fields"],
        ),
        (
            "GET", "/v2/underwriting/applicants/{appId}", "getUnderwritingApplicant", "Retrieve underwriting profile",
            ["appId"], [], ["appId", "applicantName", "tax_id", "bday", "med_dx", "acct_bal"],
            ["tax_id", "bday"],
            "Underwriting response leaks PII and medical data (tax_id, bday, med_dx, acct_bal) directly from backend.",
            "Apply outbound JSON filtering to remove or mask tax_id, bday, med_dx, and acct_bal.",
            ["APIM-004 (medium, API8:2023): Missing security headers."],
            ["add_security_headers", "filter_response_fields"],
        ),
        (
            "GET", "/v2/clinical/cases/{caseId}", "getClinicalCase", "Fetch clinical case",
            ["caseId"], [], ["caseId", "diag_codes", "patient_dob", "rx_notes", "ins_member_no"],
            ["patient_dob"],
            "Clinical response exposes PHI fields (diag_codes, patient_dob, rx_notes, ins_member_no) without outbound redaction.",
            "Enforce patient-scoped authorization and redact diag_codes, patient_dob, and rx_notes in outbound policy.",
            ["APIM-001 (critical, API2:2023): Missing inbound authentication.", "APIM-003 (high, API4:2023): Missing rate limit."],
            ["add_jwt_validation", "add_rate_limit", "filter_response_fields"],
        ),
        (
            "GET", "/v2/treasury/payouts/{payoutId}", "getTreasuryPayout", "Get payout breakdown",
            ["payoutId"], [], ["payoutId", "items.iban_dest", "items.tax_ref", "items.internal_memo", "amount"],
            ["items.iban_dest", "items.tax_ref"],
            "Nested array response leaks sensitive banking and internal fields (items.iban_dest, items.tax_ref, items.internal_memo).",
            "Filter nested array elements in outbound policy to remove iban_dest, tax_ref, and internal_memo.",
            ["APIM-003 (high, API4:2023): Missing rate limiting."],
            ["add_rate_limit", "filter_response_fields"],
        ),
        (
            "GET", "/v2/staff/directory/search", "searchStaffDirectory", "Lookup staff members",
            [], ["dept", "q"], ["empNo", "name", "comp_tier", "home_street", "nat_id", "bonus_pct"],
            ["nat_id"],
            "Staff directory exposes confidential HR compensation and PII fields (comp_tier, bonus_pct, home_street, nat_id).",
            "Strip comp_tier, bonus_pct, home_street, and nat_id in outbound transformation.",
            ["APIM-015 (high, API8:2023): Unsanitized rewrite-uri interpolation."],
            ["sanitize_rewrite_uri", "filter_response_fields"],
        ),
        (
            "GET", "/v2/insurance/claims/{claimNo}/audit", "getClaimAudit", "Retrieve claim audit lines",
            ["claimNo"], [], ["claimNo", "lines.claimant_dob", "lines.routing_iban", "lines.adjuster_priv_note"],
            ["lines.claimant_dob", "lines.routing_iban"],
            "Response exposes nested claimant PII and internal adjuster remarks (claimant_dob, routing_iban, adjuster_priv_note).",
            "Remove claimant_dob, routing_iban, and adjuster_priv_note in outbound response policy.",
            ["APIM-004 (medium, API8:2023): Missing security headers."],
            ["add_security_headers", "filter_response_fields"],
        ),
        (
            "GET", "/v2/workforce/profiles/{workerId}", "getWorkerProfile", "Get workforce profile",
            ["workerId"], [], ["workerId", "email", "comp_band", "home_addr", "ssn", "mgr_notes"],
            ["ssn"],
            "Workforce endpoint leaks confidential compensation and personal fields (comp_band, home_addr, ssn, mgr_notes).",
            "Apply outbound response projection to strip comp_band, home_addr, ssn, and mgr_notes.",
            ["APIM-003 (high, API4:2023): Missing rate limit."],
            ["add_rate_limit", "filter_response_fields"],
        ),
    ]
    base_xml_no_mask = "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>"
    for method, path, op_id, summary, pp, qp, respf, hints, desc, rec, gaps, actions in pii_scenarios:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, qp, [], respf, hints, base_xml_no_mask, gaps),
                {
                    "contextual_threats": [
                        {
                            "title": "Excessive Sensitive Data Exposure in Response",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": 30,
                    "priority_summary": f"Filter sensitive response fields on {op_id} and enforce missing gateway controls.",
                },
            )
        )

    # --- GROUP B: Mass Assignment & additionalProperties:true (API3:2023) ---
    mass_assign_scenarios = [
        (
            "PATCH", "/v2/merchants/{merchantId}", "patchMerchantConfig", "Modify merchant config",
            ["merchantId"], ["displayName", "priv_tier", "override_cap", "skip_kyc"],
            ["priv_tier", "override_cap", "skip_kyc"],
            "PATCH accepts privileged fields (priv_tier, override_cap, skip_kyc) with additionalProperties=true and no request schema validation.",
            "Enforce validate-content schema validation and strip priv_tier, override_cap, and skip_kyc from inbound payload.",
        ),
        (
            "PUT", "/v2/accounts/{acctId}/settings", "putAccountSettings", "Update account settings",
            ["acctId"], ["timezone", "usr_lvl", "is_superadmin", "credit_override"],
            ["usr_lvl", "is_superadmin", "credit_override"],
            "Request body allows mass assignment of privilege fields (usr_lvl, is_superadmin, credit_override) without schema filtering.",
            "Validate request body against a strict allowlist schema excluding usr_lvl, is_superadmin, and credit_override.",
        ),
        (
            "PATCH", "/v2/tenants/{tenantId}/billing", "patchTenantBilling", "Update tenant billing",
            ["tenantId"], ["billingEmail", "discount_pct", "bypass_billing", "entitlement_tier"],
            ["discount_pct", "bypass_billing"],
            "PATCH body exposes internal billing controls (discount_pct, bypass_billing, entitlement_tier) to client tampering.",
            "Reject undeclared fields with validate-content and strip discount_pct, bypass_billing, and entitlement_tier.",
        ),
        (
            "POST", "/v2/members/{memberId}/profile", "updateMemberProfile", "Update member record",
            ["memberId"], ["bio", "role_code", "kyc_verified", "payout_limit_override"],
            ["role_code", "kyc_verified"],
            "Endpoint allows client-controlled modification of role_code, kyc_verified, and payout_limit_override.",
            "Enforce strict inbound JSON schema allowlisting and block modification of role_code and kyc_verified.",
        ),
    ]
    xml_no_val = "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>"
    for method, path, op_id, summary, pp, reqf, hints, desc, rec in mass_assign_scenarios:
        examples.append(
            _example(
                _make_prompt(
                    method, path, op_id, summary, pp, [], reqf, [], hints, xml_no_val,
                    ["APIM-007 (medium, API3:2023): Missing request body validation.", "APIM-003 (high, API4:2023): Missing rate limiting."],
                    flags=["additionalProperties=true"],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Mass Assignment of Privileged Fields",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": ["add_content_validation", "add_rate_limit"],
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Block mass assignment of privileged fields on {op_id} using strict content validation and rate limits.",
                },
            )
        )

    # --- GROUP C: SSRF via <send-request> / dynamic <set-backend-service> / callback URLs + Auth Header Forwarding (API7:2023, API2:2023) ---
    ssrf_scenarios = [
        (
            "POST", "/v2/integrations/notify", "triggerNotifyCallback", "Dispatch partner notification",
            [], [], ["eventType", "callback_dest", "payload"], ["callback_dest"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <send-request mode="new" response-variable-name="cb"><set-url>@(context.Request.Body.As<JObject>(true)["callback_dest"].ToString())</set-url><set-method>POST</set-method></send-request>
            </inbound><outbound /></policies>""",
            ["APIM-013 (critical, API7:2023): Unvalidated user-controlled URL in send-request."],
            "SSRF via User-Controlled callback_dest",
            "API7:2023",
            "User-supplied callback_dest is passed directly into send-request set-url, enabling SSRF to internal metadata or private networks.",
            "Validate callback_dest against an HTTPS domain allowlist and block RFC1918/169.254.169.254 targets.",
            ["restrict_ssrf_targets", "add_content_validation", "add_rate_limit"],
        ),
        (
            "POST", "/v2/files/import-remote", "importRemoteAsset", "Import external file",
            [], [], ["source_uri", "folderId"], ["source_uri"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <send-request mode="copy" response-variable-name="upstream"><set-url>@(context.Request.Body.As<JObject>(true)["source_uri"].ToString())</set-url>
              <set-header name="Authorization" exists-action="override"><value>@(context.Request.Headers.GetValueOrDefault("Authorization",""))</value></set-header></send-request>
            </inbound><outbound /></policies>""",
            ["APIM-013 (critical, API7:2023): Dynamic URL in send-request with credential forwarding."],
            "SSRF and Authorization Header Forwarding to Untrusted Host",
            "API7:2023",
            "send-request fetches caller-supplied source_uri while forwarding the caller Authorization header, enabling SSRF and bearer token theft.",
            "Restrict source_uri to allowlisted HTTPS hosts and never forward Authorization headers to external targets.",
            ["restrict_ssrf_targets", "add_rate_limit"],
        ),
        (
            "POST", "/v2/webhooks/test-delivery", "testWebhookDelivery", "Test webhook endpoint",
            [], [], ["target_url", "sampleEvent"], ["target_url"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <set-backend-service base-url="@(context.Request.Body.As<JObject>(true)[&quot;target_url&quot;].ToString())" />
            </inbound><outbound /></policies>""",
            ["APIM-006 (critical, API7:2023): Dynamic set-backend-service base-url from request."],
            "Dynamic Backend SSRF via target_url",
            "API7:2023",
            "set-backend-service routes traffic to arbitrary caller-controlled target_url, enabling internal network pivoting and SSRF.",
            "Replace dynamic base-url with a static allowlist of approved backend service IDs.",
            ["restrict_ssrf_targets", "add_rate_limit"],
        ),
        (
            "GET", "/v2/preview/fetch", "fetchRemotePreview", "Fetch URL preview",
            [], ["dest_url"], [], ["dest_url"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <send-request mode="new" response-variable-name="p"><set-url>@(context.Request.Url.Query.GetValueOrDefault("dest_url",""))</set-url><set-method>GET</set-method></send-request>
            </inbound><outbound /></policies>""",
            ["APIM-013 (critical, API7:2023): Unvalidated query parameter in send-request."],
            "SSRF via Query Parameter dest_url",
            "API7:2023",
            "Unvalidated query parameter dest_url controls outbound send-request URL, allowing SSRF to cloud metadata endpoints.",
            "Enforce strict hostname allowlist and block link-local/private IP ranges before send-request.",
            ["restrict_ssrf_targets", "add_rate_limit"],
        ),
    ]
    for method, path, op_id, summary, pp, qp, reqf, hints, xml, gaps, title, owasp, desc, rec, actions in ssrf_scenarios:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, qp, reqf, [], hints, xml, gaps),
                {
                    "contextual_threats": [
                        {
                            "title": title,
                            "severity": "critical",
                            "owasp_api": owasp,
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": 15,
                    "priority_summary": f"Eliminate SSRF on {op_id} by allowlisting outbound hosts and stripping forwarded credentials.",
                },
            )
        )

    # --- GROUP D: Conditional <choose> Auth Bypass & Hardcoded Secrets (API2:2023 / API5:2023) ---
    auth_bypass_scenarios = [
        (
            "GET", "/v2/vault/secrets/{secretId}", "getVaultEntry", "Fetch vault entry",
            ["secretId"], ["secretId", "owner", "cipherMeta"],
            """<policies><inbound><choose>
              <when condition="@(context.Request.Headers.GetValueOrDefault(&quot;X-Debug-Bypass&quot;,&quot;&quot;) != &quot;1&quot;)">
                <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              </when>
            </choose></inbound><outbound /></policies>""",
            ["APIM-012 (critical, API2:2023): Conditional auth wrapped in choose with no otherwise fallback."],
            "Authentication Bypass via X-Debug-Bypass Header",
            "API2:2023",
            "Sending header X-Debug-Bypass: 1 skips validate-jwt inside the choose block, granting unauthenticated access to vault entries.",
            "Remove the X-Debug-Bypass conditional wrapper and enforce unconditional validate-jwt for all callers.",
            ["add_jwt_validation", "add_rate_limit"],
        ),
        (
            "GET", "/v2/admin/billing/export", "exportBillingLedger", "Export billing ledger",
            [], ["ledgerId", "cust_tin", "amount"],
            """<policies><inbound><choose>
              <when condition="@(!context.Request.Headers.ContainsKey(&quot;X-Internal-QA&quot;))">
                <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              </when>
            </choose></inbound><outbound /></policies>""",
            ["APIM-012 (critical, API2:2023): Conditional validate-jwt bypassable via header."],
            "Admin Auth Bypass via X-Internal-QA Header",
            "API5:2023",
            "Arbitrary clients can bypass JWT validation on admin export by adding X-Internal-QA header and exfiltrate cust_tin records.",
            "Remove conditional header bypass, enforce unconditional JWT + admin role claim, and strip cust_tin.",
            ["add_jwt_validation", "enforce_rbac_claims", "filter_response_fields"],
        ),
        (
            "POST", "/v2/partners/sync", "syncPartnerData", "Sync partner records",
            [], [],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <set-header name="Authorization" exists-action="override"><value>Bearer demo_tok_98234abcDEF567890</value></set-header>
            </inbound><outbound /></policies>""",
            ["APIM-014 (high, API2:2023): Hardcoded secret in set-header."],
            "Hardcoded Upstream Bearer Credential in Policy XML",
            "API2:2023",
            "Policy hardcodes static Bearer secret demo_tok_98234abcDEF567890 in set-header, risking secret leakage in version control.",
            "Move the upstream credential into Azure Key Vault-backed APIM Named Values or use Managed Identity.",
            ["use_named_value_secret", "add_rate_limit"],
        ),
        (
            "POST", "/v2/search/index-sync", "syncSearchIndex", "Trigger index sync",
            [], [],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <set-header name="X-Api-Key" exists-action="override"><value>ak_prod_f91e83bc77a01234</value></set-header>
            </inbound><outbound /></policies>""",
            ["APIM-014 (high, API2:2023): Hardcoded API key in set-header."],
            "Hardcoded API Key in Inbound Policy",
            "API2:2023",
            "Static X-Api-Key literal ak_prod_f91e83bc77a01234 is embedded directly in policy XML.",
            "Replace hardcoded X-Api-Key with Key Vault Named Value reference {{search-api-key}}.",
            ["use_named_value_secret", "add_rate_limit"],
        ),
    ]
    for method, path, op_id, summary, pp, respf, xml, gaps, title, owasp, desc, rec, actions in auth_bypass_scenarios:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, [], [], respf, [], xml, gaps),
                {
                    "contextual_threats": [
                        {
                            "title": title,
                            "severity": "critical" if owasp in ("API2:2023", "API5:2023") else "high",
                            "owasp_api": owasp,
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Remediate authentication bypass or hardcoded secret on {op_id} immediately.",
                },
            )
        )

    # --- GROUP E: Pre-Auth Policy Ordering, Telemetry Logging, OAuth Scope Drift, Liquid Injection, Poisoned CORS Fragment, Legacy Shadow API (APIM-017..021) ---
    advanced_scenarios = [
        (
            "POST", "/v2/shipments/enrich", "enrichShipmentPreAuth", "Enrich shipment details",
            [], [], ["shipmentId", "accountRef"], [], [],
            """<policies><inbound>
              <send-request mode="new" response-variable-name="enr"><set-url>https://internal.corp/enrich</set-url><set-method>GET</set-method></send-request>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
            </inbound><outbound /></policies>""",
            ["APIM-017 (high, API2:2023): Backend call send-request runs before validate-jwt."],
            "Pre-Authentication Backend Call Ordering Violation",
            "API2:2023",
            "Inbound send-request executes before validate-jwt, allowing unauthenticated callers to trigger internal enrichment requests.",
            "Move validate-jwt and rate-limit-by-key to the top of inbound before any send-request.",
            ["reorder_auth_first", "add_rate_limit"],
            None,
        ),
        (
            "POST", "/v2/cards/authorize", "authorizeCardPayment", "Authorize card transaction",
            [], [], ["pan", "cvv", "expiry", "amount"], [], ["pan", "cvv"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <log-to-eventhub logger-id="audit-eh">@(context.Request.Headers.GetValueOrDefault("Authorization","") + " " + context.Request.Body.As<string>(preserveContent: true))</log-to-eventhub>
            </inbound><outbound /></policies>""",
            ["APIM-018 (high, API3:2023): log-to-eventhub logs Authorization header and raw request body."],
            "Credential and Cardholder Data Logged to Event Hub",
            "API3:2023",
            "log-to-eventhub writes raw Authorization tokens and request body containing pan and cvv directly into telemetry logs.",
            "Remove Authorization header and raw body (pan/cvv) from log-to-eventhub; log only correlation IDs.",
            ["sanitize_telemetry_logging", "add_rate_limit"],
            None,
        ),
        (
            "POST", "/v2/treasury/transfers", "createTreasuryTransfer", "Create treasury transfer",
            [], [], ["fromAcct", "toAcct", "amountUsd"], [], [],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <rate-limit-by-key calls="20" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
            </inbound><outbound /></policies>""",
            ["APIM-019 (high, API5:2023): OpenAPI declares OAuth scope treasury.write not enforced in validate-jwt."],
            "OpenAPI-to-APIM OAuth Scope Enforcement Drift",
            "API5:2023",
            "OpenAPI requires treasury.write scope for createTreasuryTransfer, but validate-jwt omits required-claims scp verification.",
            "Add required-claims check for scp=treasury.write inside validate-jwt.",
            ["enforce_rbac_claims", "add_content_validation"],
            ["declared_oauth_scopes=treasury.write"],
        ),
        (
            "POST", "/v2/notifications/render", "renderEmailTemplate", "Render notification payload",
            [], [], ["recipient", "templateText", "vars"], [], [],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <set-body template="liquid">{"msg": "{{body.templateText}}"}</set-body>
            </inbound><outbound /></policies>""",
            ["APIM-020 (high, API8:2023): Liquid template renders untrusted request body input."],
            "Server-Side Liquid Template Injection",
            "API8:2023",
            "set-body template=\"liquid\" interpolates caller-controlled templateText without escaping, risking template/JSON injection.",
            "Replace Liquid set-body with typed C# JSON serialization (JObject) and validate input fields.",
            ["replace_liquid_template", "add_content_validation"],
            None,
        ),
        (
            "GET", "/v2/affiliate/stream", "getAffiliateStream", "Fetch affiliate data stream",
            [], [], [], ["streamId", "entries"], [],
            """<policies><inbound>
              <cors allow-credentials="true"><allowed-origins><origin>*</origin></allowed-origins></cors>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
            </inbound><outbound /></policies>""",
            ["APIM-005 (high, API8:2023): Wildcard CORS with allow-credentials=true."],
            "Wildcard CORS with Credentials Enabled",
            "API8:2023",
            "Inherited CORS fragment sets origin * with allow-credentials=true, enabling cross-origin authenticated data theft.",
            "Replace wildcard origin * with explicit trusted origins and disable allow-credentials unless strictly needed.",
            ["restrict_cors", "add_rate_limit"],
            None,
        ),
        (
            "GET", "/v1/subscribers/{subId}", "getSubscriberLegacyV1", "Retrieve subscriber record",
            ["subId"], [], [], ["subId", "fullName", "tax_id", "dob", "acct_bal"], ["tax_id", "dob"],
            """<policies><inbound><base /></inbound><outbound /></policies>""",
            [
                "APIM-001 (critical, API2:2023): Missing inbound authentication.",
                "APIM-021 (high, API9:2023): Legacy v1 endpoint lacks auth enforced on v2 counterpart.",
            ],
            "Unauthenticated Legacy v1 Shadow API Exposing PII",
            "API9:2023",
            "Deprecated /v1/subscribers/{subId} lacks JWT auth present on /v2 and exposes tax_id, dob, and acct_bal.",
            "Decommission legacy v1 route or enforce identical v2 JWT validation, rate limiting, and outbound PII masking.",
            ["add_jwt_validation", "add_rate_limit", "filter_response_fields"],
            None,
        ),
    ]
    for method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, title, owasp, desc, rec, actions, flags in advanced_scenarios:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, flags=flags),
                {
                    "contextual_threats": [
                        {
                            "title": title,
                            "severity": "critical" if owasp == "API2:2023" else "high",
                            "owasp_api": owasp,
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Fix {title.lower()} on {op_id} and enforce strict APIM gateway protections.",
                },
            )
        )

    # --- GROUP F: Sensitive Business Flow Brute-Force (API6:2023), Unsafe POST Caching (API8:2023), Unbounded Uploads (API4:2023), Secret Minting (API2/API3), IoT/BOLA Command Execution (API1/API5) ---
    biz_scenarios = [
        (
            "POST", "/v2/auth/pin/verify", "verifyPinCode", "Verify user PIN",
            [], [], ["sessionId", "pin_code"], ["verified"], ["pin_code"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limit.", "APIM-007 (medium, API3:2023): Missing content validation."],
            "Brute-Force Risk on PIN Verification Flow",
            "API6:2023",
            "Sensitive pin_code verification lacks strict per-caller rate limiting and lockout, enabling automated brute-force guessing.",
            "Apply strict rate-limit-by-key (e.g. 5 calls/min per caller/IP) and account lockout.",
            ["add_rate_limit", "add_content_validation"],
            5,
            None,
        ),
        (
            "POST", "/v2/rewards/voucher/claim", "claimRewardVoucher", "Redeem reward voucher",
            [], [], ["voucher_code", "accountId"], ["creditApplied"], [],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /><cache-lookup vary-by-developer=\"false\" /></inbound><outbound><cache-store duration=\"120\" /></outbound></policies>",
            ["APIM-016 (high, API8:2023): Unsafe cache-lookup on state-changing POST without Authorization vary-by."],
            "Voucher Brute-Force and Shared Authenticated POST Cache",
            "API6:2023",
            "State-changing voucher_code redemption uses shared cache-lookup without Authorization isolation and lacks strict throttling.",
            "Remove cache-lookup/cache-store on POST and enforce tight rate-limit-by-key (10 rpm) to block voucher enumeration.",
            ["remove_unsafe_cache", "add_rate_limit"],
            10,
            None,
        ),
        (
            "POST", "/v2/contracts/attachments", "uploadContractAttachment", "Upload contract attachment",
            [], [], ["docType", "file"], ["docId"], [],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limiting.", "APIM-007 (medium, API3:2023): Missing payload size limit."],
            "Unbounded Multipart File Upload DoS",
            "API4:2023",
            "multipart/form-data upload lacks validate-content max-size limits and rate limiting, enabling storage/memory exhaustion.",
            "Enforce validate-content max-size limit, allowlist content types, and add rate-limit-by-key.",
            ["add_content_validation", "add_rate_limit"],
            10,
            ["content_type=multipart/form-data"],
        ),
        (
            "POST", "/v2/oauth/clients/{clientId}/rotate", "rotateClientSecret", "Rotate OAuth client secret",
            ["clientId"], [], [], ["clientId", "client_secret", "signing_key", "rotatedAt"], ["client_secret", "signing_key"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limit.", "APIM-004 (medium, API8:2023): Missing security headers."],
            "Plaintext Secret and Signing Key Exposure in Response",
            "API3:2023",
            "Response returns plaintext client_secret and signing_key without admin RBAC claims, caching disabled, or strict rate limits.",
            "Enforce admin role claims, Cache-Control: no-store, tight rate limits, and minimize plaintext secret exposure.",
            ["enforce_rbac_claims", "add_rate_limit", "add_security_headers"],
            5,
            None,
        ),
        (
            "POST", "/v2/fleet/devices/{deviceId}/command", "sendDeviceCommand", "Send device control command",
            ["deviceId"], [], ["cmd", "firmware_uri", "wipe_device"], ["ackId"], ["firmware_uri", "wipe_device"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limit.", "APIM-007 (medium, API3:2023): Missing content validation."],
            "BOLA and Dangerous Device Command Execution",
            "API1:2023",
            "Endpoint accepts destructive wipe_device and firmware_uri commands for arbitrary deviceId without object ownership or role checks.",
            "Verify device ownership/operator claims, allowlist firmware_uri domains, and validate command schema.",
            ["enforce_rbac_claims", "add_content_validation", "add_rate_limit"],
            10,
            None,
        ),
        (
            "POST", "/v1/gql/explorer", "executeUnboundedGql", "Execute GraphQL request",
            [], [], ["query", "variables"], ["data"], [],
            "<policies><inbound><base /></inbound><outbound /></policies>",
            [
                "APIM-001 (critical, API2:2023): Missing inbound auth.",
                "APIM-003 (high, API4:2023): Missing rate limiting.",
                "APIM-007 (medium, API4:2023): Missing GraphQL depth/size validation.",
            ],
            "Unauthenticated Unbounded GraphQL Query DoS",
            "API4:2023",
            "Unauthenticated GraphQL endpoint lacks validate-graphql-request depth/size limits, allowing nested query exhaustion.",
            "Require JWT validation, add validate-graphql-request max-depth/max-size, and enforce rate limits.",
            ["add_jwt_validation", "add_graphql_validation", "add_rate_limit"],
            20,
            None,
        ),
        (
            "GET", "/v2/tenants/{tenantId}/invoices/{invId}", "getTenantInvoiceBola", "Retrieve tenant invoice",
            ["tenantId", "invId"], [], [], ["invId", "tax_id", "amountDue", "wire_iban"], ["tax_id", "wire_iban"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limit."],
            "Cross-Tenant BOLA and Sensitive Financial Field Exposure",
            "API1:2023",
            "Path parameters tenantId and invId lack tenant-claim ownership checks while response exposes tax_id and wire_iban.",
            "Verify JWT tenant claim matches path tenantId, strip tax_id/wire_iban if unneeded, and add rate limiting.",
            ["enforce_rbac_claims", "filter_response_fields", "add_rate_limit"],
            30,
            None,
        ),
        (
            "POST", "/v2/auth/otp/check", "checkOtpToken", "Validate one-time passcode",
            [], [], ["challengeId", "otp_token"], ["valid"], ["otp_token"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limiting."],
            "OTP Brute-Force Without Strict Throttling",
            "API6:2023",
            "otp_token verification endpoint has no rate limiting, enabling rapid brute-force attacks against one-time codes.",
            "Enforce tight rate-limit-by-key (5 calls/min) keyed by IP and challengeId.",
            ["add_rate_limit", "add_content_validation"],
            5,
            None,
        ),
    ]
    for method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, title, owasp, desc, rec, actions, rpm, flags in biz_scenarios:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, flags=flags),
                {
                    "contextual_threats": [
                        {
                            "title": title,
                            "severity": "critical" if owasp in ("API1:2023", "API2:2023") else "high",
                            "owasp_api": owasp,
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": rpm,
                    "priority_summary": f"Mitigate {title.lower()} on {op_id} via APIM gateway controls.",
                },
            )
        )

    # --- GROUP G: Subtle Hidden Vulnerability when CONFIRMED_GATEWAY_GAPS = none (0-det-gap subtle cases!) ---
    subtle_zero_gap = [
        (
            "GET", "/v2/hr/paystubs/{stubId}", "getPaystubCleanPolicy", "Get paystub",
            ["stubId"], [], [], ["stubId", "netPay", "comp_band", "ssn_full", "bank_iban"], ["ssn_full", "bank_iban"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
            </inbound><outbound><set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header></outbound></policies>""",
            "Unfiltered PII/Financial Fields in Response",
            "API3:2023",
            "Although inbound auth and rate limits exist, outbound policy returns comp_band, ssn_full, and bank_iban unmasked.",
            "Add outbound set-body JSON filtering to mask or drop ssn_full, bank_iban, and comp_band.",
            ["filter_response_fields"],
        ),
        (
            "POST", "/v2/users/{userId}/flags", "updateUserFlagsCleanPolicy", "Update user flags",
            ["userId"], [], ["newsletter", "is_admin", "override_limit"], [], ["is_admin", "override_limit"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
              <validate-content max-size="16384" unspecified-content-type-action="prevent" />
            </inbound><outbound /></policies>""",
            "Mass Assignment of Privileged Flags",
            "API3:2023",
            "Request body allows callers to submit is_admin and override_limit without property-level filtering.",
            "Strip is_admin and override_limit in APIM inbound transformation and enforce admin role claims.",
            ["add_content_validation", "enforce_rbac_claims"],
        ),
        (
            "POST", "/v2/auth/mfa/verify", "verifyMfaCleanPolicy", "Verify MFA code",
            [], [], ["userId", "mfa_code"], ["ok"], ["mfa_code"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <rate-limit-by-key calls="500" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
              <validate-content max-size="4096" unspecified-content-type-action="prevent" />
            </inbound><outbound /></policies>""",
            "Weak Rate Limit on MFA Verification Enables Brute-Force",
            "API6:2023",
            "Rate limit of 500 calls/min on mfa_code verification is far too permissive for a sensitive authentication flow.",
            "Tighten rate-limit-by-key to 5-10 calls/min per caller and userId.",
            ["add_rate_limit"],
        ),
        (
            "GET", "/v2/clinical/records/{recId}", "getClinicalRecordCleanPolicy", "Get clinical record",
            ["recId"], [], [], ["recId", "icd10_dx", "dob", "mrn"], ["dob"],
            """<policies><inbound>
              <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
              <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
            </inbound><outbound /></policies>""",
            "Potential BOLA and Unmasked PHI Exposure",
            "API3:2023",
            "Response returns PHI fields (icd10_dx, dob, mrn) without outbound redaction or patient-claim ownership check on recId.",
            "Enforce patient/provider claim ownership validation and filter sensitive PHI fields in outbound policy.",
            ["enforce_rbac_claims", "filter_response_fields"],
        ),
    ]
    for method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, title, owasp, desc, rec, actions in subtle_zero_gap:
        examples.append(
            _example(
                _make_prompt(method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, []),
                {
                    "contextual_threats": [
                        {
                            "title": title,
                            "severity": "high",
                            "owasp_api": owasp,
                            "description": desc,
                            "recommendation": rec,
                        }
                    ],
                    "remediation_actions": actions,
                    "priority_summary": f"Remediate hidden {title.lower()} on {op_id}.",
                },
            )
        )

    return examples


def _augment_variants(base_examples: list[dict], seed: int = 42) -> list[dict]:
    """Create deterministic lexical & structural paraphrases to broaden domain vocabulary."""
    rng = random.Random(seed)
    synonyms = [
        ("v2", "v3"),
        ("customers", "clients"),
        ("employees", "associates"),
        ("tax_id", "tin_num"),
        ("sal_band", "pay_grade"),
        ("home_addr", "res_addr"),
        ("callback_dest", "hook_uri"),
        ("otp_token", "totp_val"),
        ("firmware_uri", "fw_pkg_url"),
        ("priv_tier", "access_tier"),
        ("bypass_kyc", "skip_aml"),
        ("client_secret", "app_secret"),
        ("signing_key", "hmac_secret"),
    ]
    augmented = list(base_examples)
    for ex in base_examples:
        user_txt = ex["messages"][1]["content"]
        asst_txt = ex["messages"][2]["content"]
        # Pick 2 applicable replacements so prompt and target stay 100% consistent
        changed = False
        new_u, new_a = user_txt, asst_txt
        for old, new in rng.sample(synonyms, k=len(synonyms)):
            if old in new_u:
                new_u = new_u.replace(old, new)
                new_a = new_a.replace(old, new)
                changed = True
        if changed:
            augmented.append(
                {
                    "messages": [
                        ex["messages"][0],
                        {"role": "user", "content": new_u},
                        {"role": "assistant", "content": new_a},
                    ]
                }
            )
    rng.shuffle(augmented)
    return augmented


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    hardened = _hardened_examples()
    vulnerable = _vulnerable_examples()
    # Balance hardened near-misses (~35%) and vulnerable (~65%) for rock-solid 0% FP + high recall
    dataset = _augment_variants(hardened + vulnerable, seed=2025)

    # Verify ZERO leakage of operation IDs or paths from held-out evaluation suites
    heldout_ops: set[str] = set()
    heldout_paths: set[str] = set()
    for spec_file in (Path("samples_enterprise/openapi.yaml"), Path("samples_heldout/openapi.yaml")):
        if spec_file.exists():
            _, _, ops = parse_openapi(spec_file)
            for op in ops:
                heldout_ops.add(op.operation_id)
                heldout_paths.add(f"{op.method} {op.path}")
    for row in dataset:
        first_line = row["messages"][1]["content"].splitlines()[0]
        for op_id in heldout_ops:
            assert f"id={op_id})" not in first_line, f"Leakage detected: {op_id}"
        for mp in heldout_paths:
            assert f"OPERATION: {mp} " not in first_line, f"Leakage detected: {mp}"

    train_path = OUT_DIR / "train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Also build calibration text for llama-imatrix.exe (importance-matrix quantization)
    calib_chunks: list[str] = []
    for row in dataset[:45]:
        u = row["messages"][1]["content"]
        a = row["messages"][2]["content"]
        calib_chunks.append(f"### AUDIT INPUT\n{u}\n### AUDIT OUTPUT\n{a}\n")
    calib_path = OUT_DIR / "imatrix_calib.txt"
    calib_path.write_text("\n".join(calib_chunks), encoding="utf-8")

    n_hard = sum(1 for r in dataset if '"contextual_threats": []' in r["messages"][2]["content"])
    print(f"Built {len(dataset)} training examples ({n_hard} hardened, {len(dataset) - n_hard} vulnerable) -> {train_path}")
    print(f"Built imatrix calibration corpus ({calib_path.stat().st_size / 1024:.1f} KB) -> {calib_path}")


if __name__ == "__main__":
    main()
