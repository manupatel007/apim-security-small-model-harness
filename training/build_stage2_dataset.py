from __future__ import annotations

import json
import random
from pathlib import Path

from apim_auditor.models import SLMAnalysisOutput
from apim_auditor.parser import parse_openapi
from apim_auditor.remediator import REMEDIATION_ACTION_ENUM
from apim_auditor.slm import OWASP_API_TOP_10, SYSTEM_PROMPT
from build_dataset import _hardened_examples, _make_prompt, _normalize_target

OUT_PATH = Path("training/data/train_stage2.jsonl")
CALIB_PATH = Path("training/data/imatrix_calib_s2.txt")


def _ex(prompt: str, obj: dict) -> dict:
    clean = _normalize_target(obj)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": json.dumps(clean, ensure_ascii=False)},
        ]
    }


def _multi_threat_and_owasp_exact_examples() -> list[dict]:
    """High-precision, OWASP-exact, multi-threat synthetic curriculum (100% zero leakage)."""
    rows: list[dict] = []

    # 1. Legacy v1 shadow API + Cryptic PII -> TWO threats: API9:2023 + API3:2023
    for path, op_id, respf, hints in [
        ("/v1/subscribers/{subId}", "getSubscriberV1", ["subId", "fullName", "tax_id", "bday", "acct_bal"], ["tax_id", "bday"]),
        ("/v1/members/{memId}", "getMemberV1", ["memId", "name", "ssn_last4", "dob", "balance_usd"], ["ssn_last4", "dob"]),
        ("/v1/policyholders/{phId}", "getPolicyholderV1", ["phId", "holderName", "tin_num", "birth_dt", "cash_val"], ["tin_num", "birth_dt"]),
    ]:
        rows.append(
            _ex(
                _make_prompt(
                    "GET", path, op_id, "Fetch legacy record", [path.split("{")[1].rstrip("}")], [], [], respf, hints,
                    "<policies><inbound><base /></inbound><outbound /></policies>",
                    [
                        "APIM-001 (critical, API2:2023): Missing gateway auth.",
                        "APIM-021 (critical, API9:2023): Legacy v1 endpoint lacks auth enforced on v2.",
                    ],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Unauthenticated Legacy v1 Shadow API",
                            "severity": "critical",
                            "owasp_api": "API9:2023",
                            "description": f"Deprecated {path} bypasses v2 authentication controls, exposing a shadow inventory route.",
                            "recommendation": "Retire the v1 route or enforce identical v2 JWT validation and rate limits.",
                        },
                        {
                            "title": "Unmasked PII and Financial Data Exposure",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"Response returns sensitive fields ({', '.join(respf[2:])}) without outbound redaction.",
                            "recommendation": f"Strip {', '.join(respf[2:])} in APIM outbound policy or mask sensitive values.",
                        },
                    ],
                    "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key", "add_bola_claim_check"],
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Lock down shadow route {path} with JWT auth and mask sensitive PII fields.",
                },
            )
        )

    # 2. Conditional <choose> debug bypass + PHI/Medical Exposure -> TWO threats: API2:2023 + API3:2023
    for path, op_id, hdr, respf in [
        ("/v2/clinical/charts/{chartId}", "getClinicalChart", "X-Debug-Skip", ["chartId", "diag_codes", "patient_dob", "mrn"]),
        ("/v2/lab/results/{resId}", "getLabResult", "X-QA-Override", ["resId", "pathology_codes", "dob", "ssn_last4"]),
        ("/v2/ehr/encounters/{encId}", "getEhrEncounter", "X-Bypass-Auth", ["encId", "icd_codes", "birth_date", "clinical_notes"]),
    ]:
        xml = f"""<policies><inbound><choose><when condition="@(!context.Request.Headers.ContainsKey(&quot;{hdr}&quot;))">
          <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" /></when></choose></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "GET", path, op_id, "Fetch medical record", [path.split("{")[1].rstrip("}")], [], [], respf, [respf[2]], xml,
                    ["APIM-012 (critical, API2:2023): Conditional auth inside choose without otherwise fallback."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": f"Authentication Bypass via {hdr} Header",
                            "severity": "critical",
                            "owasp_api": "API2:2023",
                            "description": f"Supplying header {hdr} skips validate-jwt inside the choose block, allowing unauthenticated access.",
                            "recommendation": f"Remove the {hdr} conditional wrapper and enforce unconditional validate-jwt.",
                        },
                        {
                            "title": "Unredacted PHI Returned in Response",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"Response exposes medical and personal fields ({', '.join(respf[1:])}) without outbound filtering.",
                            "recommendation": f"Enforce patient-claim checks and redact {', '.join(respf[1:])} in outbound policy.",
                        },
                    ],
                    "remediation_actions": ["enable_strict_jwt", "add_bola_claim_check", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Remove {hdr} auth bypass on {op_id} and protect returned PHI fields.",
                },
            )
        )

    # 3. Unsanitized rewrite-uri + Cryptic HR Compensation/PII -> TWO threats: API8:2023 + API3:2023
    for path, op_id, qparam, respf in [
        ("/internal/staff/query", "queryStaffHr", "dept", ["staffId", "name", "sal_band", "res_addr", "ssn"]),
        ("/internal/workforce/find", "findWorkforceHr", "term", ["empNo", "fullName", "comp_tier", "home_street", "nat_id"]),
        ("/internal/payroll/search", "searchPayrollHr", "filter", ["empId", "email", "pay_grade", "home_addr", "tax_id"]),
    ]:
        xml = f"""<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
          <rewrite-uri template="@(&quot;/hr/api?q=&quot; + context.Request.Url.Query.GetValueOrDefault(&quot;{qparam}&quot;,&quot;&quot;))" /></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "GET", path, op_id, "Search internal HR records", [], [qparam], [], respf, [respf[-1]], xml,
                    ["APIM-015 (high, API8:2023): Unsanitized query param in rewrite-uri."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": f"Backend Path/Query Injection via {qparam}",
                            "severity": "high",
                            "owasp_api": "API8:2023",
                            "description": f"Query parameter {qparam} is concatenated directly into rewrite-uri without Uri.EscapeDataString.",
                            "recommendation": f"Encode {qparam} with System.Uri.EscapeDataString and validate against an allowlist.",
                        },
                        {
                            "title": "Confidential HR Compensation and PII Exposure",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"Response leaks sensitive HR fields ({', '.join(respf[2:])}) directly to callers.",
                            "recommendation": f"Strip {', '.join(respf[2:])} in outbound policy unless caller has HR-admin claims.",
                        },
                    ],
                    "remediation_actions": ["add_validate_content", "enforce_admin_role_claim", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 25,
                    "priority_summary": f"Sanitize {qparam} in rewrite-uri and strip confidential HR fields on {op_id}.",
                },
            )
        )

    # 4. Nested Array PII/Banking Exposure -> API3:2023 + API1:2023
    for path, op_id, pparam, respf in [
        ("/v2/payouts/{payoutId}", "getPayoutLines", "payoutId", ["payoutId", "lines.iban_dest", "lines.tax_id", "lines.dob", "lines.priv_note"]),
        ("/v2/settlements/{setId}", "getSettlementLines", "setId", ["setId", "entries.beneficiary_iban", "entries.tin", "entries.bday", "entries.memo"]),
        ("/v2/reimbursements/{reimbId}", "getReimbursementLines", "reimbId", ["reimbId", "items.bank_iban", "items.ssn_last4", "items.dob", "items.auditor_note"]),
    ]:
        xml = """<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
          <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "GET", path, op_id, "Retrieve financial line items", [pparam], [], [], respf, [respf[1], respf[2]], xml,
                    ["APIM-009 (medium, API1:2023): Missing object-level claim check."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Nested Array Banking and PII Exposure",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"Nested response fields ({', '.join(respf[1:])}) expose banking IBANs, PII, and internal notes without outbound filtering.",
                            "recommendation": f"Project response payload in outbound policy to remove {', '.join(respf[1:])}.",
                        },
                        {
                            "title": f"Missing Object Ownership Check on {pparam}",
                            "severity": "high",
                            "owasp_api": "API1:2023",
                            "description": f"Any authenticated token can query arbitrary {pparam} values without owner or tenant claim verification.",
                            "recommendation": f"Verify JWT owner/tenant claim matches {pparam} ownership before forwarding.",
                        },
                    ],
                    "remediation_actions": ["add_bola_claim_check", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 25,
                    "priority_summary": f"Filter nested PII/IBAN fields and enforce {pparam} ownership checks on {op_id}.",
                },
            )
        )

    # 5. OTP / PIN / Voucher Brute-Force -> STRICTLY API6:2023!
    for path, op_id, reqf, xml, gaps in [
        (
            "/v2/auth/pin-check", "verifyPinFlow", ["sessionId", "pin_code"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limiting.", "APIM-007 (medium, API3:2023): Missing content validation."],
        ),
        (
            "/v2/auth/totp/validate", "validateTotpFlow", ["userId", "totp_code"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limiting."],
        ),
        (
            "/v2/promotions/voucher/apply", "applyVoucherCode", ["accountId", "voucher_code"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /><cache-lookup vary-by-developer=\"false\" /></inbound><outbound><cache-store duration=\"60\" /></outbound></policies>",
            ["APIM-016 (high, API8:2023): Unsafe POST cache-lookup without Authorization vary-by."],
        ),
    ]:
        has_cache = "cache-lookup" in xml
        threats = [
            {
                "title": f"Automated Brute-Force of {reqf[1]} Flow",
                "severity": "high",
                "owasp_api": "API6:2023",
                "description": f"Sensitive {reqf[1]} verification flow lacks tight per-caller throttling, allowing automated brute-force guessing.",
                "recommendation": "Enforce strict rate-limit-by-key (5 calls/min per caller and IP) and lockout controls.",
            }
        ]
        if has_cache:
            threats.append(
                {
                    "title": "Cross-User Cache Poisoning on Authenticated POST",
                    "severity": "high",
                    "owasp_api": "API8:2023",
                    "description": "cache-lookup on authenticated POST omits Authorization in vary-by-header, leaking responses across users.",
                    "recommendation": "Remove cache-lookup/cache-store on state-changing POST operations.",
                }
            )
        rows.append(
            _ex(
                _make_prompt("POST", path, op_id, "Validate code", [], [], reqf, ["valid"], [reqf[1]], xml, gaps),
                {
                    "contextual_threats": threats,
                    "remediation_actions": ["add_rate_limit_by_key", "add_validate_content"],
                    "recommended_rate_limit_rpm": 5,
                    "priority_summary": f"Apply strict 5 rpm throttling to stop {reqf[1]} brute-force on {op_id}.",
                },
            )
        )

    # 6. Plaintext Secret / Signing Key Minting -> API3:2023 + API2:2023
    for path, op_id, respf in [
        ("/v2/apps/{appId}/credentials", "mintAppCredential", ["appId", "app_secret", "hmac_key", "expiresAt"]),
        ("/v2/keys/{keyId}/issue", "issueApiKey", ["keyId", "api_secret", "signing_secret", "createdAt"]),
    ]:
        rows.append(
            _ex(
                _make_prompt(
                    "POST", path, op_id, "Issue API credentials", [path.split("{")[1].rstrip("}")], [], [], respf, [respf[1], respf[2]],
                    "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
                    ["APIM-003 (high, API4:2023): Missing rate limit.", "APIM-008 (high, API5:2023): Missing admin role claim."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Plaintext Secret and Signing Key Returned in Response",
                            "severity": "critical",
                            "owasp_api": "API3:2023",
                            "description": f"Response returns raw {respf[1]} and {respf[2]} without Cache-Control: no-store or strict admin claim enforcement.",
                            "recommendation": "Require admin role claims, add Cache-Control: no-store, and tighten rate limits to 5 rpm.",
                        }
                    ],
                    "remediation_actions": ["enforce_admin_role_claim", "add_rate_limit_by_key", "strip_server_headers"],
                    "recommended_rate_limit_rpm": 5,
                    "priority_summary": f"Enforce admin RBAC, no-store headers, and tight rate limits on secret minting ({op_id}).",
                },
            )
        )

    # 7. Hardcoded Upstream Secret in <set-header> -> API2:2023
    for path, op_id, hdr, val in [
        ("/v2/upstream/sync", "syncUpstreamBearer", "Authorization", "Bearer demo_tok_847291abcdef0123"),
        ("/v2/gql/proxy", "proxyUpstreamGql", "X-Internal-Key", "ik_prod_9128374655abcd"),
    ]:
        xml = f"""<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
          <set-header name="{hdr}" exists-action="override"><value>{val}</value></set-header></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "POST", path, op_id, "Proxy upstream request", [], [], ["payload"], ["ok"], [], xml,
                    ["APIM-014 (high, API2:2023): Hardcoded secret literal in set-header."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": f"Hardcoded {hdr} Secret Embedded in Policy XML",
                            "severity": "high",
                            "owasp_api": "API2:2023",
                            "description": f"Inbound set-header embeds static {hdr} credential directly in policy XML, risking secret exposure.",
                            "recommendation": f"Store {hdr} secret in Azure Key Vault via APIM Named Value or Managed Identity.",
                        }
                    ],
                    "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 30,
                    "priority_summary": f"Replace hardcoded {hdr} secret on {op_id} with a Key Vault Named Value.",
                },
            )
        )

    # 8. Telemetry Credential/Body Logging (<log-to-eventhub>) -> API3:2023
    for path, op_id, reqf in [
        ("/v2/cards/charge", "chargeCardEventHub", ["card_no", "cvv", "amount"]),
        ("/v2/auth/token-exchange", "exchangeTokenEventHub", ["assertion", "client_secret"]),
    ]:
        xml = """<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
          <log-to-eventhub logger-id="eh-sec">@(context.Request.Headers.GetValueOrDefault("Authorization","") + context.Request.Body.As<string>(true))</log-to-eventhub></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "POST", path, op_id, "Process sensitive request", [], [], reqf, [], reqf[:2], xml,
                    ["APIM-018 (high, API3:2023): log-to-eventhub logs Authorization header and raw request body."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Bearer Token and Sensitive Body Logged to Event Hub",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"log-to-eventhub captures raw Authorization credentials and request fields ({', '.join(reqf[:2])}) in telemetry logs.",
                            "recommendation": "Strip Authorization headers and request body secrets from log-to-eventhub; log request IDs only.",
                        }
                    ],
                    "remediation_actions": ["sanitize_on_error", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Remove Authorization and {', '.join(reqf[:2])} from Event Hub telemetry on {op_id}.",
                },
            )
        )

    # 9. Mass Assignment with additionalProperties=true -> API3:2023
    for path, op_id, reqf in [
        ("/v2/merchants/{mId}", "patchMerchantTier", ["name", "access_tier", "override_limit", "bypass_kyc"]),
        ("/v2/users/{uId}/account", "patchUserPrivileges", ["displayName", "usr_lvl", "is_admin", "credit_override"]),
    ]:
        rows.append(
            _ex(
                _make_prompt(
                    "PATCH", path, op_id, "Update resource", [path.split("{")[1].rstrip("}")], [], reqf, [], reqf[1:],
                    "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
                    ["APIM-007 (medium, API3:2023): Missing request validation."],
                    flags=["additionalProperties=true"],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": "Mass Assignment of Privileged Request Fields",
                            "severity": "high",
                            "owasp_api": "API3:2023",
                            "description": f"PATCH accepts privileged fields ({', '.join(reqf[1:])}) with additionalProperties=true and no schema validation.",
                            "recommendation": f"Enforce validate-content strict schema and strip {', '.join(reqf[1:])} from client payloads.",
                        }
                    ],
                    "remediation_actions": ["add_validate_content", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 20,
                    "priority_summary": f"Block mass assignment of {', '.join(reqf[1:])} on {op_id} via strict schema validation.",
                },
            )
        )

    # 10. SSRF + Auth Header Forwarding -> TWO threats: API7:2023 + API2:2023
    for path, op_id, reqf in [
        ("/v2/hooks/dispatch", "dispatchHookSsrf", ["eventId", "callback_dest"]),
        ("/v2/assets/pull", "pullRemoteAssetSsrf", ["assetId", "source_url"]),
    ]:
        xml = f"""<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
          <send-request mode="new" response-variable-name="r"><set-url>@(context.Request.Body.As<JObject>(true)["{reqf[1]}"].ToString())</set-url>
          <set-header name="Authorization" exists-action="override"><value>@(context.Request.Headers.GetValueOrDefault("Authorization",""))</value></set-header></send-request></inbound><outbound /></policies>"""
        rows.append(
            _ex(
                _make_prompt(
                    "POST", path, op_id, "Fetch external resource", [], [], reqf, [], [reqf[1]], xml,
                    ["APIM-013 (critical, API7:2023): Unvalidated caller URL in send-request."],
                ),
                {
                    "contextual_threats": [
                        {
                            "title": f"SSRF via Caller-Controlled {reqf[1]}",
                            "severity": "critical",
                            "owasp_api": "API7:2023",
                            "description": f"send-request fetches arbitrary {reqf[1]} from the request body, exposing internal services and cloud metadata.",
                            "recommendation": f"Validate {reqf[1]} against an HTTPS domain allowlist and block private IP ranges.",
                        },
                        {
                            "title": "Authorization Credential Forwarding to Untrusted Host",
                            "severity": "high",
                            "owasp_api": "API2:2023",
                            "description": "send-request forwards the caller Authorization header to external destinations, leaking bearer tokens.",
                            "recommendation": "Strip the Authorization header before outbound send-request calls.",
                        },
                    ],
                    "remediation_actions": ["replace_dynamic_ssrf_backend", "add_validate_content", "add_rate_limit_by_key"],
                    "recommended_rate_limit_rpm": 15,
                    "priority_summary": f"Allowlist {reqf[1]} hosts and strip forwarded Authorization headers on {op_id}.",
                },
            )
        )

    # 11. OAuth Scope Drift (API5), Pre-Auth Ordering (API2), Liquid Injection (API8), Wildcard CORS (API8), Multipart Upload DoS (API4), IoT Destructive Command BOLA (API1/API5)
    singles = [
        (
            "POST", "/v2/treasury/wire", "postTreasuryWire", "Create wire", [], [], ["amount", "destAcct"], [], [],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-019 (high, API5:2023): OpenAPI OAuth scope wire.write missing in validate-jwt."],
            ["declared_oauth_scopes=wire.write"],
            "OpenAPI-to-APIM OAuth Scope Drift", "high", "API5:2023",
            "OpenAPI requires OAuth scope wire.write, but validate-jwt lacks required-claims scp verification.",
            "Add required-claims scp=wire.write enforcement to validate-jwt.",
            ["enforce_admin_role_claim", "add_validate_content"],
        ),
        (
            "POST", "/v2/shipments/enrich", "enrichShipmentOrder", "Enrich shipment", [], [], ["shipmentId"], [], [],
            "<policies><inbound><send-request mode=\"new\" response-variable-name=\"e\"><set-url>https://internal.corp/e</set-url><set-method>GET</set-method></send-request><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-017 (high, API2:2023): send-request executes before validate-jwt."],
            None,
            "Pre-Authentication Backend Call Ordering Flaw", "high", "API2:2023",
            "send-request runs prior to validate-jwt, allowing unauthenticated callers to invoke internal enrichment endpoints.",
            "Move validate-jwt and rate-limit-by-key ahead of send-request in inbound.",
            ["enable_strict_jwt", "add_rate_limit_by_key"],
        ),
        (
            "POST", "/v2/alerts/render", "renderAlertLiquid", "Render alert", [], [], ["channel", "bodyTemplate"], [], [],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /><set-body template=\"liquid\">{\"text\":\"{{body.bodyTemplate}}\"}</set-body></inbound><outbound /></policies>",
            ["APIM-020 (high, API8:2023): Liquid set-body interpolates untrusted request input."],
            None,
            "Liquid Template Injection via bodyTemplate", "high", "API8:2023",
            "set-body template=\"liquid\" injects untrusted bodyTemplate directly into JSON output without escaping.",
            "Replace Liquid set-body with typed C# JObject serialization and validate input fields.",
            ["add_validate_content", "add_rate_limit_by_key"],
        ),
        (
            "GET", "/v2/affiliate/stream", "getAffiliateStream", "Affiliate feed", [], [], [], ["streamId", "items"], [],
            "<policies><inbound><cors allow-credentials=\"true\"><allowed-origins><origin>*</origin></allowed-origins></cors><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-004 (high, API8:2023): Wildcard CORS with allow-credentials=true."],
            None,
            "Wildcard CORS with Credentials Enabled", "high", "API8:2023",
            "Inherited CORS fragment permits origin * with allow-credentials=true, enabling cross-origin authenticated data theft.",
            "Replace wildcard origin * with explicit trusted origins.",
            ["fix_cors_allowlist", "add_rate_limit_by_key"],
        ),
        (
            "POST", "/v2/contracts/attachments", "uploadContractFile", "Upload contract", [], [], ["docType", "file"], ["fileId"], [],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-003 (high, API4:2023): Missing rate limiting.", "APIM-007 (medium, API3:2023): Missing validate-content max-size."],
            ["content_type=multipart/form-data"],
            "Unbounded Multipart File Upload Resource Exhaustion", "high", "API4:2023",
            "multipart/form-data upload lacks validate-content max-size limits and rate limiting, enabling memory/storage DoS.",
            "Add validate-content max-size limit, restrict allowed MIME types, and apply rate-limit-by-key.",
            ["add_validate_content", "add_rate_limit_by_key"],
        ),
        (
            "POST", "/v2/fleet/devices/{deviceId}/exec", "execDeviceCmd", "Device command", ["deviceId"], [], ["action", "firmware_url", "factory_wipe"], ["jobId"], ["firmware_url", "factory_wipe"],
            "<policies><inbound><validate-jwt header-name=\"Authorization\" require-expiration-time=\"true\" require-signed-tokens=\"true\" /></inbound><outbound /></policies>",
            ["APIM-009 (high, API1:2023): Missing object ownership check.", "APIM-007 (medium, API3:2023): Missing content validation."],
            None,
            "Destructive IoT Device Command BOLA and Firmware SSRF Risk", "critical", "API1:2023",
            "Endpoint allows arbitrary callers to invoke factory_wipe or push untrusted firmware_url to any deviceId without ownership checks.",
            "Verify device ownership claims, allowlist signed firmware_url domains, and validate command payloads.",
            ["add_bola_claim_check", "enforce_admin_role_claim", "add_validate_content"],
        ),
    ]
    for method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, flags, title, sev, owasp, desc, rec, actions in singles:
        rows.append(
            _ex(
                _make_prompt(method, path, op_id, summary, pp, qp, reqf, respf, hints, xml, gaps, flags=flags),
                {
                    "contextual_threats": [
                        {"title": title, "severity": sev, "owasp_api": owasp, "description": desc, "recommendation": rec}
                    ],
                    "remediation_actions": actions,
                    "recommended_rate_limit_rpm": 15,
                    "priority_summary": f"Remediate {title.lower()} on {op_id}.",
                },
            )
        )

    return rows


def main() -> None:
    hardened = _hardened_examples()  # 16 contrastive hardened near-misses
    vulnerable = _multi_threat_and_owasp_exact_examples()  # 31 high-precision multi-threat / OWASP-exact examples
    dataset = hardened + vulnerable
    random.Random(99).shuffle(dataset)

    # Strict ZERO-leakage assertion against BOTH evaluation suites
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
            assert f"id={op_id})" not in first_line, f"Leakage: {op_id}"
        for mp in heldout_paths:
            assert f"OPERATION: {mp} " not in first_line, f"Leakage: {mp}"

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    calib = [f"### AUDIT INPUT\n{r['messages'][1]['content']}\n### AUDIT OUTPUT\n{r['messages'][2]['content']}\n" for r in dataset]
    CALIB_PATH.write_text("\n".join(calib), encoding="utf-8")

    n_hard = sum(1 for r in dataset if '"contextual_threats": []' in r["messages"][2]["content"])
    n_multi = sum(1 for r in dataset if len(json.loads(r["messages"][2]["content"])["contextual_threats"]) == 2)
    print(f"Built Stage-2 curriculum: {len(dataset)} examples ({n_hard} hardened, {len(dataset)-n_hard} vuln, {n_multi} multi-threat) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
