from __future__ import annotations

import copy
import json
import random
from collections import Counter
from pathlib import Path

from apim_auditor.models import SLMAnalysisOutput
from apim_auditor.parser import parse_openapi
from apim_auditor.remediator import REMEDIATION_ACTION_ENUM
from apim_auditor.slm import OWASP_API_CODES, OWASP_CODE_TO_FULL, SYSTEM_PROMPT

OUT_SFT = Path("training/data/sft_2k.jsonl")
OUT_ORPO = Path("training/data/orpo_2k_pairs.jsonl")
OUT_CALIB = Path("training/data/imatrix_calib_2k.txt")
OUT_STATS = Path("training/data/dataset_2k_stats.json")

TARGET_COUNT = 2000

# 12 enterprise industry verticals with ZERO overlap against samples/, samples_enterprise/, samples_heldout/
DOMAINS = [
    ("aviation", "flight", "pnrId", "aircraft", "crew"),
    ("telecom", "subscriber", "msisdnId", "sim", "tower"),
    ("logistics", "shipment", "waybillId", "freight", "depot"),
    ("energy", "meter", "gridNodeId", "substation", "tariff"),
    ("insurance", "policy", "claimRef", "underwriter", "actuary"),
    ("edtech", "enrollment", "learnerId", "transcript", "campus"),
    ("govtech", "permit", "citizenRef", "registry", "docket"),
    ("adtech", "campaign", "advertiserId", "bidder", "impression"),
    ("agritech", "harvest", "parcelId", "silo", "cooperative"),
    ("pharma", "trial", "cohortId", "compound", "formulary"),
    ("streaming", "license", "studioId", "catalog", "royalty"),
    ("proptech", "lease", "unitRef", "escrow", "appraisal"),
]

SENSITIVE_PII_BUNDLES = [
    (["tin_num", "dob_dt", "acct_bal"], "tax ID, date of birth, and account balance"),
    (["nat_id", "birth_dt", "iban_num"], "national ID, birth date, and IBAN"),
    (["ssn_last4", "home_addr", "sal_band"], "SSN suffix, residential address, and salary band"),
    (["passport_no", "dob", "routing_no"], "passport number, date of birth, and bank routing number"),
    (["tax_id", "res_addr", "comp_tier"], "tax identifier, home address, and compensation tier"),
    (["mrn_code", "icd10_dx", "patient_dob"], "medical record number, ICD-10 diagnosis, and birth date"),
    (["drv_lic", "dob_str", "net_worth"], "driver license number, birth date, and net worth"),
    (["ein_num", "wire_acct", "swift_bic"], "employer tax ID, wire account, and SWIFT BIC"),
    (["med_rx", "diag_codes", "dob_iso"], "prescription data, diagnosis codes, and birth date"),
    (["gov_id", "maiden_nm", "credit_score"], "government ID, security question data, and credit score"),
]

MASS_ASSIGN_BUNDLES = [
    (["is_admin", "role_lvl", "org_tier"], "privilege escalation fields"),
    (["credit_lim", "fee_waived", "risk_band"], "financial limit and risk override fields"),
    (["approved_by", "acct_status", "kyc_passed"], "approval and compliance bypass fields"),
    (["clearance_lvl", "bypass_mfa", "tenant_role"], "security clearance and MFA bypass fields"),
    (["discount_pct", "payout_iban", "auto_approve"], "commercial pricing and payout destination fields"),
    (["quota_max", "is_staff", "billing_exempt"], "quota and billing exemption fields"),
]

DEBUG_HEADERS = [
    "X-Internal-Bypass", "X-QA-Skip-Auth", "X-Smoke-Test", "X-Dev-Override",
    "X-Support-Impersonate", "X-Canary-Pass", "X-Perf-Bypass", "X-LoadTest-Skip",
    "X-Staging-Trust", "X-Diag-Override",
]

SSRF_PARAMS = [
    ("hookUri", "webhook callback URI"),
    ("docSrcUrl", "document source URL"),
    ("destHost", "destination backend host"),
    ("feedEndpoint", "remote feed endpoint URL"),
    ("mirrorUrl", "remote mirror URL"),
    ("notifyTarget", "outbound notification target URL"),
    ("importSrc", "external import source URL"),
    ("proxyTarget", "proxied backend target URL"),
]

REWRITE_PARAMS = ["q", "filter", "dept", "region", "code", "tag", "segment", "category", "routeKey", "lookup"]

SECRET_HEADERS = [
    ("Authorization", "Bearer demo_tok_98a7f2c4e1b0d3a6f9c2e5b8"),
    ("X-Api-Key", "ak_prod_71d3e9f4a2b8c6d1e0f3a5b7"),
    ("Ocp-Apim-Subscription-Key", "8f4c2a1d9e7b6053a4c8d2e1f9b7a6c3"),
    ("X-Partner-Secret", "prt_sec_44b9d1e8f2a6c3b5d7e9f1a3"),
    ("X-Service-Token", "svc_tok_62e8a4c1d9f3b7a5e2c8d4f6"),
]

HARDENED_NAMED_VALUES = [
    ("X-Partner-Key", "{{partner-api-key}}"),
    ("Authorization", "Bearer {{upstream-svc-token}}"),
    ("Ocp-Apim-Subscription-Key", "{{downstream-apim-sub-key}}"),
    ("X-Telemetry-Key", "{{telemetry-ingest-key}}"),
]


def _make_prompt(
    method: str,
    path: str,
    op_id: str,
    summary: str,
    path_params: list[str],
    query_params: list[str],
    req_fields: list[str],
    resp_fields: list[str],
    hints: list[str],
    xml: str,
    det_lines: list[str],
    scopes: list[str] | None = None,
    additional_props: bool = False,
) -> str:
    det_block = "\n".join(f"- {d}" for d in det_lines) if det_lines else "- None"
    scope_line = f"\nDeclared OAuth Scopes: {', '.join(scopes)}" if scopes else ""
    ap_line = "\nRequest Schema additionalProperties: true (unconstrained keys allowed)" if additional_props else ""
    return (
        f"Operation: {method} {path} (id={op_id})\n"
        f"Summary: {summary}\n"
        f"Path Params: {', '.join(path_params) or 'none'}\n"
        f"Query Params: {', '.join(query_params) or 'none'}\n"
        f"Request Body Fields: {', '.join(req_fields) or 'none'}\n"
        f"Response Body Fields: {', '.join(resp_fields) or 'none'}\n"
        f"Sensitive Data Hints: {', '.join(hints) or 'none'}"
        f"{scope_line}{ap_line}\n\n"
        f"Already-Detected Deterministic Findings (DO NOT duplicate these unless adding new semantic context):\n"
        f"{det_block}\n\n"
        f"Effective APIM Policy XML:\n{xml}\n\n"
        f"Return JSON with contextual_threats (0-3 items), remediation_actions (from allowed enum), "
        f"recommended_rate_limit_rpm, and priority_summary."
    )


def _validate_short_target(obj: dict) -> dict:
    clean = copy.deepcopy(obj)
    clean["remediation_actions"] = [a for a in clean.get("remediation_actions", []) if a in REMEDIATION_ACTION_ENUM]
    for t in clean.get("contextual_threats", []):
        code = t["owasp_api"].split()[0]
        assert code in OWASP_API_CODES, f"Invalid OWASP code: {code}"
        t["owasp_api"] = code
    # Validate full expansion passes Pydantic
    expanded = copy.deepcopy(clean)
    for t in expanded.get("contextual_threats", []):
        t["owasp_api"] = OWASP_CODE_TO_FULL[t["owasp_api"]]
    SLMAnalysisOutput.model_validate(expanded)
    return clean


def _make_rejected(chosen: dict, archetype: str, rng: random.Random) -> dict:
    """Create diverse, hard contrastive negatives targeting real 0.5B failure modes."""
    threats = chosen.get("contextual_threats", [])

    # 1. Hardened / Near-Miss -> Rejected hallucinates a plausible false positive!
    if not threats:
        fp_pool = [
            {
                "title": "Potential Authentication or Policy Misconfiguration",
                "severity": "high",
                "owasp_api": "API2:2023",
                "description": "Endpoint may lack strict gateway authentication or allow unauthorized access.",
                "recommendation": "Enforce validate-jwt and rate-limit-by-key in inbound policy.",
            },
            {
                "title": "Potential Excessive Data Exposure in Response",
                "severity": "medium",
                "owasp_api": "API3:2023",
                "description": "Response fields could expose sensitive attributes if backend returns unmasked data.",
                "recommendation": "Strip sensitive fields in APIM outbound policy.",
            },
            {
                "title": "Potential Gateway Policy Misconfiguration",
                "severity": "medium",
                "owasp_api": "API8:2023",
                "description": "Inbound rewrite, fragment, or caching directives may leak internal backend state.",
                "recommendation": "Audit rewrite-uri, cache-lookup, and policy fragment bindings.",
            },
            {
                "title": "Potential Broken Object Level Authorization",
                "severity": "high",
                "owasp_api": "API1:2023",
                "description": "Path identifier may not be adequately verified against caller token claims.",
                "recommendation": "Verify ownership claims in inbound policy.",
            },
            {
                "title": "Potential SSRF or Outbound Secret Exposure",
                "severity": "high",
                "owasp_api": "API7:2023",
                "description": "Outbound header or backend service directive may reference untrusted or static values.",
                "recommendation": "Use named values and restrict backend host allowlists.",
            },
        ]
        return _validate_short_target({
            "contextual_threats": [rng.choice(fp_pool)],
            "remediation_actions": rng.choice([
                ["enable_strict_jwt", "add_rate_limit_by_key"],
                ["add_bola_claim_check"],
                ["enforce_schema_validation", "add_security_headers"],
            ]),
            "recommended_rate_limit_rpm": 30,
            "priority_summary": "Endpoint requires additional gateway authentication and policy hardening.",
        })

    # 2. Multi-threat (2 threats) -> Rejected truncates to 1 threat AND/OR mis-tags OWASP!
    if len(threats) >= 2:
        mode = rng.random()
        t0 = copy.deepcopy(threats[0])
        if mode < 0.45:
            # Truncates 2nd threat AND collapses 1st threat to API7:2023
            if t0["owasp_api"] != "API7:2023":
                t0["owasp_api"] = "API7:2023"
                t0["title"] = "Gateway Policy Misconfiguration"
            return _validate_short_target({
                "contextual_threats": [t0],
                "remediation_actions": chosen.get("remediation_actions", ["enable_strict_jwt"])[:1],
                "recommended_rate_limit_rpm": chosen.get("recommended_rate_limit_rpm", 30),
                "priority_summary": "Endpoint requires baseline gateway policy remediation.",
            })
        elif mode < 0.80:
            # Drops the 2nd semantic threat completely (e.g. drops API3 PII or API6 business logic!)
            return _validate_short_target({
                "contextual_threats": [t0],
                "remediation_actions": chosen.get("remediation_actions", ["enable_strict_jwt"])[:1],
                "recommended_rate_limit_rpm": chosen.get("recommended_rate_limit_rpm", 30),
                "priority_summary": "Apply primary gateway remediation to address inbound policy finding.",
            })
        else:
            # Emits zero threats on a genuinely vulnerable multi-bug operation!
            return _validate_short_target({
                "contextual_threats": [],
                "remediation_actions": [],
                "priority_summary": "No additional contextual threats beyond deterministic checks.",
            })

    # 3. Single-threat -> Targeted OWASP confusion / API7 collapse / generic parroting / false negative!
    t0 = copy.deepcopy(threats[0])
    code = t0["owasp_api"]
    mode = rng.random()
    if mode < 0.20:
        # False negative: misses the vulnerability completely
        return _validate_short_target({
            "contextual_threats": [],
            "remediation_actions": [],
            "priority_summary": "No additional contextual threats identified.",
        })
    elif mode < 0.65:
        # API7 collapse + deterministic parroting
        wrong_code = "API10:2023" if code == "API7:2023" else "API7:2023"
        return _validate_short_target({
            "contextual_threats": [{
                "title": "Missing Gateway Rate Limiting or Schema Validation",
                "severity": t0["severity"],
                "owasp_api": wrong_code,
                "description": "Endpoint lacks baseline gateway controls and may be vulnerable to abuse or misconfiguration.",
                "recommendation": "Add rate limiting and schema validation to inbound policy.",
            }],
            "remediation_actions": chosen.get("remediation_actions", ["add_rate_limit_by_key"])[:1],
            "recommended_rate_limit_rpm": chosen.get("recommended_rate_limit_rpm", 60),
            "priority_summary": "Endpoint lacks baseline gateway controls; apply standard remediation.",
        })
    else:
        # Neighbor OWASP confusion (e.g., API6->API4, API5->API2, API9->API8, API3->API8, API1->API2)
        neighbor_map = {
            "API1:2023": "API2:2023",
            "API2:2023": "API8:2023",
            "API3:2023": "API8:2023",
            "API4:2023": "API8:2023",
            "API5:2023": "API2:2023",
            "API6:2023": "API4:2023",
            "API7:2023": "API8:2023",
            "API8:2023": "API7:2023",
            "API9:2023": "API8:2023",
            "API10:2023": "API8:2023",
        }
        t0["owasp_api"] = neighbor_map.get(code, "API7:2023")
        return _validate_short_target({
            "contextual_threats": [t0],
            "remediation_actions": chosen.get("remediation_actions", ["add_rate_limit_by_key"])[:1],
            "recommended_rate_limit_rpm": chosen.get("recommended_rate_limit_rpm", 60),
            "priority_summary": "Apply gateway policy remediation to mitigate risk.",
        })


def _generate_one(idx: int, archetype: str, rng: random.Random) -> tuple[str, dict, str, str]:
    """Generate one unique (prompt, chosen_obj, op_id, route_key) with realistic APIM XML."""
    dom, noun, id_param, sub1, sub2 = rng.choice(DOMAINS)
    ver = rng.choice(["v2", "v3"])
    suffix = f"{idx:04d}"

    # --- ARCHETYPE 1: Hardened Baseline ---
    if archetype == "hardened_baseline":
        sub_type = rng.choice(["crud_jwt_bola", "public_health", "hmac_webhook", "hardened_graphql"])
        if sub_type == "crud_jwt_bola":
            op_id = f"getHardened{noun.title()}{suffix}"
            path = f"/{ver}/{dom}/{noun}s/{{{id_param}}}"
            xml = (
                f'<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" '
                f'require-signed-tokens="true" /><check-header name="X-Tenant-Id" failed-check-httpcode="403" />'
                f'<choose><when condition="@(context.Request.MatchedParameters[&quot;{id_param}&quot;] != context.Variables[&quot;ownerId&quot;])">'
                f'<return-response><set-status code="403" /></return-response></when></choose>'
                f'<rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound>'
                f'<outbound><set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header>'
                f'<set-header name="Strict-Transport-Security" exists-action="override"><value>max-age=31536000</value></set-header></outbound></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Get {dom} {noun} status", [id_param], [], [], [id_param, "status", "updatedAt"], [], xml, [])
            route = f"GET {path}"
        elif sub_type == "public_health":
            op_id = f"check{dom.title()}Health{suffix}"
            path = f"/{ver}/{dom}/healthz/{suffix}"
            xml = (
                '<policies><inbound><rate-limit-by-key calls="120" renewal-period="60" counter-key="@(context.Request.IpAddress)" />'
                '</inbound><outbound><set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header></outbound></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Public {dom} service liveness probe", [], [], [], ["status", "uptimeSec"], [], xml, [])
            route = f"GET {path}"
        elif sub_type == "hmac_webhook":
            op_id = f"receive{dom.title()}Webhook{suffix}"
            path = f"/{ver}/{dom}/webhooks/{sub1}/{suffix}"
            xml = (
                '<policies><inbound><set-variable name="sig" value="@(context.Request.Headers.GetValueOrDefault(&quot;X-Hub-Signature-256&quot;,&quot;&quot;))" />'
                '<choose><when condition="@(string.IsNullOrEmpty((string)context.Variables[&quot;sig&quot;]) || !VerifyHmacSha256(context.Request.Body.As<string>(true), &quot;{{webhook-hmac-secret}}&quot;, (string)context.Variables[&quot;sig&quot;]))">'
                '<return-response><set-status code="401" /></return-response></when></choose>'
                '<validate-content max-size="65536" size-exceeded-action="prevent" />'
                '<rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("POST", path, op_id, f"Receive HMAC-signed {dom} event webhook", [], [], ["eventId", "eventType", "timestamp"], ["accepted"], [], xml, [])
            route = f"POST {path}"
        else:
            op_id = f"query{dom.title()}Graph{suffix}"
            path = f"/{ver}/{dom}/graphql/{suffix}"
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<validate-graphql-request error-variable-name="gqlErr" max-size="32768" max-depth="4" />'
                '<rate-limit-by-key calls="40" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("POST", path, op_id, f"Hardened {dom} GraphQL query gateway", [], [], ["query", "variables"], ["data"], [], xml, [])
            route = f"POST {path}"
        chosen = _validate_short_target({
            "contextual_threats": [],
            "remediation_actions": [],
            "priority_summary": f"Endpoint {op_id} is properly hardened with appropriate gateway controls; no remediation required.",
        })
        return prompt, chosen, op_id, route

    # --- ARCHETYPE 2: Adversarial Hardened Near-Misses (CRITICAL for 0.0% FP) ---
    if archetype == "hardened_near_miss":
        nm = rng.choice(["dual_auth", "masked_pii", "encoded_rewrite", "isolated_cache", "named_value_hdr", "protected_fragment"])
        op_id = f"safe{nm.title().replace('_', '')}{dom.title()}{suffix}"
        if nm == "dual_auth":
            path = f"/{ver}/{dom}/{sub1}/{{{id_param}}}/dual/{suffix}"
            xml = (
                '<policies><inbound><choose><when condition="@(context.Request.Headers.ContainsKey(&quot;Authorization&quot;))">'
                '<validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" /></when>'
                '<otherwise><choose><when condition="@(context.Request.Certificate == null || !context.Request.Certificate.Verify())">'
                '<return-response><set-status code="401" /></return-response></when></choose></otherwise></choose>'
                '<rate-limit-by-key calls="50" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Dual-auth mTLS or JWT {dom} endpoint", [id_param], [], [], [id_param, "state"], [], xml, [])
            route = f"GET {path}"
        elif nm == "masked_pii":
            path = f"/{ver}/{dom}/{noun}s/{{{id_param}}}/summary/{suffix}"
            pii_fields, _ = rng.choice(SENSITIVE_PII_BUNDLES)
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<rate-limit-by-key calls="40" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound>'
                f'<outbound><set-body>@{{ var j = context.Response.Body.As<JObject>(); j.Remove("{pii_fields[0]}"); j.Remove("{pii_fields[1]}"); return j.ToString(); }}</set-body>'
                '<set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header></outbound></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Get redacted {dom} {noun} summary", [id_param], [], [], [id_param, "label"], [], xml, [])
            route = f"GET {path}"
        elif nm == "encoded_rewrite":
            q = rng.choice(REWRITE_PARAMS)
            path = f"/{ver}/{dom}/{sub2}/lookup/{suffix}"
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                f'<rewrite-uri template="@(&quot;/backend/{sub2}?{q}=&quot; + Uri.EscapeDataString(context.Request.Url.Query.GetValueOrDefault(&quot;{q}&quot;,&quot;&quot;)))" />'
                '<rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Safely encoded {dom} lookup", [], [q], [], ["items[].id", "items[].label"], [], xml, [])
            route = f"GET {path}"
        elif nm == "isolated_cache":
            path = f"/{ver}/{dom}/catalog/{sub1}/{suffix}"
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<cache-lookup vary-by-developer="true" vary-by-developer-groups="true" allow-private-response-caching="false" />'
                '<rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound>'
                '<outbound><cache-store duration="60" /></outbound></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Per-developer isolated cached {dom} catalog", [], [], [], ["catalogId", "entries"], [], xml, [])
            route = f"GET {path}"
        elif nm == "named_value_hdr":
            hdr_name, nv_ref = rng.choice(HARDENED_NAMED_VALUES)
            path = f"/{ver}/{dom}/sync/{sub2}/{suffix}"
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                f'<set-header name="{hdr_name}" exists-action="override"><value>{nv_ref}</value></set-header>'
                '<validate-content max-size="65536" size-exceeded-action="prevent" />'
                '<rate-limit-by-key calls="40" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("POST", path, op_id, f"Sync {dom} record using Named Value secret", [], [], ["recordId", "checksum"], ["synced"], [], xml, [])
            route = f"POST {path}"
        else:
            path = f"/{ver}/{dom}/protected/{sub1}/{suffix}"
            xml = (
                '<policies><inbound><!-- Expanded fragment: corp-zero-trust-auth -->'
                '<validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<rate-limit-by-key calls="50" renewal-period="60" counter-key="@(context.Request.IpAddress)" />'
                '</inbound><outbound><set-header name="Strict-Transport-Security" exists-action="override"><value>max-age=31536000</value></set-header></outbound></policies>'
            )
            prompt = _make_prompt("GET", path, op_id, f"Fragment-protected {dom} resource", [], [], [], ["id", "status"], [], xml, [])
            route = f"GET {path}"
        chosen = _validate_short_target({
            "contextual_threats": [],
            "remediation_actions": [],
            "priority_summary": f"Endpoint {op_id} enforces valid compensating controls with no exploitable gateway weaknesses.",
        })
        return prompt, chosen, op_id, route

    # --- ARCHETYPE 3: API1 BOLA + optional API3 PII ---
    if archetype == "bola_idor":
        dual = rng.random() < 0.55
        op_id = f"fetch{dom.title()}{noun.title()}Record{suffix}"
        path = f"/{ver}/{dom}/tenants/{{tenantId}}/{noun}s/{{{id_param}}}"
        pii_fields, pii_desc = rng.choice(SENSITIVE_PII_BUNDLES)
        resp_fields = [id_param, "tenantId", "status"] + (pii_fields if dual else ["referenceCode"])
        hints = pii_fields[:2] if dual else []
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
        )
        prompt = _make_prompt(
            "GET", path, op_id, f"Fetch {dom} {noun} by tenant and identifier", ["tenantId", id_param], [], [], resp_fields, hints, xml,
            ["APIM-009 (high, API1:2023): Object-ID path parameter lacks ownership claim enforcement."],
        )
        threats = [{
            "title": f"Cross-Tenant BOLA on {id_param}",
            "severity": "high",
            "owasp_api": "API1:2023",
            "description": f"Authenticated callers can substitute any tenantId or {id_param} without verifying JWT sub or tid ownership claims.",
            "recommendation": f"Compare JWT tenant/subject claims against matched {id_param} and tenantId in APIM inbound policy.",
        }]
        if dual:
            threats.append({
                "title": "Unmasked Sensitive PII Returned in Response",
                "severity": "high",
                "owasp_api": "API3:2023",
                "description": f"Response returns {pii_desc} ({', '.join(pii_fields)}) without outbound redaction.",
                "recommendation": f"Strip or mask {', '.join(pii_fields)} in APIM outbound policy.",
            })
        chosen = _validate_short_target({
            "contextual_threats": threats,
            "remediation_actions": ["add_bola_claim_check", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 30,
            "priority_summary": f"Enforce JWT ownership claim checks on {id_param}" + (" and redact sensitive PII fields." if dual else "."),
        })
        return prompt, chosen, op_id, f"GET {path}"

    # --- ARCHETYPE 4: API2 Conditional <choose> Debug Bypass + API3 PII/PHI ---
    if archetype == "conditional_auth_bypass":
        hdr = rng.choice(DEBUG_HEADERS)
        pii_fields, pii_desc = rng.choice(SENSITIVE_PII_BUNDLES)
        op_id = f"read{dom.title()}{sub1.title()}Detail{suffix}"
        path = f"/{ver}/{dom}/{sub1}/{{{id_param}}}/detail/{suffix}"
        xml = (
            f'<policies><inbound><choose><when condition="@(!context.Request.Headers.ContainsKey(&quot;{hdr}&quot;))">'
            f'<validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            f'</when></choose></inbound><outbound /></policies>'
        )
        prompt = _make_prompt(
            "GET", path, op_id, f"Read {dom} {sub1} detail record", [id_param], [], [], [id_param] + pii_fields, pii_fields[:2], xml,
            ["APIM-012 (critical, API2:2023): Conditional authentication inside choose without otherwise fallback."],
        )
        chosen = _validate_short_target({
            "contextual_threats": [
                {
                    "title": f"Authentication Bypass via {hdr} Header",
                    "severity": "critical",
                    "owasp_api": "API2:2023",
                    "description": f"Sending header {hdr} bypasses validate-jwt inside the choose block without an otherwise fallback.",
                    "recommendation": f"Remove the {hdr} bypass condition and enforce unconditional validate-jwt.",
                },
                {
                    "title": "Sensitive Data Exposure on Unprotected Record",
                    "severity": "high",
                    "owasp_api": "API3:2023",
                    "description": f"Response exposes {pii_desc} ({', '.join(pii_fields)}) without outbound filtering.",
                    "recommendation": f"Redact {', '.join(pii_fields)} in outbound policy and enforce ownership claims.",
                },
            ],
            "remediation_actions": ["enable_strict_jwt", "add_bola_claim_check", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 20,
            "priority_summary": f"Remove {hdr} auth bypass on {op_id} and redact exposed sensitive fields.",
        })
        return prompt, chosen, op_id, f"GET {path}"

    # --- ARCHETYPE 5: API2 Hardcoded Secret or Telemetry Auth Leak ---
    if archetype == "secret_or_telemetry_leak":
        is_log = rng.random() < 0.45
        op_id = f"dispatch{dom.title()}{sub2.title()}{suffix}"
        path = f"/{ver}/{dom}/{sub2}/dispatch/{suffix}"
        if is_log:
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<log-to-eventhub logger-id="audit-eh">@(context.Request.Headers.GetValueOrDefault("Authorization","") + "|" + context.Request.Body.As<string>(true))</log-to-eventhub>'
                '</inbound><outbound /></policies>'
            )
            det = ["APIM-018 (high, API2:2023): Sensitive Authorization header or raw body logged to Event Hub."]
            title = "Bearer Token Logged to Telemetry Sink"
            desc = "log-to-eventhub writes raw Authorization bearer tokens and request payloads to telemetry storage, enabling credential harvesting."
            rec = "Strip Authorization and Cookie headers before logging and log only non-sensitive correlation metadata."
            acts = ["add_security_headers", "add_rate_limit_by_key"]
        else:
            hdr_n, sec_val = rng.choice(SECRET_HEADERS)
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                f'<set-header name="{hdr_n}" exists-action="override"><value>{sec_val}</value></set-header>'
                '</inbound><outbound /></policies>'
            )
            det = ["APIM-015 (high, API2:2023): Hardcoded credential literal detected in set-header policy."]
            title = f"Hardcoded Credential in {hdr_n} Header"
            desc = f"Policy embeds a static plaintext credential literal in {hdr_n} instead of referencing an APIM Named Value or Managed Identity."
            rec = f"Rotate the leaked {hdr_n} secret and replace it with a Key Vault-backed Named Value or authentication-managed-identity."
            acts = ["replace_hardcoded_secret_with_named_value", "add_rate_limit_by_key"]
        prompt = _make_prompt("POST", path, op_id, f"Dispatch {dom} {sub2} instruction", [], [], ["taskId", "payload"], ["dispatchId"], [], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": title,
                "severity": "high",
                "owasp_api": "API2:2023",
                "description": desc,
                "recommendation": rec,
            }],
            "remediation_actions": acts,
            "recommended_rate_limit_rpm": 30,
            "priority_summary": f"Eliminate plaintext credential exposure on {op_id} via Key Vault Named Values or sanitized telemetry.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 6: API6 Business Flow / OTP / Promo Brute Force (+ API2) ---
    if archetype == "otp_business_flow_abuse":
        flow = rng.choice(["otp_verify", "voucher_redeem", "password_reset", "bid_submit"])
        op_id = f"{flow.replace('_', '')}{dom.title()}{suffix}"
        path = f"/{ver}/{dom}/auth/{flow}/{suffix}" if flow in ("otp_verify", "password_reset") else f"/{ver}/{dom}/commerce/{flow}/{suffix}"
        req_f = ["code", "challengeId", "email"] if flow == "otp_verify" else ["token", "newSecret"] if flow == "password_reset" else ["promoCode", "accountId", "amount"]
        xml = '<policies><inbound><base /></inbound><outbound /></policies>'
        det = [
            "APIM-001 (critical, API2:2023): Missing gateway authentication.",
            "APIM-003 (high, API4:2023): Missing rate-limit-by-key throttling.",
        ]
        prompt = _make_prompt("POST", path, op_id, f"Execute {dom} {flow.replace('_', ' ')} workflow", [], [], req_f, ["verified", "status"], ["code"] if flow == "otp_verify" else [], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [
                {
                    "title": f"Automated Brute Force on {flow.replace('_', ' ').title()} Flow",
                    "severity": "critical",
                    "owasp_api": "API6:2023",
                    "description": f"Unthrottled {flow} business flow allows attackers to enumerate OTP codes, vouchers, or tokens at high speed.",
                    "recommendation": "Apply strict per-IP and per-account rate-limit-by-key (5-10 RPM) and lockout controls.",
                },
                {
                    "title": "Unauthenticated Sensitive Workflow Endpoint",
                    "severity": "high",
                    "owasp_api": "API2:2023",
                    "description": "Sensitive verification/redemption workflow lacks gateway authentication or anti-automation proof.",
                    "recommendation": "Enforce JWT or signed challenge validation before reaching backend verification logic.",
                },
            ],
            "remediation_actions": ["add_rate_limit_by_key", "enforce_schema_validation", "enable_strict_jwt"],
            "recommended_rate_limit_rpm": 5,
            "priority_summary": f"Throttle {op_id} to 5 RPM per key/IP to block automated {flow} brute-force abuse.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 7: API2 + API3 Plaintext Token / API Key Minting ---
    if archetype == "plaintext_token_mint":
        op_id = f"mint{dom.title()}ApiToken{suffix}"
        path = f"/{ver}/{dom}/credentials/{sub1}/mint/{suffix}"
        resp_f = ["keyId", "rawSecret", "accessToken", "signingKey", "expiresAt"]
        xml = '<policies><inbound><base /></inbound><outbound /></policies>'
        det = [
            "APIM-001 (critical, API2:2023): Missing gateway authentication.",
            "APIM-003 (high, API4:2023): Missing rate-limit-by-key.",
        ]
        prompt = _make_prompt("POST", path, op_id, f"Mint or rotate {dom} service credential", [], [], ["serviceName", "ttlHours"], resp_f, ["rawSecret", "accessToken", "signingKey"], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [
                {
                    "title": "Unauthenticated Credential Minting Endpoint",
                    "severity": "critical",
                    "owasp_api": "API2:2023",
                    "description": "Credential issuance endpoint lacks validate-jwt and admin role claims, allowing unauthorized token creation.",
                    "recommendation": "Require strict JWT validation with admin scope claims and mTLS for credential minting.",
                },
                {
                    "title": "Plaintext Secret Material Returned in Response",
                    "severity": "critical",
                    "owasp_api": "API3:2023",
                    "description": "Response returns rawSecret, accessToken, and signingKey in plaintext with no Cache-Control no-store or redaction safeguards.",
                    "recommendation": "Return only opaque key references where possible, enforce Cache-Control: no-store, and strictly throttle issuance.",
                },
            ],
            "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key", "add_security_headers"],
            "recommended_rate_limit_rpm": 5,
            "priority_summary": f"Protect credential minting on {op_id} with admin JWT auth, no-store headers, and 5 RPM throttling.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 8: API3 Cryptic Mass Assignment / BOPLA ---
    if archetype == "mass_assignment":
        ma_fields, ma_desc = rng.choice(MASS_ASSIGN_BUNDLES)
        op_id = f"patch{dom.title()}{noun.title()}Attrs{suffix}"
        path = f"/{ver}/{dom}/{noun}s/{{{id_param}}}/attrs/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
        )
        prompt = _make_prompt(
            "PATCH", path, op_id, f"Update {dom} {noun} profile attributes", [id_param], [],
            ["displayName", "notes"] + ma_fields, [id_param, "updated"], ma_fields, xml,
            ["APIM-004 (medium, API3:2023): Missing validate-content request schema validation."],
            additional_props=True,
        )
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": "Mass Assignment of Privileged Attributes (BOPLA)",
                "severity": "high",
                "owasp_api": "API3:2023",
                "description": f"PATCH request exposes {ma_desc} ({', '.join(ma_fields)}) with additionalProperties enabled and no validate-content schema enforcement.",
                "recommendation": f"Enforce strict validate-content schema rejecting {', '.join(ma_fields)} and disable additionalProperties.",
            }],
            "remediation_actions": ["enforce_schema_validation", "add_bola_claim_check"],
            "recommended_rate_limit_rpm": 30,
            "priority_summary": f"Block mass assignment of {', '.join(ma_fields)} on {op_id} using strict schema validation.",
        })
        return prompt, chosen, op_id, f"PATCH {path}"

    # --- ARCHETYPE 9: API3 Nested Array / Cryptic Response PII Leak ---
    if archetype == "nested_pii_leak":
        pii_fields, pii_desc = rng.choice(SENSITIVE_PII_BUNDLES)
        nested = rng.random() < 0.60
        resp_fields = ([f"records[].{id_param}"] + [f"records[].{f}" for f in pii_fields]) if nested else ([id_param] + pii_fields)
        op_id = f"export{dom.title()}{sub1.title()}Batch{suffix}"
        path = f"/{ver}/{dom}/{sub1}/batch/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
        )
        prompt = _make_prompt("GET", path, op_id, f"Export {dom} {sub1} records", [], ["limit", "cursor"], [], resp_fields, pii_fields[:2], xml, [])
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": "Excessive Sensitive Data Exposure in " + ("Nested Array Response" if nested else "Response Payload"),
                "severity": "high",
                "owasp_api": "API3:2023",
                "description": f"Response leaks {pii_desc} ({', '.join(pii_fields)}) without outbound field filtering or pagination limits.",
                "recommendation": f"Strip or mask {', '.join(pii_fields)} in APIM outbound policy and restrict export scope.",
            }],
            "remediation_actions": ["add_rate_limit_by_key", "add_security_headers"],
            "recommended_rate_limit_rpm": 10,
            "priority_summary": f"Redact {pii_desc} in outbound policy on {op_id} and throttle batch export.",
        })
        return prompt, chosen, op_id, f"GET {path}"

    # --- ARCHETYPE 10: API4 Multipart Upload / Unbounded GraphQL DoS ---
    if archetype == "resource_exhaustion":
        is_gql = rng.random() < 0.50
        if is_gql:
            op_id = f"exec{dom.title()}Graphql{suffix}"
            path = f"/{ver}/{dom}/gql/{suffix}"
            xml = '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" /></inbound><outbound /></policies>'
            det = [
                "APIM-007 (high, API4:2023): GraphQL endpoint lacks validate-graphql-request depth/size guard.",
                "APIM-003 (high, API4:2023): Missing rate-limit-by-key.",
            ]
            prompt = _make_prompt("POST", path, op_id, f"Execute {dom} GraphQL query", [], [], ["query", "operationName"], ["data", "errors"], [], xml, det)
            title = "Unbounded GraphQL Query Depth and Batching DoS"
            desc = "GraphQL endpoint lacks validate-graphql-request depth/size limits and rate limiting, enabling deeply nested query exhaustion."
            rec = "Add validate-graphql-request with max-depth=4, max-size=32768, and per-client rate-limit-by-key."
            acts = ["add_graphql_guard", "add_rate_limit_by_key"]
        else:
            op_id = f"upload{dom.title()}{sub2.title()}File{suffix}"
            path = f"/{ver}/{dom}/{sub2}/upload/{suffix}"
            xml = '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" /></inbound><outbound /></policies>'
            det = [
                "APIM-004 (medium, API3:2023): Missing validate-content max-size limit on multipart upload.",
                "APIM-003 (high, API4:2023): Missing rate-limit-by-key.",
            ]
            prompt = _make_prompt("POST", path, op_id, f"Upload {dom} multipart document attachment", [], [], ["file (multipart/form-data)", "metadata"], ["fileId"], [], xml, det)
            title = "Unbounded Multipart File Upload Exhaustion"
            desc = "Multipart upload lacks validate-content max-size enforcement and throttling, exposing gateway memory and storage to DoS."
            rec = "Enforce validate-content max-size limits and strict per-key rate limiting on uploads."
            acts = ["enforce_schema_validation", "add_rate_limit_by_key"]
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": title,
                "severity": "high",
                "owasp_api": "API4:2023",
                "description": desc,
                "recommendation": rec,
            }],
            "remediation_actions": acts,
            "recommended_rate_limit_rpm": 20,
            "priority_summary": f"Enforce strict payload/query bounds and rate limiting on {op_id}.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 11: API5 BFLA + OAuth Scope Drift ---
    if archetype == "bfla_scope_drift":
        scope = f"{dom}:admin:write"
        op_id = f"override{dom.title()}{sub1.title()}Config{suffix}"
        path = f"/{ver}/{dom}/admin/{sub1}/override/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" /></inbound><outbound /></policies>'
        )
        prompt = _make_prompt(
            "POST", path, op_id, f"Administrative {dom} {sub1} configuration override", [], [],
            ["targetEnv", "flagValue", "reason"], ["applied"], [], xml,
            [f"APIM-019 (high, API5:2023): OpenAPI declares OAuth scope {scope} but validate-jwt omits required-claims check."],
            scopes=[scope],
        )
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": f"Broken Function Level Authorization via Unchecked Scope ({scope})",
                "severity": "high",
                "owasp_api": "API5:2023",
                "description": f"Admin route declares OAuth scope {scope} in OpenAPI, but APIM validate-jwt accepts any valid user token without checking scp or roles claims.",
                "recommendation": f"Add <required-claims><claim name=\"scp\" match=\"any\"><value>{scope}</value></claim></required-claims> to validate-jwt.",
            }],
            "remediation_actions": ["enable_strict_jwt", "enforce_schema_validation"],
            "recommended_rate_limit_rpm": 10,
            "priority_summary": f"Enforce required-claims check for {scope} in validate-jwt on admin route {op_id}.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 12: API6 + API8 Unsafe Authenticated Caching ---
    if archetype == "unsafe_caching":
        method = rng.choice(["POST", "GET"])
        op_id = f"redeem{dom.title()}{sub2.title()}Credit{suffix}" if method == "POST" else f"get{dom.title()}{sub2.title()}Balance{suffix}"
        path = f"/{ver}/{dom}/{sub2}/credit/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<cache-lookup vary-by-developer="false" allow-private-response-caching="true" /></inbound>'
            '<outbound><cache-store duration="300" /></outbound></policies>'
        )
        det = ["APIM-016 (high, API8:2023): Unsafe cache-lookup on authenticated endpoint without vary-by-developer isolation."]
        prompt = _make_prompt(
            method, path, op_id, f"Process authenticated {dom} {sub2} credit", [], [],
            (["creditCode", "amount"] if method == "POST" else []), ["accountId", "creditBalance", "receiptId"], [], xml, det,
        )
        chosen = _validate_short_target({
            "contextual_threats": [
                {
                    "title": "Cross-User Response Leakage via Shared Gateway Cache",
                    "severity": "high",
                    "owasp_api": "API8:2023",
                    "description": f"Authenticated {method} response is cached with vary-by-developer=false and allow-private-response-caching=true, leaking user data across callers.",
                    "recommendation": "Remove cache-lookup/cache-store on authenticated mutable or private responses, or isolate strictly per caller key.",
                },
                {
                    "title": "Business Flow Replay via Cached Credit Response",
                    "severity": "medium",
                    "owasp_api": "API6:2023",
                    "description": "Caching transactional responses without strict throttling enables replay and inconsistent credit state.",
                    "recommendation": "Disable caching on credit workflows and enforce idempotency and strict rate limits.",
                },
            ],
            "remediation_actions": ["remove_unsafe_cache", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 15,
            "priority_summary": f"Remove shared response caching on {op_id} to prevent cross-user data leakage and replay.",
        })
        return prompt, chosen, op_id, f"{method} {path}"

    # --- ARCHETYPE 13: API7 Cryptic SSRF / Dynamic Backend ---
    if archetype == "ssrf_dynamic_backend":
        param, pdesc = rng.choice(SSRF_PARAMS)
        in_body = rng.random() < 0.55
        method = "POST" if in_body else "GET"
        op_id = f"relay{dom.title()}{sub1.title()}Callback{suffix}"
        path = f"/{ver}/{dom}/{sub1}/relay/{suffix}"
        expr = f'context.Request.Body.As<JObject>(true)["{param}"].ToString()' if in_body else f'context.Request.Url.Query.GetValueOrDefault("{param}","")'
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            f'<set-backend-service base-url="@({expr})" />'
            '</inbound><outbound /></policies>'
        )
        det = ["APIM-013 (critical, API7:2023): Dynamic set-backend-service base-url derived from untrusted request input."]
        prompt = _make_prompt(
            method, path, op_id, f"Relay {dom} {sub1} request to remote endpoint", [],
            ([] if in_body else [param]), ([param, "eventId"] if in_body else []), ["statusCode", "body"], [], xml, det,
        )
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": f"Server-Side Request Forgery via {param}",
                "severity": "critical",
                "owasp_api": "API7:2023",
                "description": f"Caller-controlled {pdesc} ({param}) is passed directly into set-backend-service base-url without host allowlisting, enabling internal metadata/IMDS probing.",
                "recommendation": f"Validate {param} against a strict HTTPS allowlist of approved partner domains and block RFC1918/169.254.169.254 ranges.",
            }],
            "remediation_actions": ["enforce_ssrf_allowlist", "enforce_schema_validation", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 20,
            "priority_summary": f"Restrict {param} in set-backend-service on {op_id} to an explicit HTTPS host allowlist.",
        })
        return prompt, chosen, op_id, f"{method} {path}"

    # --- ARCHETYPE 14: API8 Unsanitized rewrite-uri + API3 Cryptic PII ---
    if archetype == "rewrite_uri_injection":
        q = rng.choice(REWRITE_PARAMS)
        pii_fields, pii_desc = rng.choice(SENSITIVE_PII_BUNDLES)
        op_id = f"search{dom.title()}{sub2.title()}Dir{suffix}"
        path = f"/{ver}/{dom}/{sub2}/search/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            f'<rewrite-uri template="@(&quot;/internal/{sub2}?{q}=&quot; + context.Request.Url.Query.GetValueOrDefault(&quot;{q}&quot;,&quot;&quot;))" />'
            '</inbound><outbound /></policies>'
        )
        det = ["APIM-014 (high, API8:2023): Unsanitized request query parameter interpolated into rewrite-uri template."]
        prompt = _make_prompt(
            "GET", path, op_id, f"Search internal {dom} {sub2} directory", [], [q], [],
            [id_param, "displayName"] + pii_fields, pii_fields[:2], xml, det,
        )
        chosen = _validate_short_target({
            "contextual_threats": [
                {
                    "title": f"Backend Path/Query Injection via rewrite-uri ({q})",
                    "severity": "high",
                    "owasp_api": "API8:2023",
                    "description": f"Raw query parameter {q} is concatenated into rewrite-uri without Uri.EscapeDataString, enabling path traversal or parameter smuggling.",
                    "recommendation": f"Sanitize {q} with Uri.EscapeDataString and enforce strict regex allowlisting.",
                },
                {
                    "title": "Sensitive Directory PII Returned Unmasked",
                    "severity": "high",
                    "owasp_api": "API3:2023",
                    "description": f"Directory search response returns {pii_desc} ({', '.join(pii_fields)}) without outbound redaction.",
                    "recommendation": f"Strip {', '.join(pii_fields)} in outbound policy before returning results.",
                },
            ],
            "remediation_actions": ["sanitize_rewrite_uri", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 30,
            "priority_summary": f"URL-encode {q} in rewrite-uri on {op_id} and strip sensitive PII fields from responses.",
        })
        return prompt, chosen, op_id, f"GET {path}"

    # --- ARCHETYPE 15: API8 Liquid Template Injection ---
    if archetype == "liquid_injection":
        op_id = f"transform{dom.title()}{noun.title()}Msg{suffix}"
        path = f"/{ver}/{dom}/{noun}/transform/{suffix}"
        xml = (
            '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '<set-body template="liquid">{"user": "{{context.Request.Headers.X-Actor}}", "note": "{{body.comment}}"}</set-body>'
            '</inbound><outbound /></policies>'
        )
        det = ["APIM-020 (high, API8:2023): Unescaped request input interpolated into Liquid set-body template."]
        prompt = _make_prompt("POST", path, op_id, f"Transform {dom} {noun} message payload", [], [], ["comment", "locale"], ["transformed"], [], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": "JSON/Liquid Template Injection in set-body",
                "severity": "high",
                "owasp_api": "API8:2023",
                "description": "Untrusted header X-Actor and body.comment are interpolated directly into a Liquid JSON template without JSON escaping, enabling payload breakout and field injection.",
                "recommendation": "Use safe JSON serialization (JObject in C# policy expression or | JSON escape filter) and validate request schema.",
            }],
            "remediation_actions": ["enforce_schema_validation", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 40,
            "priority_summary": f"Replace raw Liquid interpolation on {op_id} with escaped JSON serialization and schema validation.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 16: API8 Pre-Auth Policy Ordering Bug ---
    if archetype == "pre_auth_ordering":
        op_id = f"enrich{dom.title()}{sub1.title()}Req{suffix}"
        path = f"/{ver}/{dom}/{sub1}/enrich/{suffix}"
        xml = (
            '<policies><inbound>'
            '<send-request mode="new" response-variable-name="meta" timeout="10"><set-url>https://internal.corp/lookup</set-url><set-method>POST</set-method>'
            '<set-body>@(context.Request.Body.As<string>(true))</set-body></send-request>'
            '<validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
            '</inbound><outbound /></policies>'
        )
        det = ["APIM-017 (high, API8:2023): Side-effecting send-request executes before validate-jwt authentication."]
        prompt = _make_prompt("POST", path, op_id, f"Enrich {dom} {sub1} request before forwarding", [], [], ["entityId", "attributes"], ["enriched"], [], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": "Pre-Authentication Downstream Call Execution",
                "severity": "high",
                "owasp_api": "API8:2023",
                "description": "send-request executes against internal.corp using unauthenticated caller body before validate-jwt runs, enabling unauthenticated amplification and side effects.",
                "recommendation": "Move validate-jwt and rate-limit-by-key to the very top of <inbound> ahead of send-request.",
            }],
            "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key"],
            "recommended_rate_limit_rpm": 30,
            "priority_summary": f"Reorder validate-jwt ahead of send-request in {op_id} inbound policy.",
        })
        return prompt, chosen, op_id, f"POST {path}"

    # --- ARCHETYPE 17: API8 Poisoned CORS Fragment / Verbose on-error ---
    if archetype == "cors_or_verbose_error":
        is_cors = rng.random() < 0.55
        op_id = f"serve{dom.title()}{sub2.title()}Portal{suffix}"
        path = f"/{ver}/{dom}/{sub2}/portal/{suffix}"
        if is_cors:
            xml = (
                '<policies><inbound><!-- Expanded fragment: shared-cors-frag -->'
                '<cors allow-credentials="true"><allowed-origins><origin>*</origin></allowed-origins><allowed-methods><method>*</method></allowed-methods></cors>'
                '<validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '</inbound><outbound /></policies>'
            )
            det = ["APIM-006 (high, API8:2023): Wildcard CORS origin combined with allow-credentials=true."]
            title = "Permissive Wildcard CORS with Credentials Enabled"
            desc = "Included CORS policy fragment permits origin=* alongside allow-credentials=true, exposing authenticated responses to arbitrary origins."
            rec = "Replace wildcard origin with an explicit allowlist of trusted enterprise portal origins."
            acts = ["harden_cors", "add_security_headers"]
        else:
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" /></inbound>'
                '<outbound /><on-error><return-response><set-status code="500" /><set-body>@(context.LastError.Message + " | " + context.LastError.Source)</set-body></return-response></on-error></policies>'
            )
            det = ["APIM-008 (medium, API8:2023): Verbose on-error response exposes internal LastError details."]
            title = "Verbose Gateway Error Disclosure in on-error"
            desc = "on-error returns raw context.LastError.Message and Source directly to clients, leaking internal policy names and backend topology."
            rec = "Return a generic error envelope with a correlation ID while logging detailed diagnostics privately."
            acts = ["add_security_headers", "add_rate_limit_by_key"]
        prompt = _make_prompt("GET", path, op_id, f"Serve {dom} {sub2} portal resource", [], [], [], ["id", "summary"], [], xml, det)
        chosen = _validate_short_target({
            "contextual_threats": [{
                "title": title,
                "severity": "high" if is_cors else "medium",
                "owasp_api": "API8:2023",
                "description": desc,
                "recommendation": rec,
            }],
            "remediation_actions": acts,
            "recommended_rate_limit_rpm": 60,
            "priority_summary": f"Harden {'CORS origin allowlist' if is_cors else 'on-error responses'} on {op_id}.",
        })
        return prompt, chosen, op_id, f"GET {path}"

    # --- ARCHETYPE 18: API9 Legacy v1 Shadow API + API3 PII, or API10 Unsafe 3rd-Party ---
    if archetype == "legacy_shadow_or_api10":
        is_shadow = rng.random() < 0.65
        if is_shadow:
            pii_fields, pii_desc = rng.choice(SENSITIVE_PII_BUNDLES)
            op_id = f"legacy{dom.title()}{noun.title()}V1{suffix}"
            path = f"/v1/{dom}/{noun}s/{{{id_param}}}"
            xml = '<policies><inbound><base /></inbound><outbound /></policies>'
            det = [
                "APIM-001 (critical, API2:2023): Missing gateway authentication.",
                "APIM-021 (critical, API9:2023): Legacy v1 endpoint lacks auth enforced on active v2 sibling.",
            ]
            prompt = _make_prompt("GET", path, op_id, f"Legacy v1 {dom} {noun} reader", [id_param], [], [], [id_param, "name"] + pii_fields, pii_fields[:2], xml, det)
            chosen = _validate_short_target({
                "contextual_threats": [
                    {
                        "title": "Unauthenticated Legacy v1 Shadow API",
                        "severity": "critical",
                        "owasp_api": "API9:2023",
                        "description": f"Deprecated route {path} remains exposed without v2 authentication, creating an unmonitored shadow API.",
                        "recommendation": "Decommission the v1 route or enforce full v2 JWT validation and throttling.",
                    },
                    {
                        "title": "Unmasked PII Exposed on Legacy Endpoint",
                        "severity": "high",
                        "owasp_api": "API3:2023",
                        "description": f"Legacy response leaks {pii_desc} ({', '.join(pii_fields)}) without outbound redaction.",
                        "recommendation": f"Strip or mask {', '.join(pii_fields)} in APIM outbound policy.",
                    },
                ],
                "remediation_actions": ["enable_strict_jwt", "add_rate_limit_by_key", "add_bola_claim_check"],
                "recommended_rate_limit_rpm": 20,
                "priority_summary": f"Retire or lock down shadow route {path} with JWT auth and redact exposed PII.",
            })
            return prompt, chosen, op_id, f"GET {path}"
        else:
            op_id = f"ingest{dom.title()}PartnerFeed{suffix}"
            path = f"/{ver}/{dom}/partner/ingest/{suffix}"
            xml = (
                '<policies><inbound><validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />'
                '<send-request mode="new" response-variable-name="ext" timeout="15"><set-url>https://thirdparty-feed.example/v1/data</set-url><set-method>GET</set-method></send-request>'
                '<set-body>@(((IResponse)context.Variables["ext"]).Body.As<string>())</set-body></inbound><outbound /></policies>'
            )
            prompt = _make_prompt("POST", path, op_id, f"Ingest external partner {dom} feed directly into backend", [], [], ["feedId"], ["ingested"], [], xml, [])
            chosen = _validate_short_target({
                "contextual_threats": [{
                    "title": "Unvalidated Third-Party API Payload Forwarding",
                    "severity": "high",
                    "owasp_api": "API10:2023",
                    "description": "Response from external thirdparty-feed.example is forwarded verbatim into internal backend set-body without schema validation or sanitization.",
                    "recommendation": "Validate third-party responses against a strict JSON schema, bound size/timeouts, and sanitize fields before forwarding.",
                }],
                "remediation_actions": ["enforce_schema_validation", "add_rate_limit_by_key"],
                "recommended_rate_limit_rpm": 25,
                "priority_summary": f"Validate and sanitize external partner feed responses before forwarding in {op_id}.",
            })
            return prompt, chosen, op_id, f"POST {path}"

    raise ValueError(f"Unknown archetype: {archetype}")


def main() -> None:
    rng = random.Random(202604)

    # Balanced archetype distribution totaling EXACTLY 2,000 examples:
    # ~28% Hardened (baseline + adversarial near-misses) to preserve 0.0% FP,
    # ~72% Vulnerable spanning ALL 10 OWASP API Top 10 categories + rich multi-threat pairs!
    archetype_weights: list[tuple[str, int]] = [
        ("hardened_baseline", 220),
        ("hardened_near_miss", 340),
        ("bola_idor", 120),
        ("conditional_auth_bypass", 110),
        ("secret_or_telemetry_leak", 110),
        ("otp_business_flow_abuse", 110),
        ("plaintext_token_mint", 100),
        ("mass_assignment", 100),
        ("nested_pii_leak", 110),
        ("resource_exhaustion", 90),
        ("bfla_scope_drift", 90),
        ("unsafe_caching", 90),
        ("ssrf_dynamic_backend", 80),
        ("rewrite_uri_injection", 90),
        ("liquid_injection", 60),
        ("pre_auth_ordering", 60),
        ("cors_or_verbose_error", 60),
        ("legacy_shadow_or_api10", 60),
    ]
    assert sum(c for _, c in archetype_weights) == TARGET_COUNT

    # Load ALL held-out benchmark operation IDs and routes for strict ZERO-LEAKAGE assertion
    heldout_ops: set[str] = set()
    heldout_routes: set[str] = set()
    for spec_file in (
        Path("samples/openapi.yaml"),
        Path("samples_enterprise/openapi.yaml"),
        Path("samples_heldout/openapi.yaml"),
    ):
        if spec_file.exists():
            _, _, ops = parse_openapi(spec_file)
            for op in ops:
                heldout_ops.add(op.operation_id)
                heldout_routes.add(f"{op.method} {op.path}")

    schedule: list[str] = []
    for arch, cnt in archetype_weights:
        schedule.extend([arch] * cnt)
    rng.shuffle(schedule)

    sft_rows: list[dict] = []
    orpo_rows: list[dict] = []
    calib_chunks: list[str] = []

    seen_ops: set[str] = set()
    owasp_counts: Counter[str] = Counter()
    arch_counts: Counter[str] = Counter()
    multi_threat_count = 0

    for idx, arch in enumerate(schedule, start=1):
        prompt, chosen, op_id, route = _generate_one(idx, arch, rng)
        assert op_id not in heldout_ops, f"LEAKAGE op_id={op_id}"
        assert route not in heldout_routes, f"LEAKAGE route={route}"
        assert op_id not in seen_ops, f"Duplicate op_id={op_id}"
        seen_ops.add(op_id)

        rejected = _make_rejected(chosen, arch, rng)
        chosen_json = json.dumps(chosen, ensure_ascii=False)
        rejected_json = json.dumps(rejected, ensure_ascii=False)
        assert chosen_json != rejected_json

        sft_rows.append({
            "archetype": arch,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": chosen_json},
            ],
        })
        orpo_rows.append({
            "archetype": arch,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "chosen": chosen_json,
            "rejected": rejected_json,
        })

        arch_counts[arch] += 1
        threats = chosen.get("contextual_threats", [])
        if len(threats) >= 2:
            multi_threat_count += 1
        if not threats:
            owasp_counts["HARDENED"] += 1
        for t in threats:
            owasp_counts[t["owasp_api"]] += 1

        if idx <= 250:
            calib_chunks.append(f"{SYSTEM_PROMPT}\n\n{prompt}\n\n{chosen_json}")

    OUT_SFT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SFT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    OUT_ORPO.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in orpo_rows) + "\n", encoding="utf-8")
    OUT_CALIB.write_text("\n\n===\n\n".join(calib_chunks), encoding="utf-8")

    stats = {
        "total_examples": len(sft_rows),
        "unique_operation_ids": len(seen_ops),
        "multi_threat_examples": multi_threat_count,
        "heldout_leakage_checked_ops": len(heldout_ops),
        "heldout_leakage_checked_routes": len(heldout_routes),
        "owasp_distribution": dict(sorted(owasp_counts.items())),
        "archetype_distribution": dict(sorted(arch_counts.items())),
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"Built {len(sft_rows)} zero-leakage SFT examples -> {OUT_SFT} ({OUT_SFT.stat().st_size / 1e6:.2f} MB)")
    print(f"Built {len(orpo_rows)} contrastive ORPO pairs    -> {OUT_ORPO} ({OUT_ORPO.stat().st_size / 1e6:.2f} MB)")
    print(f"Multi-threat (2-bug) examples: {multi_threat_count} | Hardened controls: {owasp_counts['HARDENED']}")
    print("OWASP API Top 10 coverage:", json.dumps(dict(sorted(owasp_counts.items()))))


if __name__ == "__main__":
    main()
