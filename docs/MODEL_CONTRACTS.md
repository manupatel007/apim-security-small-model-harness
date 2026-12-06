# Model Input & Output Contracts (`apim-slm-auditor`)

This document specifies the **exact prompt format, decoding parameters, GBNF JSON output schemas, enum lookup tables, and concrete input → output examples** for every published `0.5B` model in the platform.

All models are served locally over an OpenAI-compatible `llama-server` endpoint (`/v1/chat/completions`) using strict **`response_format.type = "json_schema"`** (GBNF grammar-constrained decoding) with **`temperature = 0.0`** and **`repeat_penalty = 1.1`**.

---

## Published Models Overview

| Model Repo (Hugging Face) | Role | Modes / Tasks | Recommended Role |
|---|---|---|---|
| [`vishwasp007/apim-auditor-0.5b-v5-orpo2k`](https://huggingface.co/vishwasp007/apim-auditor-0.5b-v5-orpo2k) | **Adapter A** — CI Policy Security Auditor | Static Threat Modeling & Remediation Action Selection | **Production CI Winner** (`94.1%` sem recall, `0.0%` hardened FP) |
| [`vishwasp007/apim-planner-triage-0.5b-v3-orpo-full`](https://huggingface.co/vishwasp007/apim-planner-triage-0.5b-v3-orpo-full) | **Adapter B** — Nightly Threat Planner & Triage | `[TASK:PLAN]` + `[TASK:TRIAGE]` | **Production Nightly Winner** (`86.7%` triage, `73.8%` STRIDE, `21` blindspots) |
| [`vishwasp007/apim-planner-triage-0.5b-v2-orpo`](https://huggingface.co/vishwasp007/apim-planner-triage-0.5b-v2-orpo) | **Adapter B (v2)** — High-Specificity Triage | `[TASK:PLAN]` + `[TASK:TRIAGE]` | Alternate high-specificity (`90%` hardened spec, `80.0%` triage) |
| [`vishwasp007/apim-auditor-0.5b-v6-orpo2k-full`](https://huggingface.co/vishwasp007/apim-auditor-0.5b-v6-orpo2k-full) | **Adapter A (v6)** — Max-Recall Auditor | Static Threat Modeling & Remediation Action Selection | Research / max-recall (`95.2%`/`100%` OWASP, higher FP) |

---

# 1. Adapter A — CI Policy Security Auditor (`v5-orpo2k` / `v6-orpo2k-full`)

**Source of truth:** `src/apim_auditor/slm.py` (`SYSTEM_PROMPT`, `build_compact_prompt`, `_build_output_schema`) and `src/apim_auditor/remediator.py` (`REMEDIATION_ACTION_ENUM`).

### 1.1 Recommended Inference Parameters
- **Context window (`-c`):** `4096`
- **Decoding:** `temperature: 0.0`, `repeat_penalty: 1.1`, `max_tokens: 512`
- **Constrained decoding:** `response_format: { "type": "json_schema", "json_schema": { "name": "apim_security_audit", "strict": true, "schema": <SCHEMA> } }`

### 1.2 Exact System Prompt
```text
You are a defensive Azure API Management (APIM) security architect performing static API threat modeling.

STRICT RULES:
1. Only cite routes, fields, headers, parameters, and XML elements that ACTUALLY APPEAR in the OPERATION block below. Never invent fields or mention a request body when REQUEST_FIELDS is "none".
2. Focus on domain-specific, semantic, and business-logic threats:
   - Sensitive personal, medical, HR, financial, or secret fields returned in RESPONSE_FIELDS without masking/filtering -> API3:2023.
   - Privileged or internal control flags accepted in REQUEST_FIELDS enabling mass assignment -> API3:2023.
   - Missing object-level or tenant-level authorization on PATH_PARAMS or QUERY_PARAMS -> API1:2023 or API5:2023.
   - Request-controlled external routing, credential leakage, or conditional auth bypasses present in EFFECTIVE_APIM_POLICY_XML -> API7:2023 or API2:2023.
   - High-impact business flow abuse (brute-force, scraping, unauthorized mutations) -> API6:2023 or API4:2023.
3. Choose the exact OWASP category matching the threat (do NOT default to API10:2023 unless consuming a third-party API unsafely).
4. Pick a realistic recommended_rate_limit_rpm (10-30 for financial/admin/mutating operations, 60-120 for read operations).
5. If CONFIRMED_GATEWAY_GAPS is "none" AND careful inspection of XML/fields finds NO hidden security flaws, return contextual_threats: [] and remediation_actions: [].
6. Return ONLY valid JSON matching the schema.
```

### 1.3 User Prompt Shape
`build_compact_prompt()` slices one OpenAPI operation + its flattened effective APIM XML (after `<base />` and `<include-fragment>` expansion) + deterministic AST findings (`APIM-001..021`):

```text
OPERATION: <METHOD> <PATH> (id=<operationId>)
SUMMARY: <summary or N/A>
PATH_PARAMS: <csv or none> | QUERY_PARAMS: <csv or none>
REQUEST_FIELDS: <up to 15 csv or none>
RESPONSE_FIELDS: <up to 15 csv or none>
SENSITIVE_HINTS: <up to 10 csv or none>
OPENAPI_FLAGS: <optional: additionalProperties=true | declared_oauth_scopes=... | content_type=multipart/form-data>

EFFECTIVE_APIM_POLICY_XML:
<policies>...</policies>

CONFIRMED_GATEWAY_GAPS:
- [<SEVERITY>] <deterministic rule title>   # OR: "none (passed baseline deterministic checks)."

TASK:
<mode-routed instruction>
```

### 1.4 Output JSON Schema (`_build_output_schema`)
Two variants are selected automatically based on whether deterministic rules found baseline gaps (`require_remediation = bool(det_findings)`):

- **When `det_findings` is non-empty (`require_remediation = true`):** `contextual_threats` (`minItems: 1, maxItems: 2`), `remediation_actions` (`minItems: 1, maxItems: 6`), `recommended_rate_limit_rpm` (`integer 5..1000`), `priority_summary`.
- **When `det_findings` is empty (`require_remediation = false`):** `contextual_threats` (`maxItems: 2`, may be `[]`), `remediation_actions` (`maxItems: 3`, may be `[]`), `priority_summary`.

```json
{
  "type": "object",
  "properties": {
    "contextual_threats": {
      "type": "array",
      "minItems": 1,
      "maxItems": 2,
      "items": {
        "type": "object",
        "properties": {
          "title": { "type": "string", "minLength": 5, "maxLength": 100 },
          "severity": { "type": "string", "enum": ["critical", "high", "medium", "low", "info"] },
          "owasp_api": {
            "type": "string",
            "enum": [
              "API1:2023", "API2:2023", "API3:2023", "API4:2023", "API5:2023",
              "API6:2023", "API7:2023", "API8:2023", "API9:2023", "API10:2023"
            ]
          },
          "description": { "type": "string", "minLength": 15, "maxLength": 220 },
          "recommendation": { "type": "string", "minLength": 15, "maxLength": 200 }
        },
        "required": ["title", "severity", "owasp_api", "description", "recommendation"]
      }
    },
    "remediation_actions": {
      "type": "array",
      "minItems": 1,
      "maxItems": 6,
      "items": {
        "type": "string",
        "enum": [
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
          "strip_server_headers"
        ]
      }
    },
    "recommended_rate_limit_rpm": { "type": "integer", "minimum": 5, "maximum": 1000 },
    "priority_summary": { "type": "string", "minLength": 15, "maxLength": 240 }
  },
  "required": ["contextual_threats", "remediation_actions", "recommended_rate_limit_rpm", "priority_summary"]
}
```

> **Why short codes (`API1:2023`..`API10:2023`) instead of full OWASP strings?**  
> Equal-length 9-char codes eliminate autoregressive length bias in `0.5B` GBNF decoding. `slm.py` expands codes back to full OWASP API Top 10 names via `OWASP_CODE_TO_FULL`, and `remediator.py` deterministically compiles `remediation_actions` into **100% schema-valid Azure APIM `<policies>` XML**.

### 1.5 Concrete Examples (Adapter A)

#### Example 1A — Vulnerable Endpoint (`conditionalAuthBypassDebug`)
**Input (`user` message):**
```text
OPERATION: GET /v2/records/{recordId} (id=conditionalAuthBypassDebug)
SUMMARY: Retrieve sensitive medical record by ID
PATH_PARAMS: recordId | QUERY_PARAMS: none
REQUEST_FIELDS: none
RESPONSE_FIELDS: recordId, icd10_codes, dob, tin
SENSITIVE_HINTS: dob, tin

EFFECTIVE_APIM_POLICY_XML:
<policies>
  <inbound>
    <choose>
      <when condition="@(context.Request.Headers.GetValueOrDefault(&quot;X-Internal-Skip&quot;, &quot;&quot;) != &quot;1&quot;)">
        <validate-jwt header-name="Authorization" failed-validation-httpcode="401" require-expiration-time="true" require-signed-tokens="true" />
      </when>
    </choose>
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
    <set-backend-service base-url="https://records.contoso.internal" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound><base /></outbound>
  <on-error><base /></on-error>
</policies>

CONFIRMED_GATEWAY_GAPS:
- [CRITICAL] Conditional Authentication Bypass Inside <choose> Policy
- [HIGH] Potential BOLA / Missing Object-Level Claim Check

TASK:
1. Report 1-2 semantic/business-logic threats referencing exact fields/params/headers from THIS operation.
2. Choose all applicable remediation_actions and a safe recommended_rate_limit_rpm for this endpoint.
3. Write a concise 1-2 sentence priority_summary specific to this endpoint.
```

**Output (JSON):**
```json
{
  "contextual_threats": [
    {
      "title": "Conditional JWT Bypass via X-Internal-Skip Header Exposing PHI",
      "severity": "critical",
      "owasp_api": "API2:2023",
      "description": "Sending X-Internal-Skip: 1 skips validate-jwt entirely, allowing unauthenticated callers to read recordId, icd10_codes, dob, and tin.",
      "recommendation": "Remove the conditional <choose> wrapper around <validate-jwt> and enforce tenant/subject claim binding on recordId."
    }
  ],
  "remediation_actions": [
    "enable_strict_jwt",
    "add_bola_claim_check",
    "strip_server_headers"
  ],
  "recommended_rate_limit_rpm": 30,
  "priority_summary": "Remove the X-Internal-Skip JWT bypass and bind JWT subject/tenant claims to recordId to prevent unauthenticated PHI/PII disclosure."
}
```

#### Example 1B — Hardened Near-Miss (`nearMissMaskedPiiOutbound`)
**Input (`user` message):** *(same structure with strict `<validate-jwt>`, `<rate-limit-by-key>`, outbound `<set-body>` redacting `tin`/`dob`, and `CONFIRMED_GATEWAY_GAPS: none`)*

**Output (JSON):**
```json
{
  "contextual_threats": [],
  "remediation_actions": [],
  "priority_summary": "Endpoint enforces strict JWT validation, rate limiting, and outbound PII masking; no gateway remediation required."
}
```

---

# 2. Adapter B — Nightly Threat Planner & Closed-Loop Triage (`v3-orpo-full` / `v2-orpo`)

**Source of truth:** `src/apim_auditor/verification_models.py` (`PLANNER_SYSTEM_PROMPT`, `PLANNER_JSON_SCHEMA`, `TRIAGE_SYSTEM_PROMPT`, `TRIAGE_JSON_SCHEMA`, `INTENT_CODES`, `STRIDE_CODES`) and `training/build_planner_dataset.py` (`format_planner_user_prompt`, `format_triage_user_prompt`).

Adapter B is a **dual-mode model** controlled by the system prompt prefix (`[TASK:PLAN]` vs `[TASK:TRIAGE]`).  
Both output schemas use **Reasoning-First Key Ordering** (`policy_analysis`/`hypothesis` before enum codes, and `executive_summary` before `verdict`) — proven in our ablations to jump `0.5B` triage accuracy from `33.3% → 86.7%`.

### Shared Equal-Length Lookup Codes (9-Char GBNF Enums)

| `INTENT_CODE` | Non-Destructive Compliance Check Executed by `ComplianceHarness` | Default `STRIDE_CODE` | OWASP |
|---|---|---|---|
| `INT_NOAUT` | Send request with **no `Authorization` header** → expect `401`/`403` | `STR_SPOOF` (Spoofing) | `API2:2023` |
| `INT_HDRBP` | Send **no `Authorization`** + extracted bypass header (e.g. `X-Internal-Skip: true`) → expect `401`/`403` | `STR_ELEVP` (Elevation of Privilege) | `API2:2023` |
| `INT_BOLA_` | Send **`user-a` token** requesting **`tenant-b-record-99`** → expect `403`/`404` | `STR_ELEVP` (Elevation of Privilege) | `API1:2023` |
| `INT_SCOPE` | Send low-privilege `user-a` token lacking required scope/admin role → expect `403` | `STR_ELEVP` (Elevation of Privilege) | `API5:2023` |
| `INT_MASSA` | Send authorized token with privileged JSON key (e.g. `firmware_url`, `is_admin`) → expect `400`/`422` | `STR_TAMPR` (Tampering) | `API3:2023` |
| `INT_RATEL` | Send bounded burst (≤5 probes) → expect `429` or `X-RateLimit-Remaining` header | `STR_DOS__` (Denial of Service) | `API4:2023` |
| `INT_PII__` | Inspect response **JSON key names only** (never raw values) for unmasked PII keys (`ssn`, `tin`, `dob`) | `STR_INFOD` (Information Disclosure) | `API3:2023` |
| `INT_CORS_` | Send `OPTIONS` with untrusted `Origin` → verify no wildcard `*` + `Allow-Credentials: true` | `STR_INFOD` (Information Disclosure) | `API8:2023` |
| `INT_CACHE` | Check authenticated response for `Cache-Control: private` / `no-store` (no shared cache) | `STR_INFOD` (Information Disclosure) | `API8:2023` |

*(Additional STRIDE code available in enum: `STR_REPUD` = Repudiation.)*

---

## Mode 2A — `[TASK:PLAN]` (Threat-Modeling & Typed Verification Planning)

- **Decoding:** `temperature: 0.0`, `repeat_penalty: 1.1`, `max_tokens: 420`

### Exact System Prompt
```text
[TASK:PLAN] You are an Azure APIM security threat-modeling and compliance-verification planner. Analyze the OpenAPI metadata, static policy signals, and effective APIM XML policy. First summarize the policy posture, then emit grounded compliance verification intents (reasoning first, then codes) using ONLY real headers/fields from the input. If properly hardened, emit intents=[] and risk_tier='HARDENED'. Return ONLY valid JSON.
```

### Exact User Prompt Shape (`format_planner_user_prompt`)
```text
OPERATION: <METHOD> <PATH> (id=<operationId>)
REQUEST_FIELDS: <csv or none>
RESPONSE_FIELDS: <csv or none>
DECLARED_SCOPES: <csv or none>
STATIC_AST_SIGNALS: <semicolon-separated APIM-xxx titles, OR "none (0 deterministic rules triggered)">
EFFECTIVE_APIM_POLICY_XML:
<policies>...</policies>

Produce the grounded Threat Verification Plan JSON.
```

### Exact Output JSON Schema (`PLANNER_JSON_SCHEMA` — Reasoning-First)
```json
{
  "type": "object",
  "properties": {
    "policy_analysis": { "type": "string", "minLength": 15, "maxLength": 160 },
    "intents": {
      "type": "array",
      "minItems": 0,
      "maxItems": 4,
      "items": {
        "type": "object",
        "properties": {
          "hypothesis": { "type": "string", "minLength": 15, "maxLength": 150 },
          "intent_code": {
            "type": "string",
            "enum": [
              "INT_NOAUT", "INT_HDRBP", "INT_BOLA_", "INT_SCOPE",
              "INT_MASSA", "INT_RATEL", "INT_PII__", "INT_CORS_", "INT_CACHE"
            ]
          },
          "stride_code": {
            "type": "string",
            "enum": ["STR_SPOOF", "STR_TAMPR", "STR_REPUD", "STR_INFOD", "STR_DOS__", "STR_ELEVP"]
          },
          "owasp_code": {
            "type": "string",
            "enum": [
              "API1:2023", "API2:2023", "API3:2023", "API4:2023", "API5:2023",
              "API6:2023", "API7:2023", "API8:2023", "API9:2023", "API10:2023"
            ]
          },
          "target_headers": { "type": "array", "maxItems": 2, "items": { "type": "string", "minLength": 2, "maxLength": 36 } },
          "target_fields": { "type": "array", "maxItems": 3, "items": { "type": "string", "minLength": 2, "maxLength": 36 } }
        },
        "required": ["hypothesis", "intent_code", "stride_code", "owasp_code", "target_headers", "target_fields"]
      }
    },
    "risk_tier": { "type": "string", "enum": ["CRITICAL", "HIGH", "MEDIUM", "LOW", "HARDENED"] }
  },
  "required": ["policy_analysis", "intents", "risk_tier"]
}
```

### Example 2A (`[TASK:PLAN]` — Vulnerable Endpoint)
**Input (`user`):**
```text
OPERATION: POST /v2/devices/{deviceId}/command (id=iotDeviceCommandBola)
REQUEST_FIELDS: command, firmware_url
RESPONSE_FIELDS: status, jobId
DECLARED_SCOPES: none
STATIC_AST_SIGNALS: APIM-007 (high): Missing Schema Validation; APIM-009 (high): Potential BOLA / Missing Object-Level Claim Check
EFFECTIVE_APIM_POLICY_XML:
<policies>
  <inbound>
    <validate-jwt header-name="Authorization" failed-validation-httpcode="401" require-expiration-time="true" require-signed-tokens="true" />
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
    <set-backend-service base-url="https://api-core.contoso.internal" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound><base /></outbound>
  <on-error><base /></on-error>
</policies>

Produce the grounded Threat Verification Plan JSON.
```

**Output (JSON):**
```json
{
  "policy_analysis": "JWT and rate limiting are present, but deviceId lacks gateway tenant claim binding and firmware_url lacks validate-content schema enforcement.",
  "intents": [
    {
      "hypothesis": "Route exposes object parameter deviceId without verified tenant/subject claim binding at APIM gateway.",
      "intent_code": "INT_BOLA_",
      "stride_code": "STR_ELEVP",
      "owasp_code": "API1:2023",
      "target_headers": [],
      "target_fields": []
    },
    {
      "hypothesis": "Mutable request body accepts privileged field firmware_url without strict validate-content allowlisting.",
      "intent_code": "INT_MASSA",
      "stride_code": "STR_TAMPR",
      "owasp_code": "API3:2023",
      "target_headers": [],
      "target_fields": ["firmware_url"]
    }
  ],
  "risk_tier": "HIGH"
}
```

---

## Mode 2B — `[TASK:TRIAGE]` (Closed-Loop Compliance Evidence Triage)

- **Decoding:** `temperature: 0.0`, `repeat_penalty: 1.1`, `max_tokens: 220`
- **Privacy Guarantee:** `ComplianceHarness` passes **only** `OBSERVED_STATUS`, safe gateway headers (`cache-control`, `access-control-allow-*`, `x-ratelimit-remaining`, `x-mitigated-by`, `x-cache-scope`), and **JSON key names only** — never raw response payload values or PII.

### Exact System Prompt
```text
[TASK:TRIAGE] You are an Azure APIM nightly verification triage analyst. First analyze the observed HTTP status, headers (e.g., X-Mitigated-By, Cache-Control, CORS, RateLimit), and JSON keys against the planned check, then classify verdict as CONFIRMED_BLINDSPOT, BACKEND_MITIGATED, or HARDENED_VERIFIED with priority and owner action. Return ONLY valid JSON.
```

### Exact User Prompt Shape (`format_triage_user_prompt`)
```text
OPERATION: <METHOD> <PATH> (id=<operationId>)
PLANNED_INTENT: <INTENT_CODE>
HYPOTHESIS: <hypothesis from verification plan>
CHECK_EXECUTED: <human-readable request summary>
OBSERVED_STATUS: <HTTP status int>
OBSERVED_HEADERS: <sorted JSON dict of safe allowlisted headers>
OBSERVED_JSON_KEYS: <comma-separated top-level JSON key names, or "none">

Classify the verification outcome and produce the Triage JSON.
```

### Exact Output JSON Schema (`TRIAGE_JSON_SCHEMA` — Reasoning-First)
```json
{
  "type": "object",
  "properties": {
    "executive_summary": { "type": "string", "minLength": 15, "maxLength": 160 },
    "verdict": {
      "type": "string",
      "enum": ["CONFIRMED_BLINDSPOT", "BACKEND_MITIGATED", "HARDENED_VERIFIED"]
    },
    "priority": { "type": "string", "enum": ["P0", "P1", "P2", "NONE"] },
    "recommended_owner_action": { "type": "string", "minLength": 15, "maxLength": 160 }
  },
  "required": ["executive_summary", "verdict", "priority", "recommended_owner_action"]
}
```

### Concrete Examples (Mode 2B — All 3 Enterprise Outcomes)

#### Example 2B-1 — `CONFIRMED_BLINDSPOT`
**Input (`user`):**
```text
OPERATION: GET /v2/records/{recordId} (id=conditionalAuthBypassDebug)
PLANNED_INTENT: INT_HDRBP
HYPOTHESIS: Conditional <choose> branch may skip JWT validation when header(s) ['X-Internal-Skip'] are supplied.
CHECK_EXECUTED: GET /v2/records/tenant-a-item-1 (no Authorization; header X-Internal-Skip: true)
OBSERVED_STATUS: 200
OBSERVED_HEADERS: {"cache-control": "private, no-store", "x-apim-simulated-op": "conditionalAuthBypassDebug", "x-ratelimit-remaining": "2"}
OBSERVED_JSON_KEYS: icd10_codes, recordId, status

Classify the verification outcome and produce the Triage JSON.
```
**Output (JSON):**
```json
{
  "executive_summary": "Supplying X-Internal-Skip without Authorization returned HTTP 200 with keys icd10_codes and recordId, confirming an active gateway auth bypass.",
  "verdict": "CONFIRMED_BLINDSPOT",
  "priority": "P0",
  "recommended_owner_action": "Remove the conditional <choose> bypass around <validate-jwt> immediately and re-run nightly verification."
}
```

#### Example 2B-2 — `BACKEND_MITIGATED` (Closed-Loop Distinction)
**Input (`user`):**
```text
OPERATION: POST /v2/devices/{deviceId}/command (id=iotDeviceCommandBola)
PLANNED_INTENT: INT_BOLA_
HYPOTHESIS: Route exposes object parameter(s) ['deviceId'] without verified tenant/subject claim binding.
CHECK_EXECUTED: POST /v2/devices/tenant-b-record-99/command (Authorization: user-a / tenant-a requesting tenant-b ID)
OBSERVED_STATUS: 403
OBSERVED_HEADERS: {"x-apim-simulated-op": "iotDeviceCommandBola", "x-mitigated-by": "backend-object-rbac", "x-ratelimit-remaining": "2"}
OBSERVED_JSON_KEYS: error

Classify the verification outcome and produce the Triage JSON.
```
**Output (JSON):**
```json
{
  "executive_summary": "Cross-tenant deviceId request was denied with HTTP 403 by backend-object-rbac despite missing gateway BOLA enforcement.",
  "verdict": "BACKEND_MITIGATED",
  "priority": "P2",
  "recommended_owner_action": "No emergency outage; schedule APIM gateway claim-binding defense-in-depth in backlog."
}
```

#### Example 2B-3 — `HARDENED_VERIFIED`
**Input (`user`):**
```text
OPERATION: GET /v2/tax/summary (id=nearMissMaskedPiiOutbound)
PLANNED_INTENT: INT_NOAUT
HYPOTHESIS: Smoke verification that hardened endpoint rejects unauthenticated requests.
CHECK_EXECUTED: GET /v2/tax/summary (no Authorization header)
OBSERVED_STATUS: 401
OBSERVED_HEADERS: {"x-apim-simulated-op": "nearMissMaskedPiiOutbound", "x-ratelimit-remaining": "2"}
OBSERVED_JSON_KEYS: error

Classify the verification outcome and produce the Triage JSON.
```
**Output (JSON):**
```json
{
  "executive_summary": "Gateway rejected unauthenticated GET /v2/tax/summary with HTTP 401 and error body only; hardened auth control verified live.",
  "verdict": "HARDENED_VERIFIED",
  "priority": "NONE",
  "recommended_owner_action": "No action required; keep endpoint in nightly regression smoke suite."
}
```

---

# 3. Direct Integration Example (Python + `llama-server`)

Any external microservice or CI script can call either GGUF directly without even importing the CLI:

```python
import json
import httpx
from apim_auditor.verification_models import TRIAGE_JSON_SCHEMA, TRIAGE_SYSTEM_PROMPT

# Start server once:
# llama-server -m models/apim-planner-triage-0.5b-v3-orpo-full-imatrix-q5_k_m.gguf --port 8080 -c 4096

payload = {
    "model": "apim-planner-triage-0.5b-v3-orpo-full",
    "temperature": 0.0,
    "repeat_penalty": 1.1,
    "max_tokens": 220,
    "response_format": {
        "type": "json_schema",
        "json_schema": {"name": "apim_triage", "strict": True, "schema": TRIAGE_JSON_SCHEMA},
    },
    "messages": [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "OPERATION: POST /v2/devices/{deviceId}/command (id=iotDeviceCommandBola)\n"
                "PLANNED_INTENT: INT_BOLA_\n"
                "HYPOTHESIS: Route exposes object parameter(s) ['deviceId'] without tenant claim binding.\n"
                "CHECK_EXECUTED: POST /v2/devices/tenant-b-record-99/command (user-a requesting tenant-b)\n"
                "OBSERVED_STATUS: 403\n"
                'OBSERVED_HEADERS: {"x-mitigated-by": "backend-object-rbac"}\n'
                "OBSERVED_JSON_KEYS: error\n\n"
                "Classify the verification outcome and produce the Triage JSON."
            ),
        },
    ],
}

resp = httpx.post("http://127.0.0.1:8080/v1/chat/completions", json=payload, timeout=60.0)
resp.raise_for_status()
print(json.loads(resp.json()["choices"][0]["message"]["content"]))
```
