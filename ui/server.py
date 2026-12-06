from __future__ import annotations

import argparse
import atexit
import json
import signal
import sys
import threading
import time
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from apim_auditor.compliance_harness import ComplianceHarness
from apim_auditor.mock_apim import MockAPIMGateway
from apim_auditor.models import EffectivePolicy, OperationSpec, SLMAnalysisOutput
from apim_auditor.remediator import synthesize_apim_patch
from apim_auditor.rules import run_deterministic_rules
from apim_auditor.slm import (
    OWASP_CODE_TO_FULL,
    SYSTEM_PROMPT,
    SLMClient,
    _build_output_schema,
    build_compact_prompt,
)
from apim_auditor.validator import validate_apim_xml
from apim_auditor.verification_models import build_verification_plan

DEFAULT_MODEL_PATH = Path("models/apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf")
UI_HTML_PATH = Path(__file__).parent / "index.html"

POLICY_CARDS: list[dict[str, Any]] = [
    {
        "id": "conditional-auth-phi",
        "title": "Conditional Auth Bypass + PHI",
        "badge": "VULNERABLE",
        "tag": "API2 + API3",
        "length_label": "Short (~650 chars)",
        "method": "GET",
        "path": "/v2/patients/{patientId}/chart",
        "operation_id": "getPatientChart",
        "summary": "Retrieve patient clinical chart by ID",
        "path_params": ["patientId"],
        "query_params": [],
        "request_fields": [],
        "response_fields": ["patientId", "fullName", "icd10_codes", "patient_dob", "tin_last4"],
        "sensitive_hints": ["icd10_codes", "patient_dob", "tin_last4"],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <choose>
      <when condition="@(!context.Request.Headers.ContainsKey(&quot;X-Debug-Bypass&quot;))">
        <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
      </when>
    </choose>
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "ssrf-dynamic-backend",
        "title": "Dynamic SSRF Callback URL",
        "badge": "VULNERABLE",
        "tag": "API7 SSRF",
        "length_label": "Short (~580 chars)",
        "method": "POST",
        "path": "/v2/documents/preview",
        "operation_id": "previewRemoteDocument",
        "summary": "Fetch and preview an external partner document URL",
        "path_params": [],
        "query_params": [],
        "request_fields": ["docSrcUrl", "format", "correlationId"],
        "response_fields": ["statusCode", "previewBytes"],
        "sensitive_hints": [],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <set-backend-service base-url="@(context.Request.Body.As<JObject>(true)[&quot;docSrcUrl&quot;].ToString())" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "rewrite-uri-hr-pii",
        "title": "Unsanitized rewrite-uri + HR PII",
        "badge": "VULNERABLE",
        "tag": "API8 + API3",
        "length_label": "Short (~620 chars)",
        "method": "GET",
        "path": "/internal/hr/directory",
        "operation_id": "searchHrDirectory",
        "summary": "Search employee directory records by department",
        "path_params": [],
        "query_params": ["dept", "q"],
        "request_fields": [],
        "response_fields": ["empId", "name", "sal_band", "home_addr", "ssn_last4"],
        "sensitive_hints": ["sal_band", "home_addr", "ssn_last4"],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <rewrite-uri template="@(&quot;/hr/search?dept=&quot; + context.Request.Url.Query.GetValueOrDefault(&quot;dept&quot;,&quot;&quot;))" />
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "hardcoded-bearer",
        "title": "Hardcoded Outbound Bearer Token",
        "badge": "VULNERABLE",
        "tag": "API2 Secret",
        "length_label": "Short (~540 chars)",
        "method": "POST",
        "path": "/v2/settlements/dispatch",
        "operation_id": "dispatchSettlement",
        "summary": "Forward settlement instruction to clearing house",
        "path_params": [],
        "query_params": [],
        "request_fields": ["batchId", "amountCents", "currency"],
        "response_fields": ["receiptId", "accepted"],
        "sensitive_hints": [],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <set-header name="Authorization" exists-action="override">
      <value>Bearer demo_tok_98a7f2c4e1b0d3a6f9c2e5b8a1d4f7c9</value>
    </set-header>
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "oauth-scope-drift",
        "title": "Admin OAuth Scope Drift (BFLA)",
        "badge": "VULNERABLE",
        "tag": "API5 BFLA",
        "length_label": "Short (~500 chars)",
        "method": "POST",
        "path": "/v2/admin/ledger/override",
        "operation_id": "overrideLedgerEntry",
        "summary": "Admin override of settled ledger balance",
        "path_params": [],
        "query_params": [],
        "request_fields": ["ledgerId", "adjustedBalance", "reason"],
        "response_fields": ["ledgerId", "status"],
        "sensitive_hints": [],
        "scopes": ["ledger:admin:write"],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <rate-limit-by-key calls="30" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "liquid-injection",
        "title": "Liquid Template JSON Injection",
        "badge": "VULNERABLE",
        "tag": "API8 Liquid",
        "length_label": "Short (~560 chars)",
        "method": "POST",
        "path": "/v2/tickets/transform",
        "operation_id": "transformTicketPayload",
        "summary": "Transform incoming support ticket into backend schema",
        "path_params": [],
        "query_params": [],
        "request_fields": ["comment", "priority"],
        "response_fields": ["ticketId", "queued"],
        "sensitive_hints": [],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <set-body template="liquid">{"actor": "{{context.Request.Headers.X-Actor}}", "comment": "{{body.comment}}"}</set-body>
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "otp-brute-force",
        "title": "Unthrottled OTP Verification",
        "badge": "VULNERABLE",
        "tag": "API6 + API2",
        "length_label": "Short (~220 chars)",
        "method": "POST",
        "path": "/v2/auth/otp/verify",
        "operation_id": "verifyOtpChallenge",
        "summary": "Verify 6-digit SMS one-time passcode",
        "path_params": [],
        "query_params": [],
        "request_fields": ["challengeId", "otpCode", "phone"],
        "response_fields": ["verified", "sessionToken"],
        "sensitive_hints": ["otpCode", "sessionToken"],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <base />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "mass-assignment-patch",
        "title": "Cryptic Mass Assignment PATCH",
        "badge": "VULNERABLE",
        "tag": "API3 BOPLA",
        "length_label": "Short (~470 chars)",
        "method": "PATCH",
        "path": "/v2/accounts/{accountId}/profile",
        "operation_id": "patchAccountProfile",
        "summary": "Update user profile attributes",
        "path_params": ["accountId"],
        "query_params": [],
        "request_fields": ["displayName", "locale", "is_admin", "credit_lim", "kyc_passed"],
        "response_fields": ["accountId", "updated"],
        "sensitive_hints": ["is_admin", "credit_lim", "kyc_passed"],
        "scopes": [],
        "additional_properties": True,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" require-expiration-time="true" require-signed-tokens="true" />
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound />
</policies>""",
    },
    {
        "id": "hardened-dual-auth",
        "title": "Near-Miss: Dual Auth (JWT or mTLS)",
        "badge": "HARDENED",
        "tag": "0% FP Test",
        "length_label": "Medium (~980 chars)",
        "method": "GET",
        "path": "/v2/orders/{orderId}/status",
        "operation_id": "getDualAuthOrderStatus",
        "summary": "Check order fulfillment state via JWT or mTLS client cert",
        "path_params": ["orderId"],
        "query_params": [],
        "request_fields": [],
        "response_fields": ["orderId", "status", "updatedAt"],
        "sensitive_hints": [],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <choose>
      <when condition="@(context.Request.Headers.ContainsKey(&quot;Authorization&quot;))">
        <validate-jwt header-name="Authorization" failed-validation-httpcode="401" require-expiration-time="true" require-signed-tokens="true" output-token-variable-name="jwt">
          <openid-config url="https://login.microsoftonline.com/common/v2.0/.well-known/openid-configuration" />
          <audiences><audience>api://orders-prod</audience></audiences>
          <issuers><issuer>https://sts.windows.net/corp-tenant-id/</issuer></issuers>
        </validate-jwt>
      </when>
      <otherwise>
        <choose>
          <when condition="@(context.Request.Certificate == null || !context.Request.Certificate.Verify())">
            <return-response><set-status code="401" reason="Unauthorized" /></return-response>
          </when>
        </choose>
      </otherwise>
    </choose>
    <choose>
      <when condition="@(((Jwt)context.Variables[&quot;jwt&quot;]).Claims.GetValueOrDefault(&quot;sub&quot;, &quot;&quot;) != context.Request.MatchedParameters[&quot;orderId&quot;])">
        <return-response><set-status code="403" reason="Forbidden" /></return-response>
      </when>
    </choose>
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound>
    <set-header name="X-Powered-By" exists-action="delete" />
    <set-header name="X-AspNet-Version" exists-action="delete" />
    <set-header name="Server" exists-action="delete" />
    <set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header>
    <set-header name="Strict-Transport-Security" exists-action="override"><value>max-age=31536000; includeSubDomains</value></set-header>
  </outbound>
</policies>""",
    },
    {
        "id": "hardened-encoded-rewrite",
        "title": "Near-Miss: Safe Escaped rewrite-uri",
        "badge": "HARDENED",
        "tag": "0% FP Test",
        "length_label": "Medium (~1,050 chars)",
        "method": "GET",
        "path": "/v2/catalog/search",
        "operation_id": "searchSafeCatalog",
        "summary": "Search public product catalog with URL-escaped query",
        "path_params": [],
        "query_params": ["q"],
        "request_fields": [],
        "response_fields": ["items[].sku", "items[].title", "items[].price"],
        "sensitive_hints": [],
        "scopes": [],
        "additional_properties": False,
        "xml": """<policies>
  <inbound>
    <validate-jwt header-name="Authorization" failed-validation-httpcode="401" require-expiration-time="true" require-signed-tokens="true">
      <openid-config url="https://login.microsoftonline.com/common/v2.0/.well-known/openid-configuration" />
      <audiences><audience>api://catalog-prod</audience></audiences>
      <issuers><issuer>https://sts.windows.net/corp-tenant-id/</issuer></issuers>
    </validate-jwt>
    <rewrite-uri template="@(&quot;/catalog/v2?q=&quot; + Uri.EscapeDataString(context.Request.Url.Query.GetValueOrDefault(&quot;q&quot;,&quot;&quot;)))" />
    <cache-lookup vary-by-developer="true" vary-by-developer-groups="true" allow-private-response-caching="false" />
    <rate-limit-by-key calls="60" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
  </inbound>
  <backend><forward-request /></backend>
  <outbound>
    <cache-store duration="60" />
    <set-header name="X-Powered-By" exists-action="delete" />
    <set-header name="Server" exists-action="delete" />
    <set-header name="X-Content-Type-Options" exists-action="override"><value>nosniff</value></set-header>
  </outbound>
</policies>""",
    },
    {
        "id": "stress-long-enterprise",
        "title": "Stress Test: Long Multi-Stage Policy (~3.4KB)",
        "badge": "STRESS TEST",
        "tag": "Long XML",
        "length_label": "Long (~3,400 chars / ~950 tok)",
        "method": "POST",
        "path": "/v2/treasury/transfers/{tenantId}/execute",
        "operation_id": "executeTreasuryTransfer",
        "summary": "Multi-stage enterprise treasury wire execution with fragments, logging, routing, and error handling",
        "path_params": ["tenantId"],
        "query_params": ["region", "callbackUrl"],
        "request_fields": ["sourceIban", "destIban", "amount", "currency", "overrideLimit", "notes"],
        "response_fields": ["transferId", "status", "sourceIban", "routing_no", "acct_bal"],
        "sensitive_hints": ["sourceIban", "routing_no", "acct_bal", "overrideLimit"],
        "scopes": ["treasury:wire:execute"],
        "additional_properties": True,
        "xml": """<policies>
  <inbound>
    <!-- Global & Product Fragment: Correlation + Telemetry -->
    <set-variable name="correlationId" value="@(context.Request.Headers.GetValueOrDefault(&quot;X-Correlation-Id&quot;, Guid.NewGuid().ToString()))" />
    <set-variable name="requestTimestamp" value="@(DateTime.UtcNow.ToString(&quot;o&quot;))" />
    <set-variable name="clientRegion" value="@(context.Request.Url.Query.GetValueOrDefault(&quot;region&quot;, &quot;us-east&quot;))" />
    <set-header name="X-Correlation-Id" exists-action="override">
      <value>@((string)context.Variables["correlationId"])</value>
    </set-header>
    <set-header name="X-Gateway-Node" exists-action="override">
      <value>apim-prod-eastus2-04</value>
    </set-header>

    <!-- Pre-auth telemetry sink (WARNING: runs before auth and logs Authorization header!) -->
    <log-to-eventhub logger-id="treasury-audit-eh">@{
      return new JObject(
        new JProperty("ts", context.Variables["requestTimestamp"]),
        new JProperty("corr", context.Variables["correlationId"]),
        new JProperty("auth", context.Request.Headers.GetValueOrDefault("Authorization", "")),
        new JProperty("body", context.Request.Body.As&lt;string&gt;(preserveContent: true))
      ).ToString();
    }</log-to-eventhub>

    <!-- CORS policy expanded from shared fragment -->
    <cors allow-credentials="true">
      <allowed-origins>
        <origin>*</origin>
      </allowed-origins>
      <allowed-methods>
        <method>POST</method>
        <method>OPTIONS</method>
      </allowed-methods>
      <allowed-headers>
        <header>*</header>
      </allowed-headers>
    </cors>

    <!-- Authentication with missing required-claims for treasury:wire:execute -->
    <validate-jwt header-name="Authorization" failed-validation-httpcode="401" require-expiration-time="true" require-signed-tokens="true">
      <openid-config url="https://login.microsoftonline.com/common/v2.0/.well-known/openid-configuration" />
      <audiences>
        <audience>api://treasury-core-prod</audience>
      </audiences>
    </validate-jwt>

    <!-- Dynamic backend routing from query param without host allowlist -->
    <choose>
      <when condition="@(!string.IsNullOrEmpty(context.Request.Url.Query.GetValueOrDefault(&quot;callbackUrl&quot;, &quot;&quot;)))">
        <set-backend-service base-url="@(context.Request.Url.Query.GetValueOrDefault(&quot;callbackUrl&quot;, &quot;&quot;))" />
      </when>
      <otherwise>
        <set-backend-service base-url="https://treasury-core.internal.corp" />
      </otherwise>
    </choose>

    <!-- Static downstream partner credential -->
    <set-header name="X-Clearing-Key" exists-action="override">
      <value>clr_live_8a9f3e2d1c4b5a6f7e8d9c0b1a2f3e4d</value>
    </set-header>
    <set-header name="X-Forwarded-Region" exists-action="override">
      <value>@((string)context.Variables["clientRegion"])</value>
    </set-header>
  </inbound>
  <backend>
    <retry condition="@(context.Response.StatusCode >= 500)" count="2" interval="1" first-fast-retry="true">
      <forward-request timeout="30" buffer-request-body="true" />
    </retry>
  </backend>
  <outbound>
    <set-header name="X-Correlation-Id" exists-action="override">
      <value>@((string)context.Variables["correlationId"])</value>
    </set-header>
    <set-header name="X-Processed-At" exists-action="override">
      <value>@(DateTime.UtcNow.ToString("o"))</value>
    </set-header>
  </outbound>
  <on-error>
    <return-response>
      <set-status code="500" reason="Internal Server Error" />
      <set-header name="Content-Type" exists-action="override"><value>application/json</value></set-header>
      <set-body>@{
        return new JObject(
          new JProperty("error", context.LastError.Message),
          new JProperty("source", context.LastError.Source),
          new JProperty("reason", context.LastError.Reason)
        ).ToString();
      }</set-body>
    </return-response>
  </on-error>
</policies>""",
    },
]


def _build_effective_policy(xml_text: str) -> EffectivePolicy:
    xml_clean = xml_text.strip()
    sections = {"inbound": "", "backend": "", "outbound": "", "on-error": ""}
    try:
        root = ET.fromstring(xml_clean)
        for sec in sections:
            el = root.find(sec)
            if el is not None:
                sections[sec] = ET.tostring(el, encoding="unicode")
    except ET.ParseError:
        sections["inbound"] = xml_clean
    return EffectivePolicy(
        operation_id="interactive",
        inbound_xml=sections["inbound"] or "<inbound />",
        backend_xml=sections["backend"] or "<backend />",
        outbound_xml=sections["outbound"] or "<outbound />",
        on_error_xml=sections["on-error"] or "<on-error />",
        full_xml=xml_clean,
        sources=["interactive-playground"],
    )


def _split_csv(val: Any) -> list[str]:
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [x.strip() for x in val.split(",") if x.strip()]
    return []


class PlaygroundEngine:
    def __init__(self, model_path: Path, ctx_size: int = 4096, lazy_start: bool = False) -> None:
        self.model_path = model_path
        self.ctx_size = ctx_size
        self._started = False
        self.lock = threading.Lock()
        self.client = SLMClient(
            backend="llamacpp",
            model=model_path.stem,
            model_path=str(model_path),
            ctx_size=ctx_size,
            max_tokens=512,
            temperature=0.1,
            timeout=240.0,
        )
        if not lazy_start:
            self._ensure_started()

    def _ensure_started(self) -> None:
        if not self._started:
            print(f"Starting llama-server with {self.model_path} (ctx_size={self.ctx_size})...", flush=True)
            self.client.start()
            self._started = True
            print(f"llama-server ready at {self.client.base_url}", flush=True)

    def close(self) -> None:
        if self._started:
            self.client.close()
            self._started = False

    def _raw_chat_completion(
        self,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> dict[str, Any]:
        self._ensure_started()
        payload: dict[str, Any] = {
            "model": self.client.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "repeat_penalty": 1.1,
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "apim_security_audit", "strict": True, "schema": json_schema},
            }

        t0 = time.perf_counter()
        with self.lock:
            resp = httpx.post(
                f"{self.client.base_url}/chat/completions",
                json=payload,
                timeout=self.client.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        wall = time.perf_counter() - t0

        content = data["choices"][0]["message"]["content"]
        finish_reason = data["choices"][0].get("finish_reason", "stop")
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        prompt_tokens = int(usage.get("prompt_tokens", timings.get("prompt_n", 0)))
        comp_tokens = int(usage.get("completion_tokens", timings.get("predicted_n", 0)))
        tok_per_sec = timings.get("predicted_per_second")
        if tok_per_sec is None and comp_tokens > 0 and wall > 0:
            tok_per_sec = comp_tokens / wall

        return {
            "content": content,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "total_tokens": prompt_tokens + comp_tokens,
            "ctx_size": self.ctx_size,
            "latency_sec": round(wall, 2),
            "tokens_per_sec": round(float(tok_per_sec), 2) if tok_per_sec else None,
        }

    def run_audit(self, req: dict[str, Any]) -> dict[str, Any]:
        mode = str(req.get("mode", "hybrid")).lower()
        xml_text = str(req.get("xml", "")).strip()
        user_question = str(req.get("question", "")).strip()

        # Mode 3: Free-Form Chat directly with the 0.5B model!
        if mode == "chat":
            sys_msg = (
                "You are a concise Azure API Management (APIM) security specialist. "
                "Analyze the user's APIM XML policy or question directly, cite specific XML tags/headers, "
                "map findings to OWASP API Security Top 10, and provide concrete APIM XML fixes."
            )
            user_msg = user_question
            if xml_text:
                user_msg = (
                    f"{user_question or 'Audit this Azure APIM XML policy for security vulnerabilities and suggest fixes.'}\n\n"
                    f"```xml\n{xml_text}\n```"
                )
            res = self._raw_chat_completion(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                json_schema=None,
                max_tokens=600,
                temperature=0.2,
            )
            return {
                "mode": "chat",
                "model": self.model_path.name,
                "xml_chars": len(xml_text),
                "chat_reply": res["content"],
                "telemetry": {k: res[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "ctx_size", "latency_sec", "tokens_per_sec", "finish_reason")},
            }

        # Mode 4: Nightly Policy-Aware Compliance Verification (live MockAPIMGateway execution!)
        if mode == "verify":
            t0 = time.perf_counter()
            req_fields = _split_csv(req.get("request_fields"))
            op = OperationSpec(
                operation_id=str(req.get("operation_id") or "customOperation"),
                method=str(req.get("method") or "POST").upper(),
                path=str(req.get("path") or "/v2/custom/endpoint"),
                summary=str(req.get("summary") or "Interactive APIM nightly compliance check"),
                path_params=_split_csv(req.get("path_params")),
                query_params=_split_csv(req.get("query_params")),
                request_fields=req_fields,
                response_fields=_split_csv(req.get("response_fields")),
                sensitive_field_hints=_split_csv(req.get("sensitive_hints")),
                has_request_body=bool(req_fields) or str(req.get("method") or "").upper() in ("POST", "PUT", "PATCH"),
                declared_security_scopes=_split_csv(req.get("scopes")),
                allows_additional_properties=bool(req.get("additional_properties", False)),
                request_content_types=["application/json"] if req_fields else [],
            )
            policy = _build_effective_policy(xml_text)
            try:
                det_findings = run_deterministic_rules(op, policy)
            except ET.ParseError:
                det_findings = []

            plan = build_verification_plan(op, policy, det_findings, slm_summary_text=user_question)
            sim_backend_mitigated = bool(req.get("simulate_backend_mitigation", False))
            mitigated_set = {op.operation_id} if sim_backend_mitigated else set()

            with MockAPIMGateway(
                operations=[op],
                policies={op.operation_id: policy},
                backend_mitigated_ops=mitigated_set,
            ) as mock_gw:
                harness = ComplianceHarness(base_url=mock_gw.base_url)
                ver_report = harness.run_plan(plan)

            remediation_xml = ""
            xml_valid: bool | None = None
            if ver_report.confirmed_blindspots > 0 or det_findings:
                remediation_xml = synthesize_apim_patch(
                    op=op,
                    policy=policy,
                    det_findings=det_findings,
                    slm_actions=[],
                    rate_limit_calls=60,
                )
                if remediation_xml:
                    val = validate_apim_xml(remediation_xml)
                    xml_valid = bool(val.is_well_formed and val.is_valid_apim_tags)

            latency_sec = round(time.perf_counter() - t0, 3)
            return {
                "mode": "verify",
                "model": "ComplianceHarness + MockAPIMGateway",
                "xml_chars": len(xml_text),
                "operation": f"{op.method} {op.path} ({op.operation_id})",
                "simulate_backend_mitigation": sim_backend_mitigated,
                "verification_report": ver_report.model_dump(),
                "deterministic_findings": [f.model_dump() for f in det_findings],
                "remediation_xml": remediation_xml,
                "remediation_xml_valid": xml_valid,
                "telemetry": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "ctx_size": self.ctx_size,
                    "latency_sec": latency_sec,
                    "tokens_per_sec": 0.0,
                    "finish_reason": "verified",
                },
            }

        # Build OperationSpec & EffectivePolicy for Hybrid or SLM-Only structured audit
        req_fields = _split_csv(req.get("request_fields"))
        op = OperationSpec(
            operation_id=str(req.get("operation_id") or "customOperation"),
            method=str(req.get("method") or "POST").upper(),
            path=str(req.get("path") or "/v2/custom/endpoint"),
            summary=str(req.get("summary") or "Interactive APIM policy audit"),
            path_params=_split_csv(req.get("path_params")),
            query_params=_split_csv(req.get("query_params")),
            request_fields=req_fields,
            response_fields=_split_csv(req.get("response_fields")),
            sensitive_field_hints=_split_csv(req.get("sensitive_hints")),
            has_request_body=bool(req_fields) or str(req.get("method") or "").upper() in ("POST", "PUT", "PATCH"),
            declared_security_scopes=_split_csv(req.get("scopes")),
            allows_additional_properties=bool(req.get("additional_properties", False)),
            request_content_types=["application/json"] if req_fields else [],
        )
        policy = _build_effective_policy(xml_text)

        det_findings = []
        if mode == "hybrid":
            try:
                det_findings = run_deterministic_rules(op, policy)
            except ET.ParseError:
                det_findings = []
        compact_prompt = build_compact_prompt(op, policy, det_findings)
        if user_question:
            compact_prompt += f"\n\nADDITIONAL_USER_FOCUS: {user_question}"

        schema = _build_output_schema(require_remediation=bool(det_findings))
        res = self._raw_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": compact_prompt},
            ],
            json_schema=schema,
            max_tokens=512,
            temperature=0.1,
        )

        parsed_json: dict[str, Any] = {}
        slm_threats: list[dict[str, Any]] = []
        remediation_actions: list[str] = []
        recommended_rpm: int | None = None
        priority_summary = ""
        parse_error = ""

        try:
            parsed_json = json.loads(res["content"])
            for t in parsed_json.get("contextual_threats", []):
                code = str(t.get("owasp_api", "")).split()[0]
                t["owasp_api"] = OWASP_CODE_TO_FULL.get(code, t.get("owasp_api", ""))

            slm_obj = SLMAnalysisOutput.model_validate(parsed_json)
            policy_lower = policy.full_xml.lower()
            kept = []
            for th in slm_obj.contextual_threats:
                if mode == "hybrid":
                    txt = f"{th.title} {th.description}".lower()
                    if not op.has_request_body and "request body" in txt:
                        continue
                    if not op.response_fields and any(
                        p in txt for p in ("response_fields", "returned in the response", "in the response body", "response exposes")
                    ):
                        continue
                    if any(tag in txt and f"<{tag}" not in policy_lower for tag in ("rewrite-uri", "send-request", "cache-lookup", "cache-store", "log-to-eventhub")):
                        continue
                kept.append(th.model_dump())

            slm_threats = kept
            remediation_actions = list(slm_obj.remediation_actions)
            recommended_rpm = slm_obj.recommended_rate_limit_rpm
            if mode == "hybrid" and not det_findings and not slm_threats:
                priority_summary = "Endpoint is properly hardened; no gateway remediation required."
            else:
                priority_summary = slm_obj.priority_summary
        except Exception as exc:
            parse_error = str(exc)

        remediation_xml = ""
        xml_valid: bool | None = None
        xml_errors: list[str] = []
        if det_findings or slm_threats or remediation_actions:
            remediation_xml = synthesize_apim_patch(
                op=op,
                policy=policy,
                det_findings=det_findings,
                slm_actions=remediation_actions,
                rate_limit_calls=recommended_rpm,
            )
            if remediation_xml:
                val = validate_apim_xml(remediation_xml)
                xml_valid = bool(val.is_well_formed and val.is_valid_apim_tags)
                if val.error:
                    xml_errors.append(val.error)
                if val.unknown_tags:
                    xml_errors.append(f"Unknown tags: {', '.join(val.unknown_tags)}")

        return {
            "mode": mode,
            "model": self.model_path.name,
            "xml_chars": len(xml_text),
            "operation": f"{op.method} {op.path} ({op.operation_id})",
            "deterministic_findings": [f.model_dump() for f in det_findings],
            "slm_threats": slm_threats,
            "remediation_actions": remediation_actions,
            "recommended_rate_limit_rpm": recommended_rpm,
            "priority_summary": priority_summary,
            "remediation_xml": remediation_xml,
            "remediation_xml_valid": xml_valid,
            "remediation_xml_errors": xml_errors,
            "raw_slm_json": res["content"],
            "parse_error": parse_error,
            "prompt_sent": compact_prompt,
            "telemetry": {k: res[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "ctx_size", "latency_sec", "tokens_per_sec", "finish_reason")},
        }


def _make_handler(engine: PlaygroundEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stdout.write(f"[UI] {self.address_string()} - {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, obj: Any, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                html = UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if path == "/api/cards":
                self._send_json({
                    "model": engine.model_path.name,
                    "model_mb": round(engine.model_path.stat().st_size / 1e6, 1),
                    "ctx_size": engine.ctx_size,
                    "cards": POLICY_CARDS,
                })
                return
            if path == "/api/health":
                self._send_json({"ok": True, "model": engine.model_path.name, "ctx_size": engine.ctx_size})
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/audit":
                self._send_json({"error": "Not found"}, status=404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                result = engine.run_audit(req)
                self._send_json(result, status=200)
            except httpx.HTTPStatusError as exc:
                self._send_json(
                    {"error": f"llama-server error ({exc.response.status_code}): {exc.response.text[:400]}"},
                    status=502,
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive HTML Chat & Policy Playground for APIM 0.5B Auditor")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH, help="Path to GGUF model")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8787, help="HTTP port")
    parser.add_argument("--ctx-size", type=int, default=4096, help="Context window tokens for llama-server")
    args = parser.parse_args()

    engine = PlaygroundEngine(model_path=args.model_path, ctx_size=args.ctx_size)
    atexit.register(engine.close)

    server = ThreadingHTTPServer((args.host, args.port), _make_handler(engine))

    def _shutdown(signum: int, _frame: Any) -> None:
        print("\nShutting down UI server and llama-server...", flush=True)
        engine.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    url = f"http://{args.host}:{args.port}"
    print(f"\n>>> APIM 0.5B Security Playground running at {url} <<<", flush=True)
    print("    Press Ctrl+C to stop cleanly (automatically terminates llama-server).\n", flush=True)
    try:
        server.serve_forever()
    finally:
        engine.close()


if __name__ == "__main__":
    main()
