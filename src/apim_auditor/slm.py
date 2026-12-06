from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .models import EffectivePolicy, Finding, OperationSpec, Severity, SLMAnalysisOutput, SLMThreatItem
from .remediator import REMEDIATION_ACTION_ENUM

OWASP_API_TOP_10 = [
    "API1:2023 Broken Object Level Authorization",
    "API2:2023 Broken Authentication",
    "API3:2023 Broken Object Property Level Authorization",
    "API4:2023 Unrestricted Resource Consumption",
    "API5:2023 Broken Function Level Authorization",
    "API6:2023 Unrestricted Access to Sensitive Business Flows",
    "API7:2023 Server Side Request Forgery",
    "API8:2023 Security Misconfiguration",
    "API9:2023 Improper Inventory Management",
    "API10:2023 Unsafe Consumption of APIs",
]

OWASP_API_CODES = [tag.split()[0] for tag in OWASP_API_TOP_10]
OWASP_CODE_TO_FULL = {tag.split()[0]: tag for tag in OWASP_API_TOP_10}

SYSTEM_PROMPT = """You are a defensive Azure API Management (APIM) security architect performing static API threat modeling.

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
6. Return ONLY valid JSON matching the schema."""


def _build_output_schema(require_remediation: bool) -> dict[str, Any]:
    if not require_remediation:
        return {
            "type": "object",
            "properties": {
                "contextual_threats": {
                    "type": "array",
                    "maxItems": 2,
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string", "minLength": 5, "maxLength": 100},
                            "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                            "owasp_api": {"type": "string", "enum": OWASP_API_CODES},
                            "description": {"type": "string", "minLength": 15, "maxLength": 220},
                            "recommendation": {"type": "string", "minLength": 15, "maxLength": 200},
                        },
                        "required": ["title", "severity", "owasp_api", "description", "recommendation"],
                    },
                },
                "remediation_actions": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {"type": "string", "enum": REMEDIATION_ACTION_ENUM},
                },
                "priority_summary": {"type": "string", "minLength": 10, "maxLength": 240},
            },
            "required": ["contextual_threats", "remediation_actions", "priority_summary"],
        }

    return {
        "type": "object",
        "properties": {
            "contextual_threats": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "minLength": 5, "maxLength": 100},
                        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low", "info"]},
                        "owasp_api": {"type": "string", "enum": OWASP_API_CODES},
                        "description": {"type": "string", "minLength": 15, "maxLength": 220},
                        "recommendation": {"type": "string", "minLength": 15, "maxLength": 200},
                    },
                    "required": ["title", "severity", "owasp_api", "description", "recommendation"],
                },
            },
            "remediation_actions": {
                "type": "array",
                "minItems": 1,
                "maxItems": 6,
                "items": {"type": "string", "enum": REMEDIATION_ACTION_ENUM},
            },
            "recommended_rate_limit_rpm": {"type": "integer", "minimum": 5, "maximum": 1000},
            "priority_summary": {"type": "string", "minLength": 15, "maxLength": 240},
        },
        "required": ["contextual_threats", "remediation_actions", "recommended_rate_limit_rpm", "priority_summary"],
    }


OUTPUT_JSON_SCHEMA: dict[str, Any] = _build_output_schema(require_remediation=False)


def build_compact_prompt(op: OperationSpec, policy: EffectivePolicy, det_findings: list[Finding]) -> str:
    """Build a dynamic, mode-routed compact prompt tailored for 1.5B-2B models on CPU."""
    extra_flags: list[str] = []
    if op.allows_additional_properties:
        extra_flags.append("additionalProperties=true")
    if op.declared_security_scopes:
        extra_flags.append(f"declared_oauth_scopes={','.join(op.declared_security_scopes)}")
    if any("multipart" in ct.lower() for ct in op.request_content_types):
        extra_flags.append("content_type=multipart/form-data")

    base_lines = [
        f"OPERATION: {op.method} {op.path} (id={op.operation_id})",
        f"SUMMARY: {op.summary or 'N/A'}",
        f"PATH_PARAMS: {', '.join(op.path_params) or 'none'} | QUERY_PARAMS: {', '.join(op.query_params) or 'none'}",
        f"REQUEST_FIELDS: {', '.join(op.request_fields[:15]) or 'none'}",
        f"RESPONSE_FIELDS: {', '.join(op.response_fields[:15]) or 'none'}",
        f"SENSITIVE_HINTS: {', '.join(op.sensitive_field_hints[:10]) or 'none'}",
    ]
    if extra_flags:
        base_lines.append(f"OPENAPI_FLAGS: {' | '.join(extra_flags)}")
    base_lines.extend(
        [
            "",
            "EFFECTIVE_APIM_POLICY_XML:",
            policy.full_xml.strip(),
            "",
        ]
    )

    if det_findings:
        issue_list = "\n".join(f"- [{f.severity.value.upper()}] {f.title}" for f in det_findings)
        base_lines.extend(
            [
                "CONFIRMED_GATEWAY_GAPS:",
                issue_list,
                "",
                "TASK:",
                "1. Report 1-2 semantic/business-logic threats referencing exact fields/params/headers from THIS operation.",
                "2. Choose all applicable remediation_actions and a safe recommended_rate_limit_rpm for this endpoint.",
                "3. Write a concise 1-2 sentence priority_summary specific to this endpoint.",
            ]
        )
    else:
        base_lines.extend(
            [
                "CONFIRMED_GATEWAY_GAPS: none (passed baseline deterministic checks).",
                "",
                "TASK:",
                "Inspect EFFECTIVE_APIM_POLICY_XML and OpenAPI fields for any subtle hidden vulnerability. Return contextual_threats: [] and remediation_actions: [] if properly hardened.",
            ]
        )

    return "\n".join(base_lines)


def _extract_json_block(text: str) -> str:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


@dataclass
class SLMCallResult:
    output: SLMAnalysisOutput | None
    latency_sec: float
    tokens_per_sec: float | None
    raw_json_valid: bool
    error: str = ""


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _resolve_llama_server_bin(explicit_path: str | None = None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"llama-server binary not found at: {p}")

    candidates = [
        Path(".runtime/llama.cpp/llama-server.exe"),
        Path(".runtime/llama.cpp/llama-server"),
    ]
    for cand in candidates:
        if cand.exists():
            return cand

    which_bin = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if which_bin:
        return Path(which_bin)

    raise FileNotFoundError(
        "Could not locate llama-server binary. Place it in .runtime/llama.cpp/ or pass --llama-server."
    )


class SLMClient:
    def __init__(
        self,
        backend: str = "llamacpp",
        model: str = "qwen2.5-coder-1.5b-instruct-q4_k_m",
        base_url: str | None = None,
        model_path: str | None = None,
        llama_server_bin: str | None = None,
        threads: int | None = None,
        ctx_size: int = 2048,
        timeout: float = 180.0,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ) -> None:
        self.backend = backend.lower()
        self.model = model
        self.model_path = Path(model_path) if model_path else None
        self.llama_server_bin = llama_server_bin
        self.threads = threads or max(1, (os.cpu_count() or 4) // 2)
        self.ctx_size = ctx_size
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._proc: subprocess.Popen[bytes] | None = None

        if self.model_path and self.model == "qwen2.5-coder-1.5b-instruct-q4_k_m":
            self.model = self.model_path.stem

        if base_url:
            self.base_url = base_url.rstrip("/")
        elif self.backend == "ollama":
            self.base_url = "http://localhost:11434"
        else:
            self.base_url = "http://localhost:8080/v1"

    def __enter__(self) -> SLMClient:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def start(self) -> None:
        """Start managed llama-server subprocess if using the zero-daemon llamacpp backend."""
        if self.backend != "llamacpp" or self._proc is not None:
            return
        if self.model_path is None or not self.model_path.exists():
            raise FileNotFoundError(
                f"GGUF model file required for llamacpp backend; not found: {self.model_path}"
            )

        server_bin = _resolve_llama_server_bin(self.llama_server_bin)
        port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{port}/v1"

        cmd = [
            str(server_bin),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(self.ctx_size),
            "-t",
            str(self.threads),
            "-tb",
            str(os.cpu_count() or self.threads),
            "--no-ui",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # Wait for llama-server /health endpoint to become ready
        health_url = f"http://127.0.0.1:{port}/health"
        deadline = time.perf_counter() + 120.0
        with httpx.Client(timeout=2.0) as client:
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early with code {self._proc.returncode}")
                try:
                    r = client.get(health_url)
                    if r.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(0.25)

        self.close()
        raise TimeoutError("Timed out waiting for llama-server to start.")

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def analyze(self, op: OperationSpec, policy: EffectivePolicy, det_findings: list[Finding]) -> SLMCallResult:
        if self.backend == "mock":
            return self._mock_analyze(op, det_findings)

        if self.backend == "llamacpp" and self._proc is None:
            self.start()

        prompt = build_compact_prompt(op, policy, det_findings)
        schema = _build_output_schema(require_remediation=bool(det_findings))
        t0 = time.perf_counter()

        try:
            if self.backend == "ollama":
                raw_text, tps = self._call_ollama(prompt, schema)
            elif self.backend in {"openai", "llamacpp"}:
                raw_text, tps = self._call_openai_compat(prompt, schema)
            else:
                raise ValueError(f"Unsupported backend: {self.backend}")
        except Exception as exc:
            return SLMCallResult(
                output=None,
                latency_sec=round(time.perf_counter() - t0, 3),
                tokens_per_sec=None,
                raw_json_valid=False,
                error=str(exc),
            )

        latency = round(time.perf_counter() - t0, 3)

        try:
            parsed_json = json.loads(_extract_json_block(raw_text))
            for item in parsed_json.get("contextual_threats", []):
                if isinstance(item, dict) and isinstance(item.get("owasp_api"), str):
                    code = item["owasp_api"].split()[0]
                    item["owasp_api"] = OWASP_CODE_TO_FULL.get(code, item["owasp_api"])
            parsed_output = SLMAnalysisOutput.model_validate(parsed_json)
            return SLMCallResult(
                output=parsed_output,
                latency_sec=latency,
                tokens_per_sec=tps,
                raw_json_valid=True,
            )
        except Exception as exc:
            return SLMCallResult(
                output=None,
                latency_sec=latency,
                tokens_per_sec=tps,
                raw_json_valid=False,
                error=f"Invalid JSON/schema from model: {exc}",
            )

    def _call_ollama(self, user_prompt: str, schema: dict[str, Any]) -> tuple[str, float | None]:
        payload = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
                "num_predict": self.max_tokens,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        content = data.get("message", {}).get("content", "")
        eval_count = data.get("eval_count")
        eval_duration_ns = data.get("eval_duration")
        tps = None
        if eval_count and eval_duration_ns and eval_duration_ns > 0:
            tps = round(eval_count / (eval_duration_ns / 1e9), 2)
        return content, tps

    def _call_openai_compat(self, user_prompt: str, schema: dict[str, Any]) -> tuple[str, float | None]:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "repeat_penalty": 1.1,
            "cache_prompt": True,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "apim_threat_analysis",
                    "strict": True,
                    "schema": schema,
                },
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(f"{self.base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        elapsed = max(time.perf_counter() - t0, 1e-6)

        content = data["choices"][0]["message"]["content"]
        # Prefer llama.cpp's exact decode throughput if present
        timings = data.get("timings") or {}
        if timings.get("predicted_per_second"):
            tps = round(float(timings["predicted_per_second"]), 2)
        else:
            completion_tokens = data.get("usage", {}).get("completion_tokens")
            tps = round(completion_tokens / elapsed, 2) if completion_tokens else None
        return content, tps

    def _mock_analyze(self, op: OperationSpec, det_findings: list[Finding]) -> SLMCallResult:
        """Offline dry-run simulator to verify the pipeline without a running LLM server."""
        threats: list[SLMThreatItem] = []
        if op.sensitive_field_hints and det_findings:
            threats.append(
                SLMThreatItem(
                    title="Sensitive Data Exposure Risk Under Weak Gateway Controls",
                    severity=Severity.HIGH,
                    owasp_api="API3:2023 Broken Object Property Level Authorization",
                    description=(
                        f"Operation handles sensitive fields ({', '.join(op.sensitive_field_hints[:4])}) "
                        "while baseline APIM controls are incomplete."
                    ),
                    recommendation="Enforce JWT claim validation, schema filtering, and response field minimization.",
                )
            )

        remediation_xml = ""
        if det_findings:
            remediation_xml = (
                "<policies>\n"
                "  <inbound>\n"
                "    <base />\n"
                '    <validate-jwt header-name="Authorization" failed-validation-httpcode="401" '
                'require-expiration-time="true" require-signed-tokens="true">\n'
                '      <openid-config url="https://login.microsoftonline.com/{tenant}/v2.0/.well-known/openid-configuration" />\n'
                "      <audiences><audience>api://enterprise-api</audience></audiences>\n"
                "      <issuers><issuer>https://sts.windows.net/{tenant}/</issuer></issuers>\n"
                "    </validate-jwt>\n"
                '    <rate-limit-by-key calls="60" renewal-period="60" '
                'counter-key="@(context.Request.IpAddress)" />\n'
                '    <validate-content unspecified-content-type-action="prevent" max-size="102400" '
                'size-exceeded-action="prevent" errors-variable-name="validationErrors" />\n'
                "  </inbound>\n"
                "  <outbound>\n"
                "    <base />\n"
                '    <set-header name="X-Powered-By" exists-action="delete" />\n'
                '    <set-header name="X-AspNet-Version" exists-action="delete" />\n'
                "  </outbound>\n"
                "</policies>"
            )

        summary = (
            f"Detected {len(det_findings)} baseline issue(s) on {op.method} {op.path}; apply hardened inbound/outbound APIM policies."
            if det_findings
            else f"Operation {op.method} {op.path} appears well-hardened at the gateway layer."
        )

        return SLMCallResult(
            output=SLMAnalysisOutput(
                contextual_threats=threats,
                remediation_xml=remediation_xml,
                priority_summary=summary,
            ),
            latency_sec=0.01,
            tokens_per_sec=None,
            raw_json_valid=True,
        )
