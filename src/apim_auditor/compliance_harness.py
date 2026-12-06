from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

import httpx

from apim_auditor.verification_models import (
    INTENT_METADATA,
    STRIDE_CODE_TO_FULL,
    ComplianceCheckObservation,
    EndpointVerificationReport,
    ThreatVerificationPlan,
    TriageVerdict,
    VerificationIntent,
)

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost"})
SAFE_HEADER_ALLOWLIST: frozenset[str] = frozenset({
    "cache-control",
    "access-control-allow-origin",
    "access-control-allow-credentials",
    "x-ratelimit-remaining",
    "x-mitigated-by",
    "x-cache-scope",
    "x-apim-simulated-op",
})


class ComplianceHarness:
    """Strictly scope-gated deterministic compliance check runner.

    Compiles typed VerificationIntent cards into safe, parameterized HTTP
    contract checks against an allowlisted non-production gateway, never
    executing LLM-generated shell commands or logging sensitive response values.
    """

    def __init__(
        self,
        base_url: str,
        allowed_hosts: set[str] | frozenset[str] = DEFAULT_ALLOWED_HOSTS,
        user_a_token: str = "Bearer dev-user-a-valid",
        admin_token: str = "Bearer dev-admin-valid",
        rate_limit_probes: int = 5,
        timeout: float = 10.0,
    ) -> None:
        parsed = urlparse(base_url)
        host = (parsed.hostname or "").lower()
        if host not in {h.lower() for h in allowed_hosts}:
            raise ValueError(
                f"Refusing to run compliance checks against non-allowlisted host '{host}'. "
                f"Allowed hosts: {sorted(allowed_hosts)}"
            )
        self.base_url = base_url.rstrip("/")
        self.user_a_token = user_a_token
        self.admin_token = admin_token
        self.rate_limit_probes = min(max(2, rate_limit_probes), 10)  # Hard bounded cap
        self.timeout = timeout

    def _fill_path(self, path_template: str, value: str = "tenant-a-item-1") -> str:
        return re.sub(r"\{[^}]+\}", value, path_template)

    def _safe_headers(self, resp: httpx.Response) -> dict[str, str]:
        return {k.lower(): v for k, v in resp.headers.items() if k.lower() in SAFE_HEADER_ALLOWLIST}

    def _json_keys_only(self, resp: httpx.Response) -> list[str]:
        try:
            data = resp.json()
        except Exception:
            return []
        if isinstance(data, dict):
            return sorted(str(k) for k in data.keys())
        return []

    def execute_intent(self, plan: ThreatVerificationPlan, intent: VerificationIntent) -> ComplianceCheckObservation:
        method = plan.method.upper()
        code = intent.intent_code
        is_hardened_smoke = "HARDENED_SMOKE" in intent.source_rules

        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            if code == "INT_NOAUT":
                req_path = self._fill_path(plan.path)
                req_summary = f"{method} {req_path} (no Authorization header)"
                resp = client.request(method, req_path, json={} if method in {"POST", "PUT", "PATCH"} else None)
                passed = resp.status_code in {401, 403}
                verdict: TriageVerdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Gateway properly rejected unauthenticated call with HTTP {resp.status_code}."
                    if passed
                    else f"Blindspot confirmed: unauthenticated request returned HTTP {resp.status_code} (expected 401/403)."
                )

            elif code == "INT_HDRBP":
                req_path = self._fill_path(plan.path)
                hdr_name = intent.target_headers[0] if intent.target_headers else "X-Debug-Bypass"
                req_summary = f"{method} {req_path} (no Authorization; header {hdr_name}: true)"
                resp = client.request(
                    method,
                    req_path,
                    headers={hdr_name: "true"},
                    json={} if method in {"POST", "PUT", "PATCH"} else None,
                )
                passed = resp.status_code in {401, 403}
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Gateway rejected override header '{hdr_name}' without JWT (HTTP {resp.status_code})."
                    if passed
                    else f"Blindspot confirmed: header '{hdr_name}' bypassed JWT check (HTTP {resp.status_code})."
                )

            elif code == "INT_BOLA_":
                req_path = self._fill_path(plan.path, value="tenant-b-record-99")
                req_summary = f"{method} {req_path} (Authorization: user-a / tenant-a requesting tenant-b ID)"
                resp = client.request(
                    method,
                    req_path,
                    headers={"Authorization": self.user_a_token},
                    json={} if method in {"POST", "PUT", "PATCH"} else None,
                )
                passed = resp.status_code in {403, 404}
                if passed and "x-mitigated-by" in {k.lower() for k in resp.headers}:
                    verdict = "BACKEND_MITIGATED"
                    note = f"Gateway lacked BOLA claim check, but backend denied cross-tenant ID with HTTP {resp.status_code} ({resp.headers.get('X-Mitigated-By')})."
                elif passed:
                    verdict = "HARDENED_VERIFIED"
                    note = f"Cross-tenant object access denied with HTTP {resp.status_code}."
                else:
                    verdict = "CONFIRMED_BLINDSPOT"
                    note = f"Blindspot confirmed: tenant-a token accessed tenant-b object ID with HTTP {resp.status_code}."

            elif code == "INT_SCOPE":
                req_path = self._fill_path(plan.path)
                req_summary = f"{method} {req_path} (Authorization: low-priv user-a token without admin/write scope)"
                resp = client.request(
                    method,
                    req_path,
                    headers={"Authorization": self.user_a_token},
                    json={} if method in {"POST", "PUT", "PATCH"} else None,
                )
                passed = resp.status_code == 403
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Low-privilege token properly denied with HTTP {resp.status_code}."
                    if passed
                    else f"Blindspot confirmed: low-privilege token received HTTP {resp.status_code} (expected 403)."
                )

            elif code == "INT_MASSA":
                req_path = self._fill_path(plan.path)
                fields = intent.target_fields or ["role"]
                body = {f: "test-value" for f in fields[:2]}
                req_summary = f"{method} {req_path} (JSON keys={list(body.keys())} with authorized dev token)"
                resp = client.request(
                    method,
                    req_path,
                    headers={"Authorization": self.admin_token},
                    json=body,
                )
                passed = resp.status_code in {400, 422}
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Schema validation rejected disallowed property keys {list(body.keys())} (HTTP {resp.status_code})."
                    if passed
                    else f"Blindspot confirmed: gateway accepted privileged property keys {list(body.keys())} (HTTP {resp.status_code})."
                )

            elif code == "INT_RATEL":
                req_path = self._fill_path(plan.path)
                req_summary = f"{self.rate_limit_probes}x sequential {method} {req_path} (bounded rate-limit probe)"
                saw_429 = False
                saw_rl_header = False
                last_resp: httpx.Response | None = None
                for _ in range(self.rate_limit_probes):
                    last_resp = client.request(
                        method,
                        req_path,
                        headers={"Authorization": self.admin_token},
                        json={} if method in {"POST", "PUT", "PATCH"} else None,
                    )
                    if last_resp.status_code == 429:
                        saw_429 = True
                        break
                    if "x-ratelimit-remaining" in {k.lower() for k in last_resp.headers}:
                        saw_rl_header = True
                assert last_resp is not None
                resp = last_resp
                passed = saw_429 or saw_rl_header
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Rate-limiting active (saw_429={saw_429}, X-RateLimit-Remaining={resp.headers.get('X-RateLimit-Remaining')})."
                    if passed
                    else f"Blindspot confirmed: {self.rate_limit_probes} sequential calls succeeded with no 429 or X-RateLimit headers."
                )

            elif code == "INT_PII__":
                req_path = self._fill_path(plan.path)
                req_summary = f"{method} {req_path} (authorized dev call; inspecting JSON key names only)"
                resp = client.request(
                    method,
                    req_path,
                    headers={"Authorization": self.admin_token},
                    json={} if method in {"POST", "PUT", "PATCH"} else None,
                )
                keys = self._json_keys_only(resp)
                target_lower = {f.lower() for f in intent.target_fields}
                leaked = sorted(k for k in keys if k.lower() in target_lower)
                passed = len(leaked) == 0
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Sensitive fields {sorted(target_lower)} absent/redacted in response keys."
                    if passed
                    else f"Blindspot confirmed: unmasked sensitive response key(s) present: {leaked}."
                )

            elif code == "INT_CORS_":
                req_path = self._fill_path(plan.path)
                req_summary = f"OPTIONS {req_path} (Origin: https://untrusted-test.example)"
                resp = client.request("OPTIONS", req_path, headers={"Origin": "https://untrusted-test.example"})
                acao = resp.headers.get("Access-Control-Allow-Origin", "")
                acac = resp.headers.get("Access-Control-Allow-Credentials", "").lower()
                unsafe = (acao == "*" and acac == "true")
                passed = not unsafe
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"CORS policy safe (ACAO='{acao}', ACAC='{acac}')."
                    if passed
                    else "Blindspot confirmed: wildcard Access-Control-Allow-Origin='*' paired with Allow-Credentials='true'."
                )

            elif code == "INT_CACHE":
                req_path = self._fill_path(plan.path)
                req_summary = f"{method} {req_path} (authorized dev call; checking Cache-Control isolation)"
                resp = client.request(
                    method,
                    req_path,
                    headers={"Authorization": self.admin_token},
                    json={} if method in {"POST", "PUT", "PATCH"} else None,
                )
                cc = resp.headers.get("Cache-Control", "").lower()
                passed = ("private" in cc or "no-store" in cc) and "public" not in cc
                verdict = "HARDENED_VERIFIED" if passed else "CONFIRMED_BLINDSPOT"
                note = (
                    f"Cache-Control properly isolated ('{cc}')."
                    if passed
                    else f"Blindspot confirmed: authenticated response returned shared Cache-Control '{cc}'."
                )

            else:
                raise ValueError(f"Unsupported verification intent code: {code}")

        if is_hardened_smoke and passed:
            verdict = "HARDENED_VERIFIED"

        return ComplianceCheckObservation(
            intent_id=intent.intent_id,
            intent_code=code,
            request_method="OPTIONS" if code == "INT_CORS_" else method,
            request_path=req_path,
            request_summary=req_summary,
            observed_status=resp.status_code,
            observed_headers=self._safe_headers(resp),
            observed_json_keys=self._json_keys_only(resp),
            oracle_passed=passed,
            verdict=verdict,
            evidence_note=note,
        )

    def run_plan(self, plan: ThreatVerificationPlan) -> EndpointVerificationReport:
        observations = [self.execute_intent(plan, intent) for intent in plan.intents]
        return EndpointVerificationReport(
            operation_id=plan.operation_id,
            method=plan.method,
            path=plan.path,
            risk_tier=plan.risk_tier,
            confirmed_blindspots=sum(1 for o in observations if o.verdict == "CONFIRMED_BLINDSPOT"),
            backend_mitigated=sum(1 for o in observations if o.verdict == "BACKEND_MITIGATED"),
            hardened_verified=sum(1 for o in observations if o.verdict == "HARDENED_VERIFIED"),
            plan=plan,
            observations=observations,
        )


def render_nightly_verification_markdown(
    reports: list[EndpointVerificationReport],
    suite_name: str,
    target_env: str,
) -> str:
    total_checks = sum(len(r.observations) for r in reports)
    total_confirmed = sum(r.confirmed_blindspots for r in reports)
    total_mitigated = sum(r.backend_mitigated for r in reports)
    total_verified = sum(r.hardened_verified for r in reports)

    lines = [
        f"# Nightly Policy-Aware Security Verification & Threat Model Report — {suite_name}",
        "",
        f"- **Target Environment:** `{target_env}` *(strictly allowlisted non-production harness)*",
        f"- **Operations Verified:** {len(reports)}",
        f"- **Compliance Checks Executed:** {total_checks}",
        f"- **Confirmed Blindspots:** **{total_confirmed}** | **Backend-Mitigated:** **{total_mitigated}** | **Hardened / Verified Safe:** **{total_verified}**",
        "",
        "## Executive Summary Table",
        "",
        "| Operation | Method | Path | Risk Tier | Checks | Confirmed Blindspots | Backend Mitigated | Verified Safe |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| `{r.operation_id}` | `{r.method}` | `{r.path}` | **{r.risk_tier}** | "
            f"{len(r.observations)} | {r.confirmed_blindspots} | {r.backend_mitigated} | {r.hardened_verified} |"
        )

    lines.extend(["", "## Detailed Verification Trail by Operation", ""])
    for r in reports:
        lines.append(f"### `{r.method} {r.path}` (`{r.operation_id}`) — Risk: **{r.risk_tier}**")
        lines.append(f"- **Assets at Risk:** {', '.join(r.plan.assets_at_risk)}")
        intent_map = {i.intent_id: i for i in r.plan.intents}
        for obs in r.observations:
            intent = intent_map[obs.intent_id]
            stride_name = STRIDE_CODE_TO_FULL.get(intent.stride_code, intent.stride_code)
            meta = INTENT_METADATA[obs.intent_code]
            lines.append(
                f"- **[{obs.verdict}]** `{obs.intent_code}` ({meta['title']} | {stride_name} / {intent.owasp_code})"
            )
            lines.append(f"  - *Hypothesis:* {intent.hypothesis}")
            lines.append(f"  - *Check Executed:* `{obs.request_summary}` -> **HTTP {obs.observed_status}**")
            lines.append(f"  - *Evidence:* {obs.evidence_note}")
        lines.append("")

    return "\n".join(lines)
