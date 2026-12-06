from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from apim_auditor.models import EffectivePolicy, OperationSpec
from apim_auditor.verification_models import (
    PRIVILEGED_REQ_TOKENS,
    SENSITIVE_RESP_TOKENS,
    _extract_conditional_headers,
    _leaf_field,
)

# Synthetic dev-only bearer tokens accepted by the local loopback mock gateway
DEV_TOKENS: dict[str, dict[str, Any]] = {
    "Bearer dev-user-a-valid": {
        "sub": "user-a",
        "tid": "tenant-a",
        "roles": ["user"],
        "scp": ["read"],
    },
    "Bearer dev-admin-valid": {
        "sub": "admin-1",
        "tid": "tenant-a",
        "roles": ["admin", "ops"],
        "scp": ["read", "write", "admin", "ledger.write", "invoices.read"],
    },
}


class MockAPIMGateway:
    """Strictly local loopback (127.0.0.1) policy-simulating APIM test server.

    Simulates Azure APIM gateway enforcement directly from each operation's
    OpenAPI spec + resolved APIM XML policy, enabling safe closed-loop
    compliance verification and Phase-2 verifiable-reward RL/ORPO training.
    """

    def __init__(
        self,
        operations: list[OperationSpec],
        policies: dict[str, EffectivePolicy],
        backend_mitigated_ops: set[str] | None = None,
        rate_limit_burst_cap: int = 3,
    ) -> None:
        self.operations = operations
        self.policies = policies
        self.backend_mitigated_ops = backend_mitigated_ops or set()
        self.rate_limit_burst_cap = rate_limit_burst_cap
        self._route_table: list[tuple[str, re.Pattern[str], OperationSpec]] = []
        self._request_counts: dict[str, int] = {}
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        for op in operations:
            # Convert OpenAPI /v2/customers/{customerId} -> regex with named groups
            pattern_str = "^" + re.sub(r"\{([^}]+)\}", r"(?P<\1>[^/]+)", op.path) + "$"
            self._route_table.append((op.method.upper(), re.compile(pattern_str), op))

    @property
    def base_url(self) -> str:
        assert self._server is not None
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> str:
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _dispatch(self, method: str) -> None:
                parsed = urlparse(self.path)
                path_only = parsed.path
                content_len = int(self.headers.get("Content-Length", "0") or "0")
                raw_body = self.rfile.read(content_len) if content_len > 0 else b""
                req_headers = {k.lower(): v for k, v in self.headers.items()}
                status, resp_headers, resp_body = gateway.handle_request(method, path_only, req_headers, raw_body)
                encoded = json.dumps(resp_body).encode("utf-8") if resp_body is not None else b""
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for hk, hv in resp_headers.items():
                    self.send_header(hk, hv)
                self.end_headers()
                if encoded:
                    self.wfile.write(encoded)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_PATCH(self) -> None:
                self._dispatch("PATCH")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

            def do_OPTIONS(self) -> None:
                self._dispatch("OPTIONS")

        # Hard-locked to 127.0.0.1 loopback only
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    def __enter__(self) -> MockAPIMGateway:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def reset_counters(self) -> None:
        with self._lock:
            self._request_counts.clear()

    def _match_route(self, method: str, path: str) -> tuple[OperationSpec | None, dict[str, str]]:
        # For OPTIONS preflight, match any operation on the same path
        for m, regex, op in self._route_table:
            if method == "OPTIONS" or m == method:
                hit = regex.match(path)
                if hit:
                    return op, hit.groupdict()
        return None, {}

    def handle_request(
        self,
        method: str,
        path: str,
        headers: dict[str, str],
        raw_body: bytes,
    ) -> tuple[int, dict[str, str], dict[str, Any] | None]:
        op, path_params = self._match_route(method, path)
        if op is None:
            return 404, {}, {"error": "route_not_found"}

        pol = self.policies[op.operation_id]
        xml = pol.full_xml
        xml_lower = xml.lower()
        resp_headers: dict[str, str] = {"X-APIM-Simulated-Op": op.operation_id}

        # 1. CORS handling
        has_wildcard_cors = "<cors" in xml_lower and "<origin>*</origin>" in xml_lower
        has_cors_creds = 'allow-credentials="true"' in xml_lower
        origin = headers.get("origin")
        if origin:
            if has_wildcard_cors and has_cors_creds:
                resp_headers["Access-Control-Allow-Origin"] = "*"
                resp_headers["Access-Control-Allow-Credentials"] = "true"
            elif has_wildcard_cors:
                resp_headers["Access-Control-Allow-Origin"] = "*"
            else:
                resp_headers["Access-Control-Allow-Origin"] = "https://portal.contoso.internal"
        if method == "OPTIONS":
            return 204, resp_headers, None

        # 2. Rate-limit simulation
        has_rate_limit = any(tag in xml_lower for tag in ("<rate-limit", "<rate-limit-by-key", "<quota-by-key"))
        if has_rate_limit:
            with self._lock:
                cnt = self._request_counts.get(op.operation_id, 0) + 1
                self._request_counts[op.operation_id] = cnt
            remaining = max(0, self.rate_limit_burst_cap - cnt)
            resp_headers["X-RateLimit-Remaining"] = str(remaining)
            if cnt > self.rate_limit_burst_cap:
                return 429, resp_headers, {"error": "rate_limit_exceeded"}

        # 3. Authentication + conditional <choose> bypass simulation
        has_auth = any(
            tag in xml_lower
            for tag in ("<validate-jwt", "<validate-azure-ad-token", "<authentication-certificate")
        )
        bypass_headers = [h.lower() for h in _extract_conditional_headers(xml)]
        cond_bypass_triggered = (
            has_auth
            and "<choose" in xml_lower
            and any(bh in headers for bh in bypass_headers)
        )
        auth_header = headers.get("authorization", "")
        caller = DEV_TOKENS.get(auth_header)

        if has_auth and not cond_bypass_triggered:
            # Accept mTLS simulated header when <authentication-certificate> is present
            mtls_ok = "<authentication-certificate" in xml_lower and headers.get("x-ms-client-cert-valid") == "true"
            if caller is None and not mtls_ok:
                return 401, resp_headers, {"error": "unauthorized"}

        # 4. Scope / Role enforcement simulation
        enforces_scope_or_role = (
            "<required-claims" in xml_lower
            or "ip-filter" in xml_lower
            or any(tok in xml_lower for tok in ('claim name="scp"', 'claim name="roles"', 'claims.get', "admin"))
        )
        if caller is not None and enforces_scope_or_role:
            # Low-priv user-a lacks write/admin scopes
            is_low_priv = "admin" not in caller["roles"]
            requires_elevated = bool(op.declared_security_scopes) or any(
                seg in op.path.lower() for seg in ("/admin", "/management", "/internal", "/ledger")
            )
            if is_low_priv and requires_elevated:
                return 403, resp_headers, {"error": "insufficient_scope"}

        # 5. BOLA / Object ownership simulation
        has_bola_check = (
            "matchedparameters" in xml_lower
            or ("tid" in xml_lower and "tenant" in xml_lower)
            or ("sub" in xml_lower and "claims" in xml_lower and "<when" in xml_lower)
        )
        cross_tenant_requested = any("tenant-b" in v.lower() or "user-b" in v.lower() for v in path_params.values())
        if cross_tenant_requested and caller is not None and caller["tid"] == "tenant-a":
            if has_bola_check:
                return 403, resp_headers, {"error": "forbidden_object_owner"}
            if op.operation_id in self.backend_mitigated_ops:
                resp_headers["X-Mitigated-By"] = "backend-object-rbac"
                return 403, resp_headers, {"error": "backend_forbidden"}

        # 6. Schema / Mass-Assignment validation simulation
        has_schema_validation = "<validate-content" in xml_lower
        if raw_body and method in {"POST", "PUT", "PATCH"}:
            try:
                body_json = json.loads(raw_body.decode("utf-8"))
            except Exception:
                body_json = {}
            if isinstance(body_json, dict) and has_schema_validation:
                for key in body_json:
                    if any(tok in key.lower() for tok in PRIVILEGED_REQ_TOKENS):
                        return 400, resp_headers, {"error": "disallowed_property", "field": key}

        # 7. Cache header simulation
        has_unsafe_cache = (
            "<cache-store" in xml_lower
            and "authorization" not in xml_lower.split("<cache-lookup", 1)[-1].lower()
            and "vary-by-header" not in xml_lower
            and "private" not in xml_lower
        )
        if has_unsafe_cache:
            resp_headers["Cache-Control"] = "public, max-age=300"
            resp_headers["X-Cache-Scope"] = "shared"
        else:
            resp_headers["Cache-Control"] = "private, no-store"

        # 8. Outbound PII redaction simulation (synthetic keys only, never real data)
        masks_pii = "<set-body" in xml_lower and any(
            m in xml_lower for m in ("mask", "redact", "remove", "delete", "***")
        )
        payload: dict[str, Any] = {"status": "ok"}
        for rf in op.response_fields[:12]:
            leaf = _leaf_field(rf)
            if not leaf:
                continue
            is_pii = any(tok in leaf.lower() for tok in SENSITIVE_RESP_TOKENS)
            if is_pii and masks_pii:
                continue  # Masked/stripped at gateway
            payload[leaf] = "<synthetic-sample>"

        return 200, resp_headers, payload
