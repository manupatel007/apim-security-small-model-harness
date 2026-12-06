from __future__ import annotations

import re
import xml.etree.ElementTree as ET

from .models import XMLValidationResult

# Official Azure API Management policy elements & child elements
VALID_APIM_TAGS = {
    # Root & sections
    "policies",
    "inbound",
    "backend",
    "outbound",
    "on-error",
    "base",
    # Access restriction & auth
    "validate-jwt",
    "validate-azure-ad-token",
    "validate-client-certificate",
    "authentication-basic",
    "authentication-certificate",
    "authentication-managed-identity",
    "check-header",
    "ip-filter",
    "rate-limit",
    "rate-limit-by-key",
    "quota",
    "quota-by-key",
    "cors",
    "limit-concurrency",
    # Validation
    "validate-content",
    "validate-parameters",
    "validate-headers",
    "validate-status-code",
    "validate-odata-request",
    "validate-graphql-request",
    "include-fragment",
    # Transformation & routing
    "set-backend-service",
    "set-header",
    "set-body",
    "set-method",
    "set-query-parameter",
    "set-status",
    "set-variable",
    "rewrite-uri",
    "find-and-replace",
    "mask-url",
    "redirect-content-urls",
    "xml-to-json",
    "json-to-xml",
    "xsl-transform",
    "jsonp",
    "forward-request",
    "send-request",
    "send-one-way-request",
    "return-response",
    "mock-response",
    # Control flow & caching & observability
    "choose",
    "when",
    "otherwise",
    "retry",
    "wait",
    "cache-lookup",
    "cache-store",
    "cache-lookup-value",
    "cache-store-value",
    "cache-remove-value",
    "log-to-eventhub",
    "trace",
    "emit-metric",
    "include-fragment",
    # Common child elements of valid APIM policies
    "openid-config",
    "audiences",
    "audience",
    "issuers",
    "issuer",
    "issuer-signing-keys",
    "decryption-keys",
    "key",
    "required-claims",
    "claim",
    "value",
    "allowed-origins",
    "origin",
    "allowed-methods",
    "method",
    "allowed-headers",
    "header",
    "expose-headers",
    "address",
    "address-range",
    "content",
    "headers",
    "parameter",
    "query",
    "path",
    "status-code",
    "metadata",
    "dimension",
    "backend-id",
    "client-application-ids",
    "application-id",
}

_CODE_FENCE_RE = re.compile(r"^```(?:xml)?\s*|\s*```$", re.IGNORECASE)


def clean_xml_snippet(raw_xml: str) -> str:
    text = raw_xml.strip()
    text = _CODE_FENCE_RE.sub("", text).strip()
    return text


# Required attributes for critical Azure APIM security tags
REQUIRED_TAG_ATTRS: dict[str, set[str]] = {
    "rate-limit-by-key": {"calls", "renewal-period", "counter-key"},
    "rate-limit": {"calls", "renewal-period"},
    "quota-by-key": {"counter-key", "renewal-period"},
    "set-header": {"name", "exists-action"},
    "validate-jwt": {"header-name"},
    "set-backend-service": set(),  # base-url or backend-id
}


def validate_apim_xml(raw_xml: str) -> XMLValidationResult:
    """Verify that an SLM-generated Azure APIM policy snippet is well-formed XML, uses valid APIM tags, and includes required attributes."""
    cleaned = clean_xml_snippet(raw_xml)
    if not cleaned:
        return XMLValidationResult(
            is_well_formed=False,
            is_valid_apim_tags=False,
            error="Empty XML snippet.",
        )

    # Wrap snippet if the model returned bare policy elements without <policies> root
    wrapped = cleaned
    if not cleaned.lstrip().startswith("<policies"):
        wrapped = f"<policies>{cleaned}</policies>"

    try:
        root = ET.fromstring(wrapped)
    except ET.ParseError as exc:
        return XMLValidationResult(
            is_well_formed=False,
            is_valid_apim_tags=False,
            error=f"XML parse error: {exc}",
        )

    unknown = sorted({elem.tag for elem in root.iter() if elem.tag not in VALID_APIM_TAGS})
    attr_errors: list[str] = []
    for elem in root.iter():
        req_attrs = REQUIRED_TAG_ATTRS.get(elem.tag)
        if req_attrs:
            missing = sorted(req_attrs - set(elem.attrib.keys()))
            if missing:
                attr_errors.append(f"<{elem.tag}> missing required attrs: {', '.join(missing)}")
        if elem.tag == "set-backend-service" and not ({"base-url", "backend-id"} & set(elem.attrib.keys())):
            attr_errors.append("<set-backend-service> requires 'base-url' or 'backend-id'")

    all_errors: list[str] = []
    if unknown:
        all_errors.append(f"Unknown Azure APIM tags: {', '.join(unknown)}")
    all_errors.extend(attr_errors)

    return XMLValidationResult(
        is_well_formed=True,
        is_valid_apim_tags=len(all_errors) == 0,
        unknown_tags=unknown,
        error="; ".join(all_errors),
    )
