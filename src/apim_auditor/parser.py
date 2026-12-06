from __future__ import annotations

import copy
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import yaml

from .models import EffectivePolicy, OperationSpec

HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options"}

SENSITIVE_KEYWORDS = (
    "password",
    "passwd",
    "secret",
    "token",
    "apikey",
    "api_key",
    "ssn",
    "social_security",
    "credit_card",
    "card_number",
    "cvv",
    "iban",
    "routing_number",
    "account_number",
    "balance",
    "amount",
    "salary",
    "email",
    "phone",
    "address",
    "dob",
    "birth",
    "role",
    "permission",
    "is_admin",
    "isadmin",
    "privilege",
    "tenant",
)

SECTIONS = ("inbound", "backend", "outbound", "on-error")


def _resolve_ref(spec: dict[str, Any], obj: Any, seen: set[str] | None = None) -> Any:
    """Recursively resolve local JSON Pointer $ref references with cycle protection."""
    if seen is None:
        seen = set()

    if isinstance(obj, dict):
        if "$ref" in obj and isinstance(obj["$ref"], str):
            ref = obj["$ref"]
            if ref in seen or not ref.startswith("#/"):
                return obj
            seen_next = seen | {ref}
            target: Any = spec
            for part in ref[2:].split("/"):
                part = part.replace("~1", "/").replace("~0", "~")
                if isinstance(target, dict) and part in target:
                    target = target[part]
                else:
                    return obj
            return _resolve_ref(spec, target, seen_next)
        return {k: _resolve_ref(spec, v, seen) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_ref(spec, item, seen) for item in obj]
    return obj


def _extract_schema_fields(schema: dict[str, Any] | None, prefix: str = "", depth: int = 0) -> list[str]:
    if not isinstance(schema, dict) or depth > 4:
        return []

    fields: list[str] = []
    schema_type = schema.get("type")

    if "allOf" in schema and isinstance(schema["allOf"], list):
        for sub in schema["allOf"]:
            fields.extend(_extract_schema_fields(sub, prefix, depth + 1))

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        for sub in schema["oneOf"]:
            fields.extend(_extract_schema_fields(sub, prefix, depth + 1))

    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        for sub in schema["anyOf"]:
            fields.extend(_extract_schema_fields(sub, prefix, depth + 1))

    props = schema.get("properties")
    if isinstance(props, dict):
        for prop_name, prop_schema in props.items():
            full_name = f"{prefix}.{prop_name}" if prefix else prop_name
            prop_type = prop_schema.get("type", "object") if isinstance(prop_schema, dict) else "any"
            fields.append(f"{full_name}:{prop_type}")
            if isinstance(prop_schema, dict):
                if prop_schema.get("type") == "object" or "properties" in prop_schema:
                    fields.extend(_extract_schema_fields(prop_schema, full_name, depth + 1))
                elif prop_schema.get("type") == "array" and isinstance(prop_schema.get("items"), dict):
                    fields.extend(_extract_schema_fields(prop_schema["items"], f"{full_name}[]", depth + 1))
    elif schema_type == "array" and isinstance(schema.get("items"), dict):
        fields.extend(_extract_schema_fields(schema["items"], f"{prefix}[]" if prefix else "[]", depth + 1))

    # Deduplicate while preserving order
    return list(dict.fromkeys(fields))


def _schema_allows_additional_properties(schema: dict[str, Any] | None, depth: int = 0) -> bool:
    if not isinstance(schema, dict) or depth > 4:
        return False
    if schema.get("additionalProperties") is True:
        return True
    for comb in ("allOf", "oneOf", "anyOf"):
        subs = schema.get(comb)
        if isinstance(subs, list):
            for sub in subs:
                if _schema_allows_additional_properties(sub, depth + 1):
                    return True
    props = schema.get("properties")
    if isinstance(props, dict):
        for prop_schema in props.values():
            if _schema_allows_additional_properties(prop_schema, depth + 1):
                return True
    return False


def _find_sensitive_hints(fields: list[str], path: str) -> list[str]:
    hints: list[str] = []
    candidates = [*fields, path]
    for item in candidates:
        lower = item.lower()
        for kw in SENSITIVE_KEYWORDS:
            if kw in lower:
                hints.append(item)
                break
    return list(dict.fromkeys(hints))


def _make_operation_id(method: str, path: str, explicit_id: str | None) -> str:
    if explicit_id:
        return explicit_id
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", path.strip("/")).strip("_") or "root"
    return f"{method.lower()}_{slug}"


def parse_openapi(spec_path: str | Path) -> tuple[str, str, list[OperationSpec]]:
    """Parse OpenAPI 3.x YAML/JSON file into compact per-operation slices."""
    path = Path(spec_path)
    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        spec = json.loads(raw_text)
    else:
        spec = yaml.safe_load(raw_text)

    if not isinstance(spec, dict):
        raise ValueError(f"Invalid OpenAPI specification in {path}")

    info = spec.get("info", {}) or {}
    api_title = str(info.get("title", path.stem))
    api_version = str(info.get("version", "0.0.0"))
    global_security = spec.get("security", []) or []

    operations: list[OperationSpec] = []
    paths_obj = spec.get("paths", {}) or {}

    for route_path, path_item in paths_obj.items():
        if not isinstance(path_item, dict):
            continue
        path_item_resolved = _resolve_ref(spec, path_item)
        shared_params = path_item_resolved.get("parameters", []) or []

        for method, op_obj in path_item_resolved.items():
            if method.lower() not in HTTP_METHODS or not isinstance(op_obj, dict):
                continue

            op_id = _make_operation_id(method, route_path, op_obj.get("operationId"))
            params = [*shared_params, *(op_obj.get("parameters", []) or [])]

            path_params: list[str] = []
            query_params: list[str] = []
            header_params: list[str] = []

            for p in params:
                if not isinstance(p, dict):
                    continue
                p_name = str(p.get("name", ""))
                p_in = str(p.get("in", "")).lower()
                if not p_name:
                    continue
                if p_in == "path":
                    path_params.append(p_name)
                elif p_in == "query":
                    query_params.append(p_name)
                elif p_in == "header":
                    header_params.append(p_name)

            # Extract path params from route template even if omitted from parameters list
            for template_param in re.findall(r"\{([^}]+)\}", route_path):
                if template_param not in path_params:
                    path_params.append(template_param)

            req_body = op_obj.get("requestBody")
            has_request_body = isinstance(req_body, dict)
            request_fields: list[str] = []
            allows_additional_props = False
            request_content_types: list[str] = []
            if has_request_body:
                content = req_body.get("content", {}) or {}
                request_content_types = [str(ct) for ct in content.keys()]
                for media_obj in content.values():
                    if isinstance(media_obj, dict) and isinstance(media_obj.get("schema"), dict):
                        request_fields.extend(_extract_schema_fields(media_obj["schema"]))
                        if _schema_allows_additional_properties(media_obj["schema"]):
                            allows_additional_props = True

            response_fields: list[str] = []
            responses = op_obj.get("responses", {}) or {}
            for status_code, resp_obj in responses.items():
                if not str(status_code).startswith("2") or not isinstance(resp_obj, dict):
                    continue
                content = resp_obj.get("content", {}) or {}
                for media_obj in content.values():
                    if isinstance(media_obj, dict) and isinstance(media_obj.get("schema"), dict):
                        response_fields.extend(_extract_schema_fields(media_obj["schema"]))

            request_fields = list(dict.fromkeys(request_fields))
            response_fields = list(dict.fromkeys(response_fields))
            sensitive_hints = _find_sensitive_hints([*request_fields, *response_fields, *query_params], route_path)

            op_security = op_obj.get("security")
            effective_security = global_security if op_security is None else op_security
            declared_scopes: list[str] = []
            if isinstance(effective_security, list):
                for sec_req in effective_security:
                    if isinstance(sec_req, dict):
                        for scopes in sec_req.values():
                            if isinstance(scopes, list):
                                for sc in scopes:
                                    if isinstance(sc, str) and sc not in declared_scopes:
                                        declared_scopes.append(sc)

            operations.append(
                OperationSpec(
                    operation_id=op_id,
                    method=method.upper(),
                    path=route_path,
                    summary=str(op_obj.get("summary", "") or ""),
                    description=str(op_obj.get("description", "") or ""),
                    tags=[str(t) for t in (op_obj.get("tags", []) or [])],
                    security=effective_security if isinstance(effective_security, list) else [],
                    path_params=path_params,
                    query_params=query_params,
                    header_params=header_params,
                    request_fields=request_fields[:40],
                    response_fields=response_fields[:40],
                    sensitive_field_hints=sensitive_hints[:25],
                    has_request_body=has_request_body,
                    allows_additional_properties=allows_additional_props,
                    declared_security_scopes=declared_scopes,
                    request_content_types=request_content_types,
                )
            )

    return api_title, api_version, operations


def _parse_policy_xml(xml_text: str) -> ET.Element:
    return ET.fromstring(xml_text.strip())


def _merge_section(parent_section: ET.Element | None, child_section: ET.Element | None, tag: str) -> ET.Element:
    """Resolve Azure APIM <base /> inheritance for a single section."""
    if child_section is None:
        return copy.deepcopy(parent_section) if parent_section is not None else ET.Element(tag)

    merged = ET.Element(tag)
    parent_children = list(parent_section) if parent_section is not None else []

    for elem in child_section:
        if elem.tag == "base":
            for p_child in parent_children:
                merged.append(copy.deepcopy(p_child))
        else:
            merged.append(copy.deepcopy(elem))
    return merged


def _pretty_xml(elem: ET.Element) -> str:
    ET.indent(elem, space="  ")
    return ET.tostring(elem, encoding="unicode")


def _expand_fragments(
    elem: ET.Element,
    fragments_dir: Path,
    sources: list[str],
    seen: set[str] | None = None,
) -> ET.Element:
    """Recursively expand Azure APIM <include-fragment fragment-id='...' /> tags."""
    if seen is None:
        seen = set()
    new_elem = ET.Element(elem.tag, elem.attrib)
    new_elem.text = elem.text
    new_elem.tail = elem.tail

    for child in elem:
        if child.tag == "include-fragment":
            frag_id = child.attrib.get("fragment-id", "").strip()
            frag_path = fragments_dir / f"{frag_id}.xml"
            if frag_id and frag_id not in seen and frag_path.exists():
                frag_root = _parse_policy_xml(frag_path.read_text(encoding="utf-8"))
                src_label = f"fragment:{frag_id}.xml"
                if src_label not in sources:
                    sources.append(src_label)
                for frag_child in frag_root:
                    expanded = _expand_fragments(frag_child, fragments_dir, sources, seen | {frag_id})
                    new_elem.append(expanded)
            else:
                new_elem.append(copy.deepcopy(child))
        else:
            new_elem.append(_expand_fragments(child, fragments_dir, sources, seen))
    return new_elem


def resolve_effective_policy(operation_id: str, policy_dir: str | Path) -> EffectivePolicy:
    """Flatten Azure APIM policy hierarchy: global -> product -> api -> operations/<operation_id>.xml + fragments."""
    base_dir = Path(policy_dir)
    fragments_dir = base_dir / "fragments"
    scope_candidates = [
        ("global", base_dir / "global.xml"),
        ("product", base_dir / "product.xml"),
        ("api", base_dir / "api.xml"),
        ("operation", base_dir / "operations" / f"{operation_id}.xml"),
    ]

    effective_sections: dict[str, ET.Element] = {s: ET.Element(s) for s in SECTIONS}
    sources: list[str] = []

    for scope_name, file_path in scope_candidates:
        if not file_path.exists():
            continue
        root = _parse_policy_xml(file_path.read_text(encoding="utf-8"))
        sources.append(f"{scope_name}:{file_path.name}")
        for section_name in SECTIONS:
            child_sec = root.find(section_name)
            effective_sections[section_name] = _merge_section(
                effective_sections[section_name], child_sec, section_name
            )

    if fragments_dir.exists():
        for section_name in SECTIONS:
            effective_sections[section_name] = _expand_fragments(
                effective_sections[section_name], fragments_dir, sources
            )

    policies_root = ET.Element("policies")
    for section_name in SECTIONS:
        policies_root.append(effective_sections[section_name])

    return EffectivePolicy(
        operation_id=operation_id,
        inbound_xml=_pretty_xml(effective_sections["inbound"]),
        backend_xml=_pretty_xml(effective_sections["backend"]),
        outbound_xml=_pretty_xml(effective_sections["outbound"]),
        on_error_xml=_pretty_xml(effective_sections["on-error"]),
        full_xml=_pretty_xml(policies_root),
        sources=sources,
    )
