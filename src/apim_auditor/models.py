from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class OperationSpec(BaseModel):
    operation_id: str
    method: str
    path: str
    summary: str = ""
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    security: list[dict[str, Any]] = Field(default_factory=list)
    path_params: list[str] = Field(default_factory=list)
    query_params: list[str] = Field(default_factory=list)
    header_params: list[str] = Field(default_factory=list)
    request_fields: list[str] = Field(default_factory=list)
    response_fields: list[str] = Field(default_factory=list)
    sensitive_field_hints: list[str] = Field(default_factory=list)
    has_request_body: bool = False
    allows_additional_properties: bool = False
    declared_security_scopes: list[str] = Field(default_factory=list)
    request_content_types: list[str] = Field(default_factory=list)


class EffectivePolicy(BaseModel):
    operation_id: str
    inbound_xml: str = "<inbound />"
    backend_xml: str = "<backend />"
    outbound_xml: str = "<outbound />"
    on_error_xml: str = "<on-error />"
    full_xml: str = "<policies><inbound /><backend /><outbound /><on-error /></policies>"
    sources: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    rule_id: str
    title: str
    severity: Severity
    owasp_api: str
    source: str = Field(description="'deterministic' or 'slm'")
    description: str
    evidence: str = ""
    recommendation: str = ""


class XMLValidationResult(BaseModel):
    is_well_formed: bool
    is_valid_apim_tags: bool
    unknown_tags: list[str] = Field(default_factory=list)
    error: str = ""


class SLMThreatItem(BaseModel):
    title: str
    severity: Severity
    owasp_api: str
    description: str
    recommendation: str


class SLMAnalysisOutput(BaseModel):
    contextual_threats: list[SLMThreatItem] = Field(default_factory=list)
    remediation_actions: list[str] = Field(default_factory=list)
    recommended_rate_limit_rpm: int = 60
    remediation_xml: str = ""
    priority_summary: str = ""


class OperationAuditResult(BaseModel):
    operation: OperationSpec
    policy_sources: list[str] = Field(default_factory=list)
    effective_policy_xml: str
    deterministic_findings: list[Finding] = Field(default_factory=list)
    slm_findings: list[Finding] = Field(default_factory=list)
    remediation_xml: str = ""
    remediation_validation: XMLValidationResult | None = None
    priority_summary: str = ""
    slm_latency_sec: float = 0.0
    slm_tokens_per_sec: float | None = None
    slm_raw_json_valid: bool = True
    slm_error: str = ""

    @property
    def all_findings(self) -> list[Finding]:
        return [*self.deterministic_findings, *self.slm_findings]


class AuditReport(BaseModel):
    api_title: str
    api_version: str
    model_name: str
    backend: str
    operations: list[OperationAuditResult] = Field(default_factory=list)
    total_duration_sec: float = 0.0
