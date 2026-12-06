from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apim_auditor.compliance_harness import ComplianceHarness, render_nightly_verification_markdown
from apim_auditor.mock_apim import MockAPIMGateway
from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.rules import run_deterministic_rules
from apim_auditor.verification_models import build_verification_plan
from eval.llm_judge_arena import parse_audit_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase-1 Nightly Policy-Aware Compliance Verification Runner")
    parser.add_argument("--openapi", type=Path, default=Path("samples_heldout/openapi.yaml"))
    parser.add_argument("--policies", type=Path, default=Path("samples_heldout/policies"))
    parser.add_argument(
        "--slm-report",
        type=Path,
        default=Path("reports/heldout-v5-orpo2k-0.5b.md"),
        help="Optional 0.5B-v5 audit Markdown report to ground SLM findings into the verification plan.",
    )
    parser.add_argument(
        "--backend-mitigated",
        nargs="*",
        default=["iotDeviceCommandBola"],
        help="Simulated ops where backend enforces object-level RBAC despite missing APIM gateway check.",
    )
    parser.add_argument("--out-md", type=Path, default=Path("reports/nightly-compliance-heldout.md"))
    parser.add_argument("--out-json", type=Path, default=Path("reports/nightly-compliance-heldout.json"))
    args = parser.parse_args()

    title, _, operations = parse_openapi(args.openapi)
    policies = {op.operation_id: resolve_effective_policy(op.operation_id, args.policies) for op in operations}
    slm_parsed = parse_audit_markdown(args.slm_report) if args.slm_report.exists() else {}

    plans = []
    for op in operations:
        pol = policies[op.operation_id]
        det_findings = run_deterministic_rules(op, pol)
        slm_text = slm_parsed[op.operation_id].raw_block if op.operation_id in slm_parsed else ""
        plans.append(build_verification_plan(op, pol, det_findings, slm_summary_text=slm_text))

    with MockAPIMGateway(
        operations=operations,
        policies=policies,
        backend_mitigated_ops=set(args.backend_mitigated),
    ) as mock_gw:
        harness = ComplianceHarness(base_url=mock_gw.base_url)
        reports = [harness.run_plan(plan) for plan in plans]
        target_env = f"local-mock-apim ({mock_gw.base_url})"

    md = render_nightly_verification_markdown(reports, suite_name=title, target_env=target_env)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    args.out_json.write_text(
        json.dumps([r.model_dump() for r in reports], indent=2),
        encoding="utf-8",
    )

    total_checks = sum(len(r.observations) for r in reports)
    confirmed = sum(r.confirmed_blindspots for r in reports)
    mitigated = sum(r.backend_mitigated for r in reports)
    verified = sum(r.hardened_verified for r in reports)
    hardened_ops = [r for r in reports if r.risk_tier == "HARDENED"]
    hardened_fp = sum(1 for r in hardened_ops if r.confirmed_blindspots > 0)

    print(f"Nightly Policy-Aware Verification Complete ({len(reports)} ops)")
    print(f"  Total compliance checks executed : {total_checks}")
    print(f"  Confirmed blindspots             : {confirmed}")
    print(f"  Backend-mitigated (closed-loop)  : {mitigated}")
    print(f"  Hardened / verified safe         : {verified}")
    print(f"  Hardened ops false positives     : {hardened_fp}/{len(hardened_ops)}")
    print(f"  Saved -> {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
