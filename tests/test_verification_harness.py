from __future__ import annotations

import unittest
from pathlib import Path

from apim_auditor.compliance_harness import ComplianceHarness
from apim_auditor.mock_apim import MockAPIMGateway
from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.rules import run_deterministic_rules
from apim_auditor.verification_models import build_verification_plan


class TestVerificationHarness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, _, cls.operations = parse_openapi(Path("samples_heldout/openapi.yaml"))
        cls.op_map = {op.operation_id: op for op in cls.operations}
        cls.policies = {
            op.operation_id: resolve_effective_policy(op.operation_id, Path("samples_heldout/policies"))
            for op in cls.operations
        }

    def test_host_allowlist_blocks_external_hosts(self) -> None:
        with self.assertRaises(ValueError):
            ComplianceHarness(base_url="https://api.example.com")

    def test_hardened_near_misses_verify_safe(self) -> None:
        hardened_ids = [
            "nearMissDualAuthMtlsOrJwt",
            "nearMissMaskedPiiOutbound",
            "hardenedCustomerReadV2",
            "hardenedHealthFragment",
        ]
        with MockAPIMGateway(self.operations, self.policies) as gw:
            harness = ComplianceHarness(base_url=gw.base_url)
            for oid in hardened_ids:
                op = self.op_map[oid]
                pol = self.policies[oid]
                det = run_deterministic_rules(op, pol)
                plan = build_verification_plan(op, pol, det)
                self.assertEqual(plan.risk_tier, "HARDENED", f"{oid} should be HARDENED")
                report = harness.run_plan(plan)
                self.assertEqual(report.confirmed_blindspots, 0, f"{oid} had unexpected blindspot: {report}")
                self.assertGreaterEqual(report.hardened_verified, 1)

    def test_vulnerable_blindspots_and_backend_mitigation(self) -> None:
        with MockAPIMGateway(
            self.operations,
            self.policies,
            backend_mitigated_ops={"iotDeviceCommandBola"},
        ) as gw:
            harness = ComplianceHarness(base_url=gw.base_url)

            # 1. Conditional auth bypass header
            op_bypass = self.op_map["conditionalAuthBypassDebug"]
            plan_bypass = build_verification_plan(
                op_bypass,
                self.policies["conditionalAuthBypassDebug"],
                run_deterministic_rules(op_bypass, self.policies["conditionalAuthBypassDebug"]),
            )
            rep_bypass = harness.run_plan(plan_bypass)
            codes_bypass = {o.intent_code: o.verdict for o in rep_bypass.observations}
            self.assertEqual(codes_bypass.get("INT_HDRBP"), "CONFIRMED_BLINDSPOT")

            # 2. Mass assignment privileged fields
            op_mass = self.op_map["crypticMassAssignmentPatch"]
            plan_mass = build_verification_plan(
                op_mass,
                self.policies["crypticMassAssignmentPatch"],
                run_deterministic_rules(op_mass, self.policies["crypticMassAssignmentPatch"]),
            )
            rep_mass = harness.run_plan(plan_mass)
            codes_mass = {o.intent_code: o.verdict for o in rep_mass.observations}
            self.assertEqual(codes_mass.get("INT_MASSA"), "CONFIRMED_BLINDSPOT")

            # 3. Closed-loop backend mitigation detection on BOLA
            op_iot = self.op_map["iotDeviceCommandBola"]
            plan_iot = build_verification_plan(
                op_iot,
                self.policies["iotDeviceCommandBola"],
                run_deterministic_rules(op_iot, self.policies["iotDeviceCommandBola"]),
            )
            rep_iot = harness.run_plan(plan_iot)
            codes_iot = {o.intent_code: o.verdict for o in rep_iot.observations}
            self.assertEqual(codes_iot.get("INT_BOLA_"), "BACKEND_MITIGATED")


if __name__ == "__main__":
    unittest.main()
