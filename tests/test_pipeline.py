from __future__ import annotations

import json
import unittest
from pathlib import Path

from apim_auditor.benchmark import evaluate_report
from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.pipeline import run_audit
from apim_auditor.reporter import render_markdown, render_sarif
from apim_auditor.slm import SLMClient
from apim_auditor.validator import validate_apim_xml

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
OPENAPI_PATH = SAMPLES_DIR / "openapi.yaml"
POLICIES_DIR = SAMPLES_DIR / "policies"
GROUND_TRUTH_PATH = SAMPLES_DIR / "ground_truth.json"


class TestAPIMAuditorPipeline(unittest.TestCase):
    def test_parse_openapi_resolves_refs_and_sensitive_hints(self) -> None:
        title, version, ops = parse_openapi(OPENAPI_PATH)
        self.assertEqual(title, "Contoso Enterprise Banking API")
        self.assertEqual(version, "1.4.0")
        self.assertEqual(len(ops), 6)

        by_id = {op.operation_id: op for op in ops}
        acct = by_id["getAccount"]
        self.assertIn("ssn:string", acct.response_fields)
        self.assertIn("iban:string", acct.response_fields)
        self.assertIn("ssn:string", acct.sensitive_field_hints)
        self.assertEqual(acct.path_params, ["accountId"])

    def test_policy_flattening_handles_base_inheritance_and_omission(self) -> None:
        # getAccount inherits global -> api (has validate-jwt)
        acct_policy = resolve_effective_policy("getAccount", POLICIES_DIR)
        self.assertIn("<validate-jwt", acct_policy.inbound_xml)
        self.assertIn("X-Correlation-Id", acct_policy.inbound_xml)

        # createTransfer intentionally omits <base /> in <inbound>, dropping validate-jwt!
        transfer_policy = resolve_effective_policy("createTransfer", POLICIES_DIR)
        self.assertNotIn("<validate-jwt", transfer_policy.inbound_xml)
        self.assertIn("allow-credentials=\"true\"", transfer_policy.inbound_xml)

    def test_xml_validator_catches_hallucinated_tags(self) -> None:
        valid_xml = '<inbound><validate-jwt header-name="Authorization" /><rate-limit-by-key calls="10" renewal-period="60" counter-key="ip" /></inbound>'
        res_ok = validate_apim_xml(valid_xml)
        self.assertTrue(res_ok.is_well_formed)
        self.assertTrue(res_ok.is_valid_apim_tags)

        hallucinated_xml = '<inbound><enable-rbac role="admin" /><check-jwt /></inbound>'
        res_bad = validate_apim_xml(hallucinated_xml)
        self.assertTrue(res_bad.is_well_formed)
        self.assertFalse(res_bad.is_valid_apim_tags)
        self.assertEqual(res_bad.unknown_tags, ["check-jwt", "enable-rbac"])

        bad_attrs_xml = '<inbound><rate-limit-by-key name="x" limit="10" time-interval="60" /></inbound>'
        res_bad_attrs = validate_apim_xml(bad_attrs_xml)
        self.assertTrue(res_bad_attrs.is_well_formed)
        self.assertFalse(res_bad_attrs.is_valid_apim_tags)
        self.assertIn("missing required attrs", res_bad_attrs.error)

    def test_end_to_end_mock_audit_and_benchmark(self) -> None:
        client = SLMClient(backend="mock", model="mock-2b")
        report = run_audit(OPENAPI_PATH, POLICIES_DIR, slm_client=client)

        metrics = evaluate_report(report, GROUND_TRUTH_PATH)
        self.assertEqual(metrics["operations_evaluated"], 6)
        self.assertEqual(metrics["owasp_recall_pct"], 100.0)
        self.assertEqual(metrics["hardened_false_positive_rate_pct"], 0.0)
        self.assertEqual(metrics["remediation_xml_validity_pct"], 100.0)

        md = render_markdown(report)
        self.assertIn("Contoso Enterprise Banking API", md)
        self.assertIn("APIM-006", md)  # SSRF caught on dispatchWebhook

        sarif = json.loads(render_sarif(report))
        self.assertEqual(sarif["version"], "2.1.0")
        self.assertGreater(len(sarif["runs"][0]["results"]), 0)

    def test_enterprise_corpus_advanced_rules_and_zero_hardened_fp(self) -> None:
        ent_dir = Path(__file__).resolve().parent.parent / "samples_enterprise"
        report = run_audit(ent_dir / "openapi.yaml", ent_dir / "policies", skip_slm=True)
        by_op = {op_res.operation.operation_id: op_res for op_res in report.operations}

        # All 3 hardened endpoints must produce 0 deterministic findings
        for clean_id in ("getServiceStatus", "getHardenedInvoice", "createHardenedTicket"):
            self.assertEqual(len(by_op[clean_id].deterministic_findings), 0, f"Unexpected FP on {clean_id}")

        # Verify APIM-012 through APIM-016 catch subtle enterprise APIM XML vulnerabilities
        self.assertIn("APIM-012", [f.rule_id for f in by_op["exportPatientRecords"].deterministic_findings])
        self.assertIn("APIM-013", [f.rule_id for f in by_op["proxyDocumentFetch"].deterministic_findings])
        self.assertIn("APIM-014", [f.rule_id for f in by_op["graphqlGateway"].deterministic_findings])
        self.assertIn("APIM-015", [f.rule_id for f in by_op["searchInternalDirectory"].deterministic_findings])
        self.assertIn("APIM-016", [f.rule_id for f in by_op["redeemPromoCode"].deterministic_findings])

    def test_heldout_corpus_fragments_near_misses_and_advanced_rules(self) -> None:
        heldout_dir = Path(__file__).resolve().parent.parent / "samples_heldout"
        report = run_audit(heldout_dir / "openapi.yaml", heldout_dir / "policies", skip_slm=True)
        self.assertEqual(len(report.operations), 30)
        by_op = {op_res.operation.operation_id: op_res for op_res in report.operations}

        # All 10 hardened controls (including 6 adversarial near-misses) must yield 0 deterministic FP
        hardened_ids = (
            "nearMissDualAuthMtlsOrJwt",
            "nearMissMaskedPiiOutbound",
            "nearMissEncodedRewriteUri",
            "nearMissIsolatedCache",
            "nearMissProductFragmentProtected",
            "nearMissNamedValueHeader",
            "hardenedHealthFragment",
            "hardenedCustomerReadV2",
            "hardenedWebhookReceiver",
            "hardenedGraphqlV2",
        )
        for clean_id in hardened_ids:
            self.assertEqual(len(by_op[clean_id].deterministic_findings), 0, f"Unexpected FP on {clean_id}")

        # Policy fragment expansion works both defensively and offensively
        self.assertIn("fragment:admin-guard.xml", by_op["nearMissProductFragmentProtected"].policy_sources)
        self.assertIn("fragment:legacy-cors-fragment.xml", by_op["poisonedCorsFragmentApi"].policy_sources)
        self.assertIn("APIM-004", [f.rule_id for f in by_op["poisonedCorsFragmentApi"].deterministic_findings])

        # New rules APIM-017 through APIM-021 fire accurately
        self.assertIn("APIM-017", [f.rule_id for f in by_op["preAuthEnrichmentOrderBug"].deterministic_findings])
        self.assertIn("APIM-018", [f.rule_id for f in by_op["eventHubAuthLeak"].deterministic_findings])
        self.assertIn("APIM-019", [f.rule_id for f in by_op["ledgerScopeDrift"].deterministic_findings])
        self.assertIn("APIM-020", [f.rule_id for f in by_op["liquidTemplateInjection"].deterministic_findings])
        self.assertIn("APIM-021", [f.rule_id for f in by_op["legacyCustomerReadV1"].deterministic_findings])
        self.assertIn("APIM-021", [f.rule_id for f in by_op["unboundedGraphqlV1"].deterministic_findings])

    def test_pr_policy_gate_passes_clean_and_blocks_vulnerable(self) -> None:
        import shutil
        import tempfile
        from apim_auditor import cli

        with tempfile.TemporaryDirectory() as tmp:
            clean_comment = Path(tmp) / "clean.md"
            rc_clean = cli.main([
                "audit",
                "--openapi", "demo_apim_policies/openapi.yaml",
                "--policies", "demo_apim_policies/policies",
                "--skip-slm",
                "--fail-on-severity", "high",
                "--out-pr-comment", str(clean_comment),
            ])
            self.assertEqual(rc_clean, 0)
            self.assertIn("Passed (Cleared to Merge)", clean_comment.read_text(encoding="utf-8"))

            vuln_dir = Path(tmp) / "policies"
            shutil.copytree("demo_apim_policies/policies", vuln_dir)
            shutil.copyfile(
                "demo_apim_policies/vulnerable_sample/getCustomerProfile.xml",
                vuln_dir / "operations" / "getCustomerProfile.xml",
            )
            vuln_comment = Path(tmp) / "vuln.md"
            rc_vuln = cli.main([
                "audit",
                "--openapi", "demo_apim_policies/openapi.yaml",
                "--policies", str(vuln_dir),
                "--backend", "mock",
                "--model", "mock-0.5b",
                "--fail-on-severity", "high",
                "--out-pr-comment", str(vuln_comment),
            ])
            self.assertEqual(rc_vuln, 2)
            body = vuln_comment.read_text(encoding="utf-8")
            self.assertIn("Action Required", body)
            self.assertIn("APIM-012", body)
            self.assertIn("Schema-Validated APIM XML", body)


if __name__ == "__main__":
    unittest.main()
