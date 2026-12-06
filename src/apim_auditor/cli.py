from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import evaluate_report, format_benchmark_summary
from .compliance_harness import DEFAULT_ALLOWED_HOSTS
from .pipeline import run_audit
from .reporter import has_blocking_findings, render_markdown, render_pr_comment, render_sarif
from .slm import SLMClient
from .verifier import run_verification


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apim-auditor",
        description="Hybrid deterministic + <=2B SLM OpenAPI & Azure APIM policy security auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("audit", "benchmark", "verify"):
        p = sub.add_parser(cmd_name, help=f"Run {cmd_name} against OpenAPI spec + Azure APIM policies.")
        p.add_argument("--openapi", required=True, help="Path to OpenAPI 3.x YAML or JSON file.")
        p.add_argument("--policies", required=True, help="Directory containing global.xml, product.xml, api.xml, operations/*.xml.")
        p.add_argument(
            "--backend",
            default="llamacpp",
            choices=["llamacpp", "ollama", "openai", "mock"],
            help="SLM inference backend (default: llamacpp, zero-daemon native llama.cpp).",
        )
        p.add_argument(
            "--model",
            default="apim-auditor-0.5b-v5-orpo2k",
            help="Model name/tag for ollama/openai or display label for llamacpp.",
        )
        p.add_argument(
            "--model-path",
            default="models/apim-auditor-0.5b-v5-orpo2k-imatrix-q5_k_m.gguf",
            help="Path to local .gguf model file (used with --backend llamacpp).",
        )
        p.add_argument(
            "--llama-server",
            default=None,
            help="Path to llama-server binary (auto-detected from .runtime/llama.cpp/ or PATH).",
        )
        p.add_argument(
            "--threads",
            type=int,
            default=None,
            help="CPU decode threads for llamacpp (defaults to physical core estimate).",
        )
        p.add_argument("--base-url", default=None, help="Override inference server URL (ollama/openai).")
        p.add_argument("--skip-slm", action="store_true", help="Run deterministic rules only (no SLM call).")
        p.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout per operation in seconds.")
        p.add_argument("--out-md", default=None, help="Write Markdown report to this file.")
        p.add_argument("--out-json", default=None, help="Write full JSON report to this file.")
        if cmd_name in ("audit", "benchmark"):
            p.add_argument("--out-sarif", default=None, help="Write SARIF 2.1.0 report to this file.")
        if cmd_name == "audit":
            p.add_argument(
                "--out-pr-comment",
                default=None,
                help="Write concise developer-friendly PR comment / GitHub Step Summary Markdown to this file.",
            )
            p.add_argument(
                "--fail-on-severity",
                choices=["low", "medium", "high", "critical"],
                default=None,
                help="Exit with code 2 if any finding meets/exceeds this severity (exits 0 when clean).",
            )
        if cmd_name == "benchmark":
            p.add_argument("--ground-truth", required=True, help="Path to ground_truth.json for scoring.")
            p.add_argument("--out-metrics", default=None, help="Write benchmark metrics JSON to this file.")
        if cmd_name == "verify":
            p.add_argument(
                "--target-url",
                default=None,
                help="Allowlisted non-prod gateway base URL (omit to run against local MockAPIMGateway).",
            )
            p.add_argument(
                "--allow-host",
                action="append",
                default=[],
                help="Additional explicitly allowlisted non-prod hostname(s) for --target-url.",
            )
            p.add_argument(
                "--backend-mitigated",
                nargs="*",
                default=[],
                help="Operation IDs simulated as backend-RBAC-mitigated when using local MockAPIMGateway.",
            )
            p.add_argument(
                "--triage-model-path",
                default=None,
                help="Optional path to Adapter B GGUF (e.g. models/apim-planner-0.5b-v2-orpo-imatrix-q5_k_m.gguf) for closed-loop AI triage.",
            )
            p.add_argument(
                "--fail-on-blindspot",
                action="store_true",
                help="Exit with non-zero code (2) if any CONFIRMED_BLINDSPOT is detected.",
            )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    slm_client = None
    if not args.skip_slm:
        slm_client = SLMClient(
            backend=args.backend,
            model=args.model,
            base_url=args.base_url,
            model_path=args.model_path,
            llama_server_bin=args.llama_server,
            threads=args.threads,
            timeout=args.timeout,
        )

    if args.command == "verify":
        triage_client = None
        if args.triage_model_path:
            triage_client = SLMClient(
                backend=args.backend,
                model=Path(args.triage_model_path).stem,
                base_url=args.base_url,
                model_path=args.triage_model_path,
                llama_server_bin=args.llama_server,
                threads=args.threads,
                timeout=args.timeout,
            )
        allowed = set(DEFAULT_ALLOWED_HOSTS) | {h.strip().lower() for h in args.allow_host if h.strip()}
        result = run_verification(
            openapi_path=args.openapi,
            policy_dir=args.policies,
            slm_client=slm_client,
            triage_client=triage_client,
            skip_slm=args.skip_slm,
            target_url=args.target_url,
            allowed_hosts=allowed,
            backend_mitigated_ops=set(args.backend_mitigated or []),
        )
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(result.to_markdown(), encoding="utf-8")
        if args.out_json:
            out_json = Path(args.out_json)
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")

        if not any((args.out_md, args.out_json)):
            print(result.to_markdown())
        else:
            print(
                f"Verification complete ({len(result.reports)} ops, {result.duration_sec:.2f}s): "
                f"checks={result.total_checks}, confirmed_blindspots={result.confirmed_blindspots}, "
                f"backend_mitigated={result.backend_mitigated}, hardened_verified={result.hardened_verified}, "
                f"hardened_fp={result.hardened_false_positives}"
            )
        if args.fail_on_blindspot and result.confirmed_blindspots > 0:
            return 2
        return 0

    report = run_audit(
        openapi_path=args.openapi,
        policy_dir=args.policies,
        slm_client=slm_client,
        skip_slm=args.skip_slm,
    )

    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if getattr(args, "out_sarif", None):
        Path(args.out_sarif).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_sarif).write_text(render_sarif(report, openapi_uri=str(args.openapi)), encoding="utf-8")

    if args.command == "audit":
        pr_comment_path = getattr(args, "out_pr_comment", None)
        fail_sev = getattr(args, "fail_on_severity", None)
        if pr_comment_path:
            pr_md, _ = render_pr_comment(report, fail_on_severity=fail_sev or "high")
            Path(pr_comment_path).parent.mkdir(parents=True, exist_ok=True)
            Path(pr_comment_path).write_text(pr_md, encoding="utf-8")

        if not any((args.out_md, args.out_json, args.out_sarif, pr_comment_path)):
            print(render_markdown(report))
        else:
            print(
                f"Audit complete: {len(report.operations)} operations, "
                f"{sum(len(op.all_findings) for op in report.operations)} total findings "
                f"in {report.total_duration_sec:.2f}s."
            )
        if has_blocking_findings(report, fail_sev):
            print(f"Policy Gate BLOCKED: findings detected at or above severity '{fail_sev}'.")
            return 2
    elif args.command == "benchmark":
        metrics = evaluate_report(report, args.ground_truth)
        print(format_benchmark_summary(metrics))
        if args.out_metrics:
            Path(args.out_metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
