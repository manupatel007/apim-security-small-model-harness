from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .benchmark import evaluate_report, format_benchmark_summary
from .pipeline import run_audit
from .reporter import render_markdown, render_sarif
from .slm import SLMClient


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="apim-auditor",
        description="Hybrid deterministic + <=2B SLM OpenAPI & Azure APIM policy security auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name in ("audit", "benchmark"):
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
            default="qwen2.5-coder-1.5b-instruct-q4_k_m",
            help="Model name/tag for ollama/openai or display label for llamacpp.",
        )
        p.add_argument(
            "--model-path",
            default="models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf",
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
        p.add_argument("--out-sarif", default=None, help="Write SARIF 2.1.0 report to this file.")
        if cmd_name == "benchmark":
            p.add_argument("--ground-truth", required=True, help="Path to ground_truth.json for scoring.")
            p.add_argument("--out-metrics", default=None, help="Write benchmark metrics JSON to this file.")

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

    report = run_audit(
        openapi_path=args.openapi,
        policy_dir=args.policies,
        slm_client=slm_client,
        skip_slm=args.skip_slm,
    )

    if args.out_md:
        Path(args.out_md).write_text(render_markdown(report), encoding="utf-8")
    if args.out_json:
        Path(args.out_json).write_text(report.model_dump_json(indent=2), encoding="utf-8")
    if args.out_sarif:
        Path(args.out_sarif).write_text(render_sarif(report, openapi_uri=str(args.openapi)), encoding="utf-8")

    if args.command == "audit":
        if not any((args.out_md, args.out_json, args.out_sarif)):
            print(render_markdown(report))
        else:
            print(
                f"Audit complete: {len(report.operations)} operations, "
                f"{sum(len(op.all_findings) for op in report.operations)} total findings "
                f"in {report.total_duration_sec:.2f}s."
            )
    elif args.command == "benchmark":
        metrics = evaluate_report(report, args.ground_truth)
        print(format_benchmark_summary(metrics))
        if args.out_metrics:
            Path(args.out_metrics).write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
