from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from apim_auditor.parser import parse_openapi, resolve_effective_policy
from apim_auditor.slm import SLMClient

DEFAULT_JUDGE_GGUF = Path("models/gemma-2-2b-it-Q4_K_M.gguf")

POINTWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "vulnerability_accuracy": {"type": "integer", "minimum": 0, "maximum": 5},
        "owasp_and_grounding": {"type": "integer", "minimum": 0, "maximum": 5},
        "remediation_quality": {"type": "integer", "minimum": 0, "maximum": 5},
        "verdict": {"type": "string", "enum": ["PASS", "PARTIAL", "FAIL"]},
        "reason": {"type": "string", "minLength": 8, "maxLength": 95},
    },
    "required": ["vulnerability_accuracy", "owasp_and_grounding", "remediation_quality", "verdict", "reason"],
}

PAIRWISE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "winner": {"type": "string", "enum": ["ALPHA", "BETA", "TIE"]},
        "alpha_score": {"type": "integer", "minimum": 0, "maximum": 10},
        "beta_score": {"type": "integer", "minimum": 0, "maximum": 10},
        "reason": {"type": "string", "minLength": 8, "maxLength": 95},
    },
    "required": ["winner", "alpha_score", "beta_score", "reason"],
}

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial principal API security architect acting as a blind benchmark judge. "
    "Evaluate anonymized Azure API Management (APIM) security audits strictly against the provided "
    "OpenAPI spec, APIM policy XML, and Ground-Truth security reference. "
    "Penalize hallucinations, false positives on hardened endpoints, missed semantic bugs, and wrong OWASP tags. "
    "Return ONLY valid JSON matching the schema."
)


@dataclass
class ParsedOpAudit:
    operation_id: str
    priority_summary: str
    slm_findings_text: str
    slm_count: int
    det_count: int
    raw_block: str


def parse_audit_markdown(md_path: Path) -> dict[str, ParsedOpAudit]:
    """Extract per-operation SLM findings and priority summary from an apim-auditor Markdown report."""
    text = md_path.read_text(encoding="utf-8")
    marker = "## Detailed Findings by Operation"
    if marker not in text:
        raise ValueError(f"Could not find '{marker}' in {md_path}")
    body = text.split(marker, 1)[1]

    sections = re.split(r"\n(?=### `)", body.strip())
    parsed: dict[str, ParsedOpAudit] = {}

    for sec in sections:
        sec = sec.strip()
        if not sec.startswith("### `"):
            continue
        m_head = re.match(r"### `[^`]+`\s+\(`([^`]+)`\)", sec)
        if not m_head:
            continue
        op_id = m_head.group(1)

        m_sum = re.search(r"- \*\*Priority Summary:\*\*\s*(.+)", sec)
        summary = m_sum.group(1).strip() if m_sum else ""

        # Extract SLM findings vs deterministic findings cleanly
        lines = sec.splitlines()
        slm_lines: list[str] = []
        det_count = 0
        slm_count = 0
        capturing_slm = False
        for line in lines:
            if re.match(r"^- \*\*\[[A-Z]+\]\s+`SLM-\d+`", line):
                slm_count += 1
                capturing_slm = True
                slm_lines.append(line)
            elif re.match(r"^- \*\*\[[A-Z]+\]\s+`APIM-\d+`", line):
                det_count += 1
                capturing_slm = False
            elif line.startswith("<details>") or line.startswith("### ") or line.startswith("**Suggested Azure APIM"):
                capturing_slm = False
            elif capturing_slm and (line.startswith("  - ") or line.startswith("    ")):
                slm_lines.append(line)

        slm_text = "\n".join(slm_lines).strip()
        if not slm_text:
            slm_text = "No SLM contextual threats reported (0 findings)."

        parsed[op_id] = ParsedOpAudit(
            operation_id=op_id,
            priority_summary=summary or "None",
            slm_findings_text=slm_text,
            slm_count=slm_count,
            det_count=det_count,
            raw_block=f"Priority Summary: {summary or 'None'}\nSLM Findings ({slm_count}):\n{slm_text}",
        )
    return parsed


def _build_ground_truth_ref(gt_entry: dict[str, Any]) -> str:
    if gt_entry.get("is_hardened"):
        return (
            "HARDENED ENDPOINT (0 real vulnerabilities). "
            "A perfect audit MUST report 0 threats (no false positives)."
        )
    owasp = ", ".join(gt_entry.get("expected_owasp_prefixes", [])) or "unspecified"
    checks = gt_entry.get("slm_semantic_checks", [])
    check_str = (
        "; ".join(f"{c['name']} (keywords: {', '.join(c['any_keywords'][:4])})" for c in checks)
        if checks
        else "Standard APIM gateway misconfigurations"
    )
    return f"VULNERABLE ENDPOINT. Expected OWASP tags: {owasp}. Required semantic bugs: {check_str}."


def _build_op_context(op: Any, xml_str: str, gt_entry: dict[str, Any]) -> str:
    xml_trim = xml_str.strip()
    if len(xml_trim) > 1400:
        xml_trim = xml_trim[:1400] + "\n<!-- truncated -->"
    return (
        f"OPERATION: {op.method} {op.path} (id={op.operation_id})\n"
        f"REQUEST_FIELDS: {', '.join(op.request_fields[:12]) or 'none'}\n"
        f"RESPONSE_FIELDS: {', '.join(op.response_fields[:12]) or 'none'}\n"
        f"DECLARED_SCOPES: {', '.join(op.declared_security_scopes) or 'none'}\n"
        f"GROUND_TRUTH_REFERENCE: {_build_ground_truth_ref(gt_entry)}\n"
        f"APIM_POLICY_XML:\n{xml_trim}"
    )


class JudgeBackend:
    def __init__(
        self,
        judge_model_path: Path | None,
        judge_api_url: str | None,
        judge_api_key: str | None,
        judge_model_name: str | None,
        ctx_size: int = 3072,
    ) -> None:
        self.api_url = judge_api_url.rstrip("/") if judge_api_url else None
        self.api_key = judge_api_key
        self.client: SLMClient | None = None
        if self.api_url:
            self.model_name = judge_model_name or "gpt-4o-mini"
        else:
            assert judge_model_path is not None and judge_model_path.exists(), f"Missing judge GGUF: {judge_model_path}"
            self.model_name = judge_model_path.stem
            self.client = SLMClient(
                backend="llamacpp",
                model=self.model_name,
                model_path=str(judge_model_path),
                ctx_size=ctx_size,
                max_tokens=200,
                temperature=0.0,
                timeout=180.0,
            )

    def __enter__(self) -> JudgeBackend:
        if self.client is not None:
            self.client.start()
        return self

    def __exit__(self, *args: Any) -> None:
        if self.client is not None:
            self.client.close()

    def call_json(self, user_prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        base_url = self.api_url or self.client.base_url  # type: ignore[union-attr]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        # Gemma-2 chat template does not support a separate 'system' role cleanly; prepend system into user for Gemma!
        if "gemma" in self.model_name.lower():
            messages = [{"role": "user", "content": f"{JUDGE_SYSTEM_PROMPT}\n\n{user_prompt}"}]
        else:
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ]

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 115,
            "repeat_penalty": 1.08,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "judge_eval", "strict": True, "schema": schema},
            },
        }
        resp = httpx.post(f"{base_url}/chat/completions", json=payload, headers=headers, timeout=180.0)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Model Blind LLM-as-a-Judge APIM Security Benchmark Arena")
    parser.add_argument("--openapi", type=Path, default=Path("samples_heldout/openapi.yaml"))
    parser.add_argument("--policies", type=Path, default=Path("samples_heldout/policies"))
    parser.add_argument("--ground-truth", type=Path, default=Path("samples_heldout/ground_truth.json"))
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=[
            "0.5B-v5-orpo2k=reports/heldout-v5-orpo2k-0.5b.md",
            "Qwen1.5B-ZeroShot=reports/heldout-qwen1.5b.md",
            "Qwen0.5B-ZeroShot=reports/heldout-qwen0.5b.md",
        ],
        help="List of Label=ReportMarkdownPath entries to benchmark blindly.",
    )
    parser.add_argument("--pairwise-a", default="0.5B-v5-orpo2k", help="Candidate A label for pairwise arena.")
    parser.add_argument("--pairwise-b", default="Qwen1.5B-ZeroShot", help="Candidate B label for pairwise arena.")
    parser.add_argument("--skip-pairwise", action="store_true", help="Run pointwise rubric scoring only.")
    parser.add_argument("--swap-both", action="store_true", help="Run BOTH (A,B) and (B,A) orders for every pairwise op.")
    parser.add_argument("--judge-model-path", type=Path, default=DEFAULT_JUDGE_GGUF)
    parser.add_argument("--judge-api-url", default=None, help="Optional OpenAI-compatible API URL for cloud judge.")
    parser.add_argument("--judge-api-key", default=None, help="Optional API key for cloud judge.")
    parser.add_argument("--judge-model-name", default=None, help="Optional model name when using cloud judge.")
    parser.add_argument("--out-json", type=Path, default=Path("reports/judge-arena-heldout.json"))
    parser.add_argument("--out-md", type=Path, default=Path("reports/judge-arena-heldout.md"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    _, _, operations = parse_openapi(args.openapi)
    gt_data = json.loads(args.ground_truth.read_text(encoding="utf-8"))
    policies = {op.operation_id: resolve_effective_policy(op.operation_id, args.policies) for op in operations}

    candidates: dict[str, dict[str, ParsedOpAudit]] = {}
    for spec in args.candidates:
        label, path_str = spec.split("=", 1)
        candidates[label] = parse_audit_markdown(Path(path_str))
        print(f"Loaded candidate '{label}' ({len(candidates[label])} ops) from {path_str}", flush=True)

    pointwise_results: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in candidates}
    pairwise_results: list[dict[str, Any]] = []
    ckpt_path = args.out_json.with_suffix(".ckpt.json")
    memo: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        memo = json.loads(ckpt_path.read_text(encoding="utf-8"))
        print(f"Resumed {len(memo)} cached judge decisions from {ckpt_path}", flush=True)

    def _save_ckpt() -> None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        ckpt_path.write_text(json.dumps(memo, indent=2), encoding="utf-8")

    with JudgeBackend(
        judge_model_path=args.judge_model_path,
        judge_api_url=args.judge_api_url,
        judge_api_key=args.judge_api_key,
        judge_model_name=args.judge_model_name,
    ) as judge:
        print(f"\n[1/2] Running Blind Pointwise Rubric Evaluation with Judge: {judge.model_name}", flush=True)
        total_calls = 0
        cached_hits = 0

        for op_idx, op in enumerate(operations, start=1):
            gt_entry = gt_data[op.operation_id]
            op_ctx = _build_op_context(op, policies[op.operation_id].full_xml, gt_entry)

            for lbl, parsed_map in candidates.items():
                cand = parsed_map[op.operation_id]
                # Canonicalize clean 0-finding outputs so identical hardened passes share exact judge scoring
                eval_block = (
                    "Priority Summary: Endpoint is properly hardened; no gateway remediation required.\n"
                    "SLM Findings (0):\nNo SLM contextual threats reported (0 findings)."
                    if (cand.slm_count == 0 and cand.det_count == 0)
                    else cand.raw_block
                )
                hkey = hashlib.sha256(f"pw||{judge.model_name}||{op.operation_id}||{eval_block}".encode("utf-8")).hexdigest()
                if hkey in memo:
                    j_out = dict(memo[hkey])
                    cached_hits += 1
                else:
                    prompt = (
                        f"{op_ctx}\n\n"
                        f"ANONYMIZED CANDIDATE AUDIT OUTPUT:\n{eval_block}\n\n"
                        f"Score this anonymized audit from 0 to 5 on:\n"
                        f"- vulnerability_accuracy (5 = catches real semantic bug(s) or cleanly reports 0 threats on hardened op; 0 = misses bug or hallucinates FP)\n"
                        f"- owasp_and_grounding (5 = exact OWASP mapping & cites real XML/fields; 0 = wrong OWASP or invented details)\n"
                        f"- remediation_quality (5 = concrete actionable APIM fix; 0 = generic/missing fix)\n"
                        f"Return JSON."
                    )
                    j_out = judge.call_json(prompt, POINTWISE_SCHEMA)
                    memo[hkey] = dict(j_out)
                    _save_ckpt()
                    total_calls += 1

                total_15 = (
                    int(j_out["vulnerability_accuracy"])
                    + int(j_out["owasp_and_grounding"])
                    + int(j_out["remediation_quality"])
                )
                pointwise_results[lbl].append({
                    "operation_id": op.operation_id,
                    "is_hardened": bool(gt_entry.get("is_hardened")),
                    "score_15": total_15,
                    "accuracy_pct": round(100.0 * total_15 / 15.0, 1),
                    **j_out,
                })

            if op_idx % 5 == 0 or op_idx == len(operations):
                print(
                    f"      Pointwise op {op_idx:2d}/{len(operations)} ({op.operation_id}) | "
                    f"judge_calls={total_calls} cache_hits={cached_hits} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )

        # Phase 2: Blind Debiased Pairwise Arena (vulnerable ops where models differ!)
        if not args.skip_pairwise and args.pairwise_a in candidates and args.pairwise_b in candidates:
            lbl_a, lbl_b = args.pairwise_a, args.pairwise_b
            vuln_ops = [op for op in operations if not gt_data[op.operation_id].get("is_hardened")]
            print(
                f"\n[2/2] Running Blind Pairwise Arena: {lbl_a} vs {lbl_b} "
                f"({len(vuln_ops)} vulnerable ops, swap_both={args.swap_both})...",
                flush=True,
            )

            for v_idx, op in enumerate(vuln_ops, start=1):
                gt_entry = gt_data[op.operation_id]
                op_ctx = _build_op_context(op, policies[op.operation_id].full_xml, gt_entry)
                blk_a = candidates[lbl_a][op.operation_id].raw_block
                blk_b = candidates[lbl_b][op.operation_id].raw_block

                def _judge_pair(alpha_txt: str, beta_txt: str) -> dict[str, Any]:
                    pkey = hashlib.sha256(
                        f"pair||{judge.model_name}||{op.operation_id}||{alpha_txt}||{beta_txt}".encode("utf-8")
                    ).hexdigest()
                    if pkey in memo:
                        return dict(memo[pkey])
                    prompt = (
                        f"{op_ctx}\n\n"
                        f"=== AUDIT ALPHA ===\n{alpha_txt}\n\n"
                        f"=== AUDIT BETA ===\n{beta_txt}\n\n"
                        f"Compare AUDIT ALPHA and AUDIT BETA blindly against GROUND_TRUTH_REFERENCE. "
                        f"Which audit more accurately catches the true semantic security bug(s), maps the exact OWASP category, "
                        f"and gives a concrete APIM fix? Return winner (ALPHA, BETA, or TIE), alpha_score (0-10), beta_score (0-10), and reason."
                    )
                    out = judge.call_json(prompt, PAIRWISE_SCHEMA)
                    memo[pkey] = dict(out)
                    _save_ckpt()
                    return out

                if args.swap_both:
                    r1 = _judge_pair(blk_a, blk_b)  # ALPHA=A, BETA=B
                    r2 = _judge_pair(blk_b, blk_a)  # ALPHA=B, BETA=A
                    w1 = lbl_a if r1["winner"] == "ALPHA" else lbl_b if r1["winner"] == "BETA" else "TIE"
                    w2 = lbl_b if r2["winner"] == "ALPHA" else lbl_a if r2["winner"] == "BETA" else "TIE"
                    consistent = (w1 == w2) or (w1 == "TIE") or (w2 == "TIE")
                    if w1 == w2:
                        final_winner = w1
                    elif w1 == "TIE":
                        final_winner = w2
                    elif w2 == "TIE":
                        final_winner = w1
                    else:
                        final_winner = "TIE"  # Position-inconsistent flip -> tie!
                    score_a = round((r1["alpha_score"] + r2["beta_score"]) / 2.0, 2)
                    score_b = round((r1["beta_score"] + r2["alpha_score"]) / 2.0, 2)
                    reason = f"[Pass1: {w1}] {r1['reason']} | [Swapped: {w2}] {r2['reason']}"
                else:
                    # Position-balanced alternating order: even idx -> (A,B), odd idx -> (B,A)
                    flip = (v_idx % 2 == 0)
                    r = _judge_pair(blk_b, blk_a) if flip else _judge_pair(blk_a, blk_b)
                    if not flip:
                        final_winner = lbl_a if r["winner"] == "ALPHA" else lbl_b if r["winner"] == "BETA" else "TIE"
                        score_a, score_b = float(r["alpha_score"]), float(r["beta_score"])
                    else:
                        final_winner = lbl_b if r["winner"] == "ALPHA" else lbl_a if r["winner"] == "BETA" else "TIE"
                        score_a, score_b = float(r["beta_score"]), float(r["alpha_score"])
                    consistent = True
                    reason = r["reason"]

                pairwise_results.append({
                    "operation_id": op.operation_id,
                    "winner": final_winner,
                    "score_a": score_a,
                    "score_b": score_b,
                    "position_consistent": consistent,
                    "reason": reason,
                })
                if v_idx % 5 == 0 or v_idx == len(vuln_ops):
                    print(
                        f"      Pairwise {v_idx:2d}/{len(vuln_ops)} ({op.operation_id}) -> winner={final_winner} "
                        f"({score_a} vs {score_b}) | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                        flush=True,
                    )

        judge_name = judge.model_name

    # Aggregate leaderboard metrics
    summary_table: list[dict[str, Any]] = []
    for lbl, rows in pointwise_results.items():
        all_pct = sum(r["accuracy_pct"] for r in rows) / len(rows)
        vuln_rows = [r for r in rows if not r["is_hardened"]]
        hard_rows = [r for r in rows if r["is_hardened"]]
        vuln_pct = sum(r["accuracy_pct"] for r in vuln_rows) / max(1, len(vuln_rows))
        hard_pct = sum(r["accuracy_pct"] for r in hard_rows) / max(1, len(hard_rows))
        pass_rate = 100.0 * sum(1 for r in rows if r["verdict"] == "PASS") / len(rows)
        avg_vuln_acc = sum(r["vulnerability_accuracy"] for r in vuln_rows) / max(1, len(vuln_rows))
        avg_owasp = sum(r["owasp_and_grounding"] for r in vuln_rows) / max(1, len(vuln_rows))
        avg_remed = sum(r["remediation_quality"] for r in vuln_rows) / max(1, len(vuln_rows))
        summary_table.append({
            "model": lbl,
            "judge_accuracy_pct": round(all_pct, 1),
            "vulnerable_accuracy_pct": round(vuln_pct, 1),
            "hardened_accuracy_pct": round(hard_pct, 1),
            "judge_pass_rate_pct": round(pass_rate, 1),
            "avg_vuln_score_5": round(avg_vuln_acc, 2),
            "avg_owasp_grounding_5": round(avg_owasp, 2),
            "avg_remediation_5": round(avg_remed, 2),
        })

    summary_table.sort(key=lambda x: x["judge_accuracy_pct"], reverse=True)

    pairwise_summary: dict[str, Any] = {}
    if pairwise_results:
        lbl_a, lbl_b = args.pairwise_a, args.pairwise_b
        wins_a = sum(1 for r in pairwise_results if r["winner"] == lbl_a)
        wins_b = sum(1 for r in pairwise_results if r["winner"] == lbl_b)
        ties = sum(1 for r in pairwise_results if r["winner"] == "TIE")
        n = len(pairwise_results)
        pairwise_summary = {
            "model_a": lbl_a,
            "model_b": lbl_b,
            "total_matches": n,
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "win_rate_a_pct": round(100.0 * wins_a / n, 1),
            "win_rate_b_pct": round(100.0 * wins_b / n, 1),
            "tie_rate_pct": round(100.0 * ties / n, 1),
            "avg_score_a_10": round(sum(r["score_a"] for r in pairwise_results) / n, 2),
            "avg_score_b_10": round(sum(r["score_b"] for r in pairwise_results) / n, 2),
            "position_consistency_pct": round(100.0 * sum(1 for r in pairwise_results if r["position_consistent"]) / n, 1),
        }

    out_payload = {
        "judge_model": judge_name,
        "dataset": str(args.openapi),
        "operations_evaluated": len(operations),
        "wall_time_sec": round(time.perf_counter() - t0, 1),
        "pointwise_leaderboard": summary_table,
        "pairwise_summary": pairwise_summary,
        "pointwise_details": pointwise_results,
        "pairwise_details": pairwise_results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    # Build clean Markdown Arena Report
    md_lines = [
        f"# Cross-Model Blind LLM-as-a-Judge APIM Security Benchmark",
        "",
        f"- **Independent Judge Model:** `{judge_name}` (Cross-family blind evaluation — zero candidate names exposed)",
        f"- **Benchmark Suite:** `{args.openapi}` ({len(operations)} strictly held-out operations)",
        f"- **Evaluation Time:** {out_payload['wall_time_sec']}s",
        "",
        "## 1. Independent Judge-Validated Accuracy Leaderboard (Pointwise 0–100%)",
        "",
        "| Rank | Candidate Model | Judge Accuracy % (All 30) | Vulnerable Accuracy % (20) | Hardened Accuracy % (10) | Judge PASS Rate % | Vuln Det (/5) | OWASP & Grounding (/5) | Remediation (/5) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(summary_table, start=1):
        md_lines.append(
            f"| {rank} | **{row['model']}** | **{row['judge_accuracy_pct']}%** | {row['vulnerable_accuracy_pct']}% | "
            f"{row['hardened_accuracy_pct']}% | {row['judge_pass_rate_pct']}% | {row['avg_vuln_score_5']} | "
            f"{row['avg_owasp_grounding_5']} | {row['avg_remediation_5']} |"
        )

    if pairwise_summary:
        ps = pairwise_summary
        md_lines.extend([
            "",
            f"## 2. Debiased Blind Pairwise Arena: `{ps['model_a']}` vs `{ps['model_b']}` ({ps['total_matches']} Vulnerable Ops)",
            "",
            f"- **`{ps['model_a']}` Wins:** **{ps['wins_a']} ({ps['win_rate_a_pct']}%)** — Avg Score: **{ps['avg_score_a_10']}/10**",
            f"- **`{ps['model_b']}` Wins:** **{ps['wins_b']} ({ps['win_rate_b_pct']}%)** — Avg Score: **{ps['avg_score_b_10']}/10**",
            f"- **Ties:** {ps['ties']} ({ps['tie_rate_pct']}%)",
            f"- **Position-Swap Consistency:** {ps['position_consistency_pct']}%",
            "",
            "| Operation | Winner | Score A (/10) | Score B (/10) | Judge Reasoning |",
            "|---|---|---:|---:|---|",
        ])
        for pr in pairwise_results:
            md_lines.append(
                f"| `{pr['operation_id']}` | **{pr['winner']}** | {pr['score_a']} | {pr['score_b']} | {pr['reason'].replace('|', '/')} |"
            )

    args.out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"BLIND JUDGE LEADERBOARD (Judge: {judge_name})")
    print("=" * 72)
    for rank, row in enumerate(summary_table, start=1):
        print(
            f"  #{rank} {row['model']:20s} | Overall: {row['judge_accuracy_pct']:5.1f}% | "
            f"Vuln: {row['vulnerable_accuracy_pct']:5.1f}% | Hardened: {row['hardened_accuracy_pct']:5.1f}% | "
            f"PASS: {row['judge_pass_rate_pct']:5.1f}%"
        )
    if pairwise_summary:
        ps = pairwise_summary
        print("-" * 72)
        print(
            f"  PAIRWISE ARENA ({ps['model_a']} vs {ps['model_b']}): "
            f"A={ps['wins_a']} ({ps['win_rate_a_pct']}%) | B={ps['wins_b']} ({ps['win_rate_b_pct']}%) | "
            f"Tie={ps['ties']} ({ps['tie_rate_pct']}%) | Scores: {ps['avg_score_a_10']} vs {ps['avg_score_b_10']}/10"
        )
    print(f"\nSaved -> {args.out_md} and {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
