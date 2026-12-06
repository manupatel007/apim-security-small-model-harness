from __future__ import annotations

import json
import socket
import subprocess
import time
from pathlib import Path

import httpx

from apim_auditor.slm import SYSTEM_PROMPT, _build_output_schema

ORPO_JSONL = Path("training/data/orpo_pairs.jsonl")
OUT_KD_DATA = Path("training/data/teacher_1.5b_kd.json")
OUT_ONPOLICY = Path("training/data/onpolicy_orpo_pairs.jsonl")

LLAMA_SERVER = Path(".runtime/llama.cpp/llama-server.exe")
TEACHER_GGUF = Path("models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
STUDENT_GGUF = Path("models/apim-auditor-0.5b-v3-orpo-imatrix-q5_k_m.gguf")


def _start_server(gguf: Path, ctx: int = 2048, threads: int = 4) -> tuple[subprocess.Popen, str]:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [
            str(LLAMA_SERVER),
            "-m",
            str(gguf),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "-c",
            str(ctx),
            "-t",
            str(threads),
            "-tb",
            "8",
            "--no-ui",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.perf_counter() + 120.0
    with httpx.Client(timeout=2.0) as c:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early ({proc.returncode})")
            try:
                if c.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return proc, f"http://127.0.0.1:{port}/v1"
            except Exception:
                pass
            time.sleep(0.25)
    proc.terminate()
    raise TimeoutError("Timed out starting llama-server")


def _stop_server(proc: subprocess.Popen) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def _query_with_logprobs(
    client: httpx.Client,
    base_url: str,
    model: str,
    user_prompt: str,
    require_rem: bool,
    top_k: int = 16,
) -> tuple[str, list[dict]]:
    schema = _build_output_schema(require_remediation=require_rem)
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 380,
        "repeat_penalty": 1.08,
        "cache_prompt": True,
        "logprobs": True,
        "top_logprobs": top_k,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "apim_threat_analysis", "strict": True, "schema": schema},
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    resp = client.post(f"{base_url}/chat/completions", json=payload)
    resp.raise_for_status()
    data = resp.json()
    choice = data["choices"][0]
    content = choice["message"]["content"]
    lp_list = choice.get("logprobs", {}).get("content", [])
    return content, lp_list


def _passes_teacher_verifier(user_prompt: str, gold_obj: dict, teacher_obj: dict) -> bool:
    """Strict rejection sampling: keep ONLY clean, grounded, zero-FP teacher trajectories."""
    gold_threats = gold_obj.get("contextual_threats", [])
    t_threats = teacher_obj.get("contextual_threats", [])

    # Hardened controls MUST remain 0-threat
    if not gold_threats:
        return len(t_threats) == 0

    if not t_threats:
        return False

    prompt_lower = user_prompt.lower()
    has_no_resp = "response_fields: none" in prompt_lower
    has_no_req = "request_fields: none" in prompt_lower

    for th in t_threats:
        txt = f"{th.get('title', '')} {th.get('description', '')}".lower()
        if has_no_req and "request body" in txt:
            return False
        if has_no_resp and ("response_fields" in txt or "returned in the response" in txt):
            return False
        for tag in ("rewrite-uri", "send-request", "cache-lookup", "log-to-eventhub"):
            if tag in txt and f"<{tag}" not in prompt_lower:
                return False

    # Require at least one matching OWASP category with gold target
    gold_owasp = {t["owasp_api"].split()[0] for t in gold_threats}
    t_owasp = {t.get("owasp_api", "").split()[0] for t in t_threats}
    return bool(gold_owasp & t_owasp)


def main() -> None:
    rows = [json.loads(line) for line in ORPO_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]

    # --- PART 1: White-Box 1.5B Teacher Logit + Trajectory Extraction ---
    print(f"[1/2] Harvesting 1.5B Teacher trajectories + Top-16 logits on {len(rows)} zero-leakage prompts...", flush=True)
    t0 = time.perf_counter()
    proc, url = _start_server(TEACHER_GGUF)
    kd_records: list[dict] = []
    accepted = 0
    try:
        with httpx.Client(timeout=180.0) as client:
            for idx, r in enumerate(rows, start=1):
                gold_obj = json.loads(r["chosen"])
                require_rem = "CONFIRMED_GATEWAY_GAPS: none" not in r["prompt"]
                try:
                    content, lp_list = _query_with_logprobs(client, url, "qwen1.5b-teacher", r["prompt"], require_rem, top_k=16)
                    teacher_obj = json.loads(content)
                except Exception as exc:
                    print(f"      [{idx:2d}/{len(rows)}] teacher err: {exc}", flush=True)
                    continue

                ok = _passes_teacher_verifier(r["prompt"], gold_obj, teacher_obj)
                if ok and lp_list:
                    accepted += 1
                    compact_steps = []
                    for step in lp_list:
                        top_ids = [int(item["id"]) for item in step.get("top_logprobs", [])]
                        top_lps = [round(float(item["logprob"]), 4) for item in step.get("top_logprobs", [])]
                        if top_ids:
                            compact_steps.append(
                                {
                                    "tok_id": int(step["id"]),
                                    "top_ids": top_ids,
                                    "top_lps": top_lps,
                                }
                            )
                    kd_records.append(
                        {
                            "system": r["system"],
                            "prompt": r["prompt"],
                            "teacher_text": content,
                            "steps": compact_steps,
                        }
                    )
                if idx % 10 == 0 or idx == len(rows):
                    print(
                        f"      Teacher [{idx:2d}/{len(rows)}] | verified={accepted}/{idx} | elapsed={time.perf_counter()-t0:.0f}s",
                        flush=True,
                    )
    finally:
        _stop_server(proc)

    OUT_KD_DATA.write_text(json.dumps(kd_records, ensure_ascii=False), encoding="utf-8")
    print(f"      Saved {len(kd_records)} verified 1.5B teacher logit trajectories -> {OUT_KD_DATA} ({OUT_KD_DATA.stat().st_size/1e6:.2f} MB)", flush=True)

    # --- PART 2: On-Policy 0.5B-v3 Student Hard-Negative Mining ---
    print(f"[2/2] Mining On-Policy 0.5B-v3 student rollouts on {len(rows)} prompts for Online ORPO...", flush=True)
    t1 = time.perf_counter()
    proc2, url2 = _start_server(STUDENT_GGUF)
    onpolicy_pairs: list[dict] = []
    mined_mistakes = 0
    try:
        with httpx.Client(timeout=120.0) as client:
            for idx, r in enumerate(rows, start=1):
                gold_obj = json.loads(r["chosen"])
                require_rem = "CONFIRMED_GATEWAY_GAPS: none" not in r["prompt"]
                student_text = ""
                try:
                    student_text, _ = _query_with_logprobs(client, url2, "student-0.5b-v3", r["prompt"], require_rem, top_k=1)
                    st_obj = json.loads(student_text)
                except Exception:
                    st_obj = None

                # Check if student rollout has an actual mistake we should penalize on-policy!
                use_student_as_rejected = False
                if st_obj is not None:
                    gold_th = gold_obj.get("contextual_threats", [])
                    st_th = st_obj.get("contextual_threats", [])
                    gold_owasp = {t["owasp_api"].split()[0] for t in gold_th}
                    st_owasp = {t.get("owasp_api", "").split()[0] for t in st_th}
                    # Mistake criteria: FP on hardened, missing a threat on multi-threat, or wrong OWASP tag!
                    if (not gold_th and len(st_th) > 0) or (len(st_th) < len(gold_th)) or (gold_owasp != st_owasp):
                        use_student_as_rejected = True
                        mined_mistakes += 1

                onpolicy_pairs.append(
                    {
                        "system": r["system"],
                        "prompt": r["prompt"],
                        "chosen": r["chosen"],
                        "rejected": student_text if use_student_as_rejected else r["rejected"],
                        "is_onpolicy_mistake": use_student_as_rejected,
                    }
                )
                if idx % 10 == 0 or idx == len(rows):
                    print(
                        f"      Student [{idx:2d}/{len(rows)}] | on-policy mistakes mined={mined_mistakes}/{idx} | elapsed={time.perf_counter()-t1:.0f}s",
                        flush=True,
                    )
    finally:
        _stop_server(proc2)

    with OUT_ONPOLICY.open("w", encoding="utf-8") as f:
        for row in onpolicy_pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"      Saved {len(onpolicy_pairs)} On-Policy ORPO pairs ({mined_mistakes} live student mistakes!) -> {OUT_ONPOLICY}", flush=True)


if __name__ == "__main__":
    main()
