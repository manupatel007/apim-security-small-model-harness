from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

MERGED_DIR = Path("models/work/apim-0.5b-surgical-lora-merged")
F16_GGUF = Path("models/work/apim-0.5b-surgical-f16.gguf")
IMATRIX_FILE = Path("models/work/apim-0.5b-imatrix.dat")
CALIB_FILE = Path("training/data/imatrix_calib.txt")
OUT_Q4 = Path("models/apim-auditor-0.5b-surgical-imatrix-q4_k_m.gguf")
OUT_Q5 = Path("models/apim-auditor-0.5b-surgical-imatrix-q5_k_m.gguf")

CONVERT_SCRIPT = Path(".runtime/llama_convert/convert_hf_to_gguf.py")
LLAMA_IMATRIX = Path(".runtime/llama.cpp/llama-imatrix.exe")
LLAMA_QUANTIZE = Path(".runtime/llama.cpp/llama-quantize.exe")


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> None:
    t0 = time.perf_counter()
    env = dict(os.environ)
    env.pop("NO_LOCAL_GGUF", None)

    print("[1/3] Converting merged HF weights -> F16 GGUF...")
    _run(
        [
            sys.executable,
            str(CONVERT_SCRIPT),
            str(MERGED_DIR),
            "--outfile",
            str(F16_GGUF),
            "--outtype",
            "f16",
        ],
        env=env,
    )

    print("[2/3] Computing APIM-domain Importance Matrix (llama-imatrix)...")
    _run(
        [
            str(LLAMA_IMATRIX),
            "-m",
            str(F16_GGUF),
            "-f",
            str(CALIB_FILE),
            "-o",
            str(IMATRIX_FILE),
            "-c",
            "512",
            "--chunks",
            "32",
            "-t",
            "6",
        ]
    )

    print("[3/3] Quantizing with Importance Matrix -> Q4_K_M and Q5_K_M GGUF...")
    _run(
        [
            str(LLAMA_QUANTIZE),
            "--imatrix",
            str(IMATRIX_FILE),
            str(F16_GGUF),
            str(OUT_Q4),
            "Q4_K_M",
        ]
    )
    _run(
        [
            str(LLAMA_QUANTIZE),
            "--imatrix",
            str(IMATRIX_FILE),
            str(F16_GGUF),
            str(OUT_Q5),
            "Q5_K_M",
        ]
    )

    print(
        f"Done in {(time.perf_counter() - t0) / 60:.1f} min!\n"
        f"  Q4_K_M: {OUT_Q4} ({OUT_Q4.stat().st_size / 1e6:.1f} MB)\n"
        f"  Q5_K_M: {OUT_Q5} ({OUT_Q5.stat().st_size / 1e6:.1f} MB)"
    )


if __name__ == "__main__":
    main()
