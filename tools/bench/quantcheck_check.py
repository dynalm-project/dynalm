#!/usr/bin/env python3
"""Optional second check beside quality_check.py, with QuantCheck's questions (issue #79).

QuantCheck (https://github.com/aditi-p31/quantcheck) is not part of DynaLM, and quality_check.py
does not need it. Install it once:

  pip install llm-quantcheck==3.12.0

  python3 tools/bench/quantcheck_check.py --dynalm build/macos-metal/bin/dynalm \\
      --model QUANT.gguf --base BASE_Q4_K_M.gguf --out NEW_DIR [--thinking]

It asks the Q4_K_M file and then the quantization the same questions, each file in its own
`dynalm serve --cpu --mode exact` as in quality_check.py, greedy, seed 42:

  smoke    22 basic questions. One that Q4_K_M passes and the quantization fails: FAIL.
  format   12 questions with a strict answer format, such as a lowercase `yes`. New failures here
           are only a WARN. (Some smoke questions check the format too, and those count as FAIL.)

Use --thinking for models that reason before they answer, such as Qwen3. NEW_DIR keeps the answers.
Exit code: 0 for PASS and WARN, 1 for FAIL, 2 for NO RESULT (a server or QuantCheck did not
finish, or the Q4_K_M file passes no question of a pack, so there is nothing to compare).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality_check  # noqa: E402

PACKS = ("smoke", "format")
THINKING = ["--strip-thinking", "--max-tokens", "2000", "--timeout", "1800"]


def ask(quantcheck: str, url: str, pack: str, out: Path, baseline: Path | None = None, thinking: bool = False) -> dict:
    """Asks one pack and returns QuantCheck's result, {passed, tasks, newly_failed, ...}."""
    summary = out.with_suffix(".json")
    cmd = [quantcheck, "quick", "--base-url", url + "/v1", "--model", "m", "--pack", pack, "--out-dir", str(out),
           "--json", str(summary)]
    # Only the comparison counts: a weak Q4_K_M file is no error, one that passes nothing is.
    cmd += ["--baseline", str(baseline / "record.private.json")] if baseline else ["--min-passed", "1"]
    code = subprocess.run(cmd + (THINKING if thinking else [])).returncode
    # The exit code alone is not proof of a finished run, so the counts come from the result file.
    try:
        report = json.loads(summary.read_text())
        result = report["targets"][0]
        new = result["newly_failed"] if baseline else 0
        done = (report["pack"] == pack and result["state"] == "answered" and code == (1 if new else 0)
                and all(type(n) is int for n in (new, result["passed"], result["tasks"]))
                and 0 <= new <= result["tasks"] and 0 <= result["passed"] <= result["tasks"] > 0)
    except (OSError, ValueError, LookupError, TypeError):
        done = False
    if not done:
        raise RuntimeError(f"QuantCheck gave no result for {out.name} (exit code {code})")
    return result


def verdict(smoke: dict, fmt: dict) -> str:
    return "FAIL" if smoke["newly_failed"] else "WARN" if fmt["newly_failed"] else "PASS"


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional check with QuantCheck (see the module docstring).")
    ap.add_argument("--dynalm", default=os.environ.get("DYNALM", "dynalm"))
    ap.add_argument("--model", required=True, help="the quantization (.gguf)")
    ap.add_argument("--base", required=True, help="the Q4_K_M file of the same model (.gguf)")
    ap.add_argument("--out", required=True, help="a new or empty folder")
    ap.add_argument("--thinking", action="store_true", help="the model reasons before it answers (Qwen3)")
    ap.add_argument("--quantcheck", default="quantcheck", help="the QuantCheck program (default: quantcheck)")
    a = ap.parse_args()
    out = Path(a.out)
    try:
        if not shutil.which(a.quantcheck):
            raise RuntimeError("QuantCheck is not installed. Run: pip install llm-quantcheck==3.12.0")
        if out.exists() and any(out.iterdir()):
            raise RuntimeError(f"{out} is not empty. Give a new folder")
        with quality_check.serving(a.dynalm, a.base, out / "base.server.log") as url:
            base = {p: ask(a.quantcheck, url, p, out / f"base-{p}", None, a.thinking) for p in PACKS}
        with quality_check.serving(a.dynalm, a.model, out / "quant.server.log") as url:
            quant = {p: ask(a.quantcheck, url, p, out / f"quant-{p}", out / f"base-{p}", a.thinking) for p in PACKS}
    except (OSError, RuntimeError) as e:
        print(f"NO RESULT: {e}", file=sys.stderr)
        return 2
    v = verdict(quant["smoke"], quant["format"])
    print(v + ": " + ", ".join(f"{p} {base[p]['passed']} -> {quant[p]['passed']} of {quant[p]['tasks']} "
                               f"({quant[p]['newly_failed']} newly failed)" for p in PACKS))
    return 1 if v == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
