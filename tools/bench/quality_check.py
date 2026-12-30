#!/usr/bin/env python3
"""Functional quality check: does a quantization still solve simple tasks as well as Q4_K_M?

Next-token agreement with llama.cpp and the SHA-256 check both pass for a file whose weights are
bad, because llama.cpp runs the same bad weights (issue #79: an Ollama q3_K_M coder file solved 0
of 164 coding tasks, an imatrix build of the same level solved 81). This check runs a fixed set of
short tasks with checkable answers on a quantization and on the Q4_K_M file of the same model, on
the same server settings, and compares the scores.

  python3 tools/bench/quality_check.py --dynalm build/macos-metal/bin/dynalm \\
      --model QUANT.gguf --base BASE_Q4_K_M.gguf --out DIR [--max-drop 0.10]

Each file runs in its own `dynalm serve --cpu --mode exact` (DynaLM's own CPU kernels: the ggml
CPU path is not repeatable under greedy decoding, #80; without `--mode exact`, `--cpu` picks the
ggml CPU path on chips without SME, such as the M1 to M3), one request at a time, temperature 0, seed 42. A
<think>...</think> block is removed before scoring. For Qwen3 hybrid models ("auto": arch qwen3)
" /no_think" is added to each prompt so the answer fits the token budget.

Verdict: PASS when score(quant) >= score(Q4_K_M) - max_drop (fractions of the task count), else
FAIL. Tasks that one file solves and the other does not are listed. The task set is small (40
tasks) and checks basic ability, not benchmark quality: a FAIL means "look at this file", and a
PASS means it is not broken, not that it is as good as Q4_K_M.

model_sweep.py --quality runs this for each row of a list against its Q4_K_M name.
quantcheck_check.py is an optional second check with other questions; it needs QuantCheck installed.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

# id, prompt, check, expected. Checks: "num" (the number appears in the answer), "word" (one of
# the words appears, case-insensitive, whole word), "exact" (the answer, stripped of quotes and
# final punctuation, equals it; case-sensitive), "regex" (matches, case-sensitive).
TASKS: list[tuple[str, str, str, object]] = [
    ("fact-capital", "What is the capital of France? Answer with one word.", "word", ["paris"]),
    ("fact-planet", "What is the name of the planet that we live on? Answer with the name only.", "word", ["earth"]),
    ("fact-ocean", "What is the largest ocean on Earth? Answer with its name only.", "word", ["pacific"]),
    ("fact-gold", "What is the chemical symbol for gold? Answer with the symbol only.", "word", ["au"]),
    ("fact-shakespeare", "Who wrote Romeo and Juliet? Answer with the author's last name only.", "word", ["shakespeare"]),
    ("fact-jupiter", "What is the largest planet in the solar system? Answer with one word.", "word", ["jupiter"]),
    ("fact-brazil", "What language is mainly spoken in Brazil? Answer with one word.", "word", ["portuguese"]),
    ("fact-yen", "What is the currency of Japan called? Answer with one word.", "word", ["yen"]),
    ("fact-egypt", "On which continent is Egypt? Answer with one word.", "word", ["africa", "african"]),
    ("fact-washington", "Who was the first president of the United States? Answer with the last name only.", "word",
     ["washington"]),
    ("fact-boil", "At how many degrees Celsius does water boil at sea level? Answer with a number only.", "num", 100),
    ("fact-leap", "How many days are in a leap year? Answer with a number only.", "num", 366),
    ("fact-spider", "How many legs does a spider have? Answer with a number only.", "num", 8),
    ("fact-hexagon", "How many sides does a hexagon have? Answer with a number only.", "num", 6),
    ("math-add", "What is 17 + 25? Answer with the number only.", "num", 42),
    ("math-mul", "What is 9 times 8? Answer with the number only.", "num", 72),
    ("math-sub", "What is 1000 - 357? Answer with the number only.", "num", 643),
    ("math-div", "What is 144 divided by 12? Answer with the number only.", "num", 12),
    ("math-pow", "What is 2 to the power of 10? Answer with the number only.", "num", 1024),
    ("math-percent", "What is 15 percent of 200? Answer with the number only.", "num", 30),
    ("math-apples", "Tom has 3 boxes with 12 apples in each box. He gives away 10 apples. How many apples does he "
                    "have left? Answer with the number only.", "num", 26),
    ("math-train", "A train travels at 60 km per hour for 2.5 hours. How many km does it travel? Answer with the "
                   "number only.", "num", 150),
    ("math-equation", "If x + 5 = 12, what is x? Answer with the number only.", "num", 7),
    ("math-average", "What is the average of 4, 8 and 12? Answer with the number only.", "num", 8),
    ("math-sequence", "What number comes next: 2, 4, 8, 16, ...? Answer with the number only.", "num", 32),
    ("math-units", "How many centimeters are in 3 meters? Answer with the number only.", "num", 300),
    ("reason-youngest", "Mary is older than Ann. Ann is older than Sue. Who is the youngest? Answer with the name "
                        "only.", "word", ["sue"]),
    ("reason-opposite", "What is the opposite of hot? Answer with one word.", "word", ["cold"]),
    ("reason-week", "What day comes after Monday? Answer with one word.", "word", ["tuesday"]),
    ("reason-odd", "Which word does not belong: apple, banana, carrot, cherry? Answer with the word only.", "word",
     ["carrot"]),
    ("follow-yes", "Reply with only the word YES in capital letters.", "exact", "YES"),
    ("follow-upper", "Write the word banana in capital letters. Reply with that word only.", "exact", "BANANA"),
    ("follow-reverse", "Spell the word cat backwards. Reply with the result only, in lower case.", "word", ["tac"]),
    ("follow-spanish", "Translate 'thank you' into Spanish. Reply with the translation only.", "word", ["gracias"]),
    ("follow-list", "List three colors separated by commas, nothing else.", "regex", r"^\W*\w+\W*,\s*\w+\W*,\s*\w+\W*$"),
    ("code-len", "What does this Python code print? print(len('hello')) Answer with the output only.", "num", 5),
    ("code-repeat", "What does this Python code print? print(3 * 'ab') Answer with the output only.", "word", ["ababab"]),
    ("code-floordiv", "In Python, what is the value of 7 // 2? Answer with the number only.", "num", 3),
    ("code-def", "Which Python keyword starts a function definition? Answer with the keyword only.", "word", ["def"]),
    ("code-binary", "What is the binary number 101 in decimal? Answer with the number only.", "num", 5),
]

THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def clean(text: str) -> str:
    return THINK.sub("", text).strip()


def passes(answer: str, check: str, expected) -> bool:
    a = clean(answer)
    if check == "num":
        nums = []
        for m in NUM.findall(a):
            try:
                nums.append(float(m.replace(",", "")))
            except ValueError:
                pass
        return float(expected) in nums
    if check == "word":
        return any(re.search(rf"(?<![A-Za-z]){re.escape(w)}(?![A-Za-z])", a, re.I) for w in expected)
    if check == "exact":
        return a.strip().strip("\"'`*").rstrip(".!").strip() == expected
    if check == "regex":
        return re.search(expected, a.strip().strip("`*"), re.S) is not None
    raise ValueError(check)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def post(url: str, body: dict, timeout: int) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


@contextlib.contextmanager
def serving(dynalm: str, model: str, log: Path, threads: int = 0):
    """Serves `model` on the CPU while the block runs. Gives the base URL."""
    port = free_port()
    cmd = [dynalm, "serve", model, "--cpu", "--mode", "exact", "--host", "127.0.0.1", "--port", str(port),
           "--ctx", "4096", "--max-active", "1", "--model-id", "m", "--disable-admin", "--disable-studio",
           "--disable-metrics"]
    if threads:
        cmd += ["--threads", str(threads)]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    try:
        base = f"http://127.0.0.1:{port}"
        t0 = time.time()
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"dynalm serve exited with {proc.returncode} (see {log})")
            try:
                with urllib.request.urlopen(base + "/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:  # noqa: BLE001 -- not up yet
                pass
            if time.time() - t0 > 600:
                raise RuntimeError(f"dynalm serve did not start in 600 s (see {log})")
            time.sleep(1)
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run_tasks(dynalm: str, model: str, log: Path, max_tokens: int = 384, no_think: bool = False,
              threads: int = 0, timeout: int = 300) -> dict:
    """Serves `model` on the CPU and answers every task once. Returns {score, passed, total, answers}."""
    with serving(dynalm, model, log, threads) as base:
        answers = {}
        for tid, prompt, check, expected in TASKS:
            body = {"model": "m", "temperature": 0, "seed": 42, "max_tokens": max_tokens, "stream": False,
                    "messages": [{"role": "user", "content": prompt + (" /no_think" if no_think else "")}]}
            try:
                r = post(base + "/v1/chat/completions", body, timeout)
                text = r["choices"][0]["message"].get("content") or ""
                finish = r["choices"][0].get("finish_reason", "")
            except Exception as e:  # noqa: BLE001 -- a failed request fails its task
                text, finish = "", f"error: {e}"
            answers[tid] = {"answer": text, "finish": finish, "pass": passes(text, check, expected)}
        passed = sum(a["pass"] for a in answers.values())
        return {"score": passed / len(TASKS), "passed": passed, "total": len(TASKS), "answers": answers,
                "settings": {"backend": "cpu", "temperature": 0, "seed": 42, "max_tokens": max_tokens,
                             "no_think": no_think}}


def compare(quant: dict, base: dict, max_drop: float) -> dict:
    """Verdict of a quantization's result against its Q4_K_M result."""
    lost = sorted(t for t in quant["answers"] if base["answers"][t]["pass"] and not quant["answers"][t]["pass"])
    gained = sorted(t for t in quant["answers"] if quant["answers"][t]["pass"] and not base["answers"][t]["pass"])
    drop = base["score"] - quant["score"]
    return {"score": round(quant["score"], 4), "base_score": round(base["score"], 4), "drop": round(drop, 4),
            "passed": quant["passed"], "base_passed": base["passed"], "total": quant["total"],
            "max_drop": max_drop, "verdict": "PASS" if drop <= max_drop + 1e-9 else "FAIL",
            "lost": lost, "gained": gained}


def no_think_for(arch: str, mode: str) -> bool:
    return mode == "on" or (mode == "auto" and arch == "qwen3")


def main() -> int:
    ap = argparse.ArgumentParser(description="Functional quality check (see the module docstring).")
    ap.add_argument("--dynalm", default=os.environ.get("DYNALM", "dynalm"))
    ap.add_argument("--model", required=True, help="the quantization (.gguf)")
    ap.add_argument("--base", required=True, help="the Q4_K_M file of the same model (.gguf)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-drop", type=float, default=0.10)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--arch", default="", help="for --no-think auto (qwen3: on)")
    ap.add_argument("--no-think", choices=["auto", "on", "off"], default="auto")
    a = ap.parse_args()
    out = Path(a.out)
    nt = no_think_for(a.arch, a.no_think)
    q = run_tasks(a.dynalm, a.model, out / "quant.server.log", a.max_tokens, nt)
    b = run_tasks(a.dynalm, a.base, out / "base.server.log", a.max_tokens, nt)
    c = compare(q, b, a.max_drop)
    (out / "quality.json").write_text(json.dumps({"quant": q, "base": b, "compare": c}, indent=1))
    print(json.dumps(c))
    return 0 if c["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
