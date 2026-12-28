#!/usr/bin/env python3
"""Tests for tools/bench/quality_check.py and the quality step of model_sweep.py (no model, no network)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bench"))
import model_sweep  # noqa: E402
import quality_check as qc  # noqa: E402

checks = failures = 0


def check(ok: bool, what: str) -> None:
    global checks, failures
    checks += 1
    if not ok:
        failures += 1
        print(f"FAIL: {what}", file=sys.stderr)


# Scoring.
check(qc.passes("Paris.", "word", ["paris"]), "word, punctuation")
check(not qc.passes("Comparison", "word", ["paris"]), "word must be whole")
check(qc.passes("<think>maybe Lyon</think>\n\nParis", "word", ["paris"]), "think block removed")
check(not qc.passes("<think>Paris? no, it is", "word", ["paris"]), "unfinished think block removed")
check(qc.passes("The answer is 1,024.", "num", 1024), "number with a thousands separator")
check(qc.passes("42", "num", 42) and not qc.passes("420", "num", 42), "number exact")
check(qc.passes("150 km", "num", 150) and qc.passes("x = 7", "num", 7), "number in text")
check(qc.passes("YES", "exact", "YES") and qc.passes('"YES."', "exact", "YES"), "exact, quotes and dot")
check(not qc.passes("Yes", "exact", "YES"), "exact is case-sensitive")
check(qc.passes("red, green, blue", "regex", r"^\W*\w+\W*,\s*\w+\W*,\s*\w+\W*$"), "list regex")
check(not qc.passes("Here are three colors: red, green, blue", "regex", r"^\W*\w+\W*,\s*\w+\W*,\s*\w+\W*$"),
      "list regex: nothing else")
check(len(qc.TASKS) == 40 and len({t[0] for t in qc.TASKS}) == 40, "40 tasks, unique ids")
check(all(t[2] in ("num", "word", "exact", "regex") for t in qc.TASKS), "known check types")

# Comparison.
def result(passing: set) -> dict:
    ans = {t[0]: {"pass": t[0] in passing} for t in qc.TASKS}
    n = len(passing)
    return {"score": n / len(qc.TASKS), "passed": n, "total": len(qc.TASKS), "answers": ans}


ids = [t[0] for t in qc.TASKS]
base = result(set(ids[:30]))
c = qc.compare(result(set(ids[:26])), base, 0.10)
check(c["verdict"] == "PASS" and c["lost"] == sorted(ids[26:30]) and c["gained"] == [], "4 of 40 lost: PASS at 0.10")
c = qc.compare(result(set(ids[:25])), base, 0.10)
check(c["verdict"] == "FAIL" and c["drop"] == 0.125, "5 of 40 lost: FAIL")
c = qc.compare(result(set(ids[:29]) | {ids[35]}), base, 0.0)
check(c["verdict"] == "PASS" and c["gained"] == [ids[35]] and c["lost"] == [ids[29]], "same score, one swap")
check(qc.no_think_for("qwen3", "auto") and not qc.no_think_for("llama", "auto") and qc.no_think_for("llama", "on"),
      "no_think auto")

# Names: the Q4_K_M name of a quantization's name.
for name, base_name in [("qwen3:8b-q3_k_m", "qwen3:8b"), ("qwen3:8b-q8_0", "qwen3:8b"),
                        ("deepseek-r1:8b-0528-qwen3-q5_k_m", "deepseek-r1:8b-0528-qwen3"),
                        ("qwen3:8b-ud-q4_k_xl", "qwen3:8b"), ("gemma3:12b-bf16", "gemma3:12b"),
                        ("qwen3:8b", "qwen3:8b")]:
    check(model_sweep.base_short_name(name) == base_name, f"base of {name}: {model_sweep.base_short_name(name)}")

# The list of other quantizations: 20 families x Q8_0, Q5_K_M, Q3_K_M, each with its Q4_K_M row.
rows = model_sweep.load_list(HERE / "bench" / "quants-top20.tsv")
base_rows = {r["short_name"]: r for r in model_sweep.load_list(HERE / "bench" / "models-200.tsv")}
check(len(rows) == 60, f"60 rows, got {len(rows)}")
check(len({r["short_name"] for r in rows}) == len(rows), "unique names")
fams = {}
for r in rows:
    b = model_sweep.base_short_name(r["short_name"])
    check(b in base_rows and base_rows[b]["quant"] == "Q4_K_M", f"{r['short_name']}: Q4_K_M row {b}")
    check(r["short_name"].endswith("-" + r["quant"].lower()), f"{r['short_name']}: suffix is the quant")
    check(float(r["size_gb"]) > 0 and r["gguf_repo"].count("/") == 1, f"{r['short_name']}: size and repo")
    fams.setdefault(b.split(":")[0], set()).add(r["quant"])
check(len(fams) == 20 and all(q == {"Q8_0", "Q5_K_M", "Q3_K_M"} for q in fams.values()), "20 families, 3 quants each")
check(all(r["gguf_repo"].startswith(("bartowski/", "unsloth/", "mradermacher/")) and
          (not r["gguf_repo"].startswith("mradermacher/") or "-i1-" in r["gguf_repo"])
          for r in rows if r["quant"] == "Q3_K_M"), "Q3_K_M rows are imatrix builds")

if failures:
    print(f"{failures} of {checks} checks failed", file=sys.stderr)
    sys.exit(1)
print(f"all quality check tests passed ({checks} checks)")
