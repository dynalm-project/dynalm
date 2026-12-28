#!/usr/bin/env python3
"""Model sweep: every short-name candidate, end to end, against llama.cpp and Ollama.

  DYNALM=build/macos-metal/bin/dynalm LLAMA_BIN=<llama.cpp bin dir> \\
    python3 tools/bench/model_sweep.py --out DIR --min-gb 0 --max-gb 6 \\
      [--list tools/bench/models-200.tsv] [--names a,b] [--kind dense|moe] [--limit N]
      [--engines dynalm,llama,ollama] [--devices gpu,cpu] [--rounds 1] [--speed-max-gb 16]
      [--chunks 4] [--no-speed] [--no-parity] [--keep] [--dry-run]
      [--quality [--quality-base-list tools/bench/models-200.tsv] [--quality-max-drop 0.10]]

  LLAMA_BIN     directory with llama-server and llama-perplexity (a release, e.g. b11695)
  LLAMA_COMMIT  its version, for the manifests (default: the directory name)
  OLLAMA        the ollama binary (default: on PATH)
  HF_TOKEN      gated repos
  MODELS_DIR    where downloads go (default DIR/models; files found there already are kept)

The list (tools/bench/models-200.tsv) has one row per short name: the GGUF repo, the default
quantization and its size. Rows are taken in list order (smallest first) within --min-gb < size
<= --max-gb (--min-gb 0 includes the smallest). One model at a time, so the disk needs only the
largest model (plus Ollama's copy of it):

  1. resolve   the Hugging Face file list of the repo: the .gguf of the quantization (the first
               part when the file is split). Side files (mmproj, MTP) are not taken.
  2. check     `dynalm pull --check` (reads 256 KiB): architecture and tokenizer.
  3. download  `dynalm pull`; time and MB/s; SHA-256 of the file.
  4. smoke     `dynalm run`, a fixed chat prompt, greedy, 32 tokens, on --backend auto (the GPU when
               it runs the model), cpu (DynaLM's CPU kernels) and exact (the reference kernels,
               DD-053): status, device, tok/s, whether the text is readable (not empty, valid
               UTF-8, mostly printable, not one token repeated) and whether auto and cpu give
               exact's text (reported, not gated: kernels may choose differently at a near-tie).
               The model's step 4 passes when cpu (or auto) gives readable text.
  5. speed     tools/bench/baseline.sh on this file: DynaLM, llama.cpp (llama-server) and Ollama
               (`ollama serve` on its own port and model store, the same GGUF), one server at a
               time, the same client (`dynalm benchmark --url`), the same prompts, on each device.
               Waits for AC power and a quiet machine before each server (REQUIRE_AC=0 to skip:
               then the results are labelled uncontrolled). Per point: first token p50/p95,
               output tok/s, gap between tokens p50/p99, whole request p50; peak RSS per server
               (/usr/bin/time -l). Points: 1 user with a 512-token prompt (SINGLE_PROMPTS),
               and 4 users (CPU_CONC, GPU_CONC) with 512-token prompts; 128 output tokens.
               Skipped above --speed-max-gb (a 24 GB machine swaps when a larger model and its
               4-user KV cache are loaded; a swapping run is not a measurement and can stall the
               machine). Skipped models are listed, never estimated.
  6. parity    tools/bench/llama_parity.py: teacher-forced next-token agreement with llama.cpp
               (llama-perplexity) on the same token ids, --chunks chunks of 512 tokens of
               wikitext-2, on Metal and the CPU: top-1 agreement, mean KL, both perplexities.
               This is agreement with llama.cpp, not task quality.
  6b. quality  (--quality; for lists of other quantizations such as tools/bench/quants-top20.tsv)
               tools/bench/quality_check.py: 40 short tasks with checkable answers, on this file and
               on the Q4_K_M file of the same model (the short name without its -<quant> suffix, from
               --quality-base-list), each in `dynalm serve --cpu`, greedy. PASS when the score drops
               by at most --quality-max-drop (default 0.10 = 4 of 40 tasks). The Q4_K_M result is
               kept in DIR/quality-base/ and shared by the quantizations of one model. Catches files
               whose weights are bad, which parity cannot see (llama.cpp runs the same weights).
  7. clean     the GGUF (when this run downloaded it), Ollama's copy and the binary copies.

Output: DIR/results.jsonl (one JSON object per model, appended as each finishes, so a run can be
stopped and restarted: models already in it are skipped), DIR/results.tsv and DIR/summary.md
(rewritten after every model), DIR/<short name>/ (logs, baseline.sh and parity runs), and
DIR/sweep.log (everything printed). Nothing is estimated: a missing step leaves its fields empty
with the reason in "notes".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import quality_check  # noqa: E402
import report  # noqa: E402

PROMPT = "Write one sentence about the ocean."
SMOKE_PATHS = {"auto": ["--backend", "auto"], "cpu": ["--backend", "cpu"], "exact": ["--backend", "cpu", "--mode", "exact"]}
RSS = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)
SERVER_LOG = re.compile(r"(?P<model>.+)-(?P<dev>cpu|gpu)-(?P<eng>dynalm|llama|ollama)-r(?P<round>\d+)\.server\.log$")
ENGINES = ("dynalm", "llama", "ollama")
LOG: Path | None = None


def say(tag: str, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} [{tag}] {msg}"
    print(line, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(line + "\n")


def run(cmd: list[str], log: Path, timeout: int, tag: str, stdout: Path | None = None,
        env: dict | None = None, echo: bool = False) -> int:
    """Runs cmd with a time limit, printing the command; output to log (or stdout file).
    echo: also stream each output line to the console (long steps). 124 = timed out."""
    say(tag, "$ " + " ".join(cmd))
    t0 = time.time()
    try:
        with open(log, "w") as lf, (open(stdout, "w") if stdout else open(os.devnull, "w")) as of:
            p = subprocess.Popen(cmd, stdout=of if stdout else subprocess.PIPE, stderr=lf if stdout else subprocess.STDOUT,
                                 text=True, env={**os.environ, **(env or {})})
            if not stdout:
                for line in p.stdout:
                    lf.write(line)
                    lf.flush()
                    if echo:
                        print("    | " + line.rstrip(), flush=True)
            try:
                code = p.wait(timeout=max(1, timeout - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                code = 124
    except OSError as e:
        with open(log, "a") as lf:
            lf.write(f"cannot run {cmd[0]}: {e}\n")
        code = 127
    say(tag, f"  exit {code} after {time.time() - t0:.0f}s" + (" (TIMED OUT)" if code == 124 else "") + f", log {log}")
    return code


def hf_json(url: str, token: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def resolve(repo: str, quant: str, token: str) -> tuple[str | None, int, str]:
    """(path in repo, bytes, note): the .gguf of the quantization; split files: the first part."""
    try:
        files = hf_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true", token)
    except urllib.error.HTTPError as e:
        return None, 0, f"file list: HTTP {e.code}"
    except Exception as e:  # noqa: BLE001
        return None, 0, f"file list: {e}"
    q = re.compile(rf"(^|[-_./]){re.escape(quant)}([-_.]|$)", re.I)
    cand = [f for f in files if f.get("type") == "file" and f["path"].lower().endswith(".gguf")
            and q.search(f["path"].rsplit("/", 1)[-1]) and not re.search(r"mmproj|mtp", f["path"], re.I)]
    if not cand:
        return None, 0, f"no {quant} .gguf in {repo}"
    parts = [f for f in cand if re.search(r"-\d{5}-of-\d{5}\.gguf$", f["path"])]
    if parts:
        first = sorted(f for f in parts if "-00001-of-" in f["path"])
        total = sum(f.get("size", 0) for f in parts)
        return (first[0]["path"], total, f"split into {len(parts)} parts") if first else (None, 0, "split without part 1")
    cand.sort(key=lambda f: len(f["path"]))
    return cand[0]["path"], cand[0].get("size", 0), ""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def readable(text: str) -> tuple[bool, str]:
    """A screen for broken output, not a quality score."""
    t = text.strip()
    if not t:
        return False, "empty"
    if "�" in t:
        return False, "invalid UTF-8"
    printable = sum(1 for c in t if c.isprintable() or c in "\n\t") / len(t)
    if printable < 0.9:
        return False, f"{printable:.0%} printable"
    letters = sum(1 for c in t if unicodedata.category(c).startswith("L"))
    if letters < 8:
        return False, f"{letters} letters"
    words = t.split()
    if len(words) >= 6 and len(set(words)) <= 2:
        return False, "one word repeated"
    return True, "ok"


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 2**30


def ram_gb() -> float:
    try:
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    except ValueError:
        return float(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / 2**30


def conditions() -> str:
    load = os.getloadavg()[0]
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout if sys.platform == "darwin" else ""
    return f"{'AC' if 'AC Power' in batt else 'battery' if batt else '?'}, load {load:.1f}"


class Sweep:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.out = Path(a.out).resolve()
        self.dynalm = a.dynalm
        self.build = Path(a.dynalm).resolve().parent.parent
        self.llama_bin = Path(os.environ.get("LLAMA_BIN", "")) if os.environ.get("LLAMA_BIN") else None
        self.ollama = os.environ.get("OLLAMA") or shutil.which("ollama") or ""
        self.token = os.environ.get("HF_TOKEN", "")
        self.models_dir = Path(os.environ.get("MODELS_DIR") or self.out / "models")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.text = Path(a.text)

    # 6b. quality: this file against the Q4_K_M file of the same model
    def quality(self, path: Path, d: Path, tag: str, R: dict, row: dict) -> None:
        base_name = base_short_name(row["short_name"])
        base_rows = {r["short_name"]: r for r in load_list(Path(self.a.quality_base_list))}
        base = base_rows.get(base_name)
        if base is None or base_name == row["short_name"]:
            R["notes"].append(f"quality: no Q4_K_M row '{base_name}' in {Path(self.a.quality_base_list).name}")
            say(tag, R["notes"][-1])
            return
        nt = quality_check.no_think_for(row.get("arch", ""), self.a.quality_no_think)
        qdir = self.out / "quality-base"
        qdir.mkdir(parents=True, exist_ok=True)
        cache = qdir / (base_name.replace(":", "_").replace("/", "_") + ".json")
        b = json.loads(cache.read_text()) if cache.exists() else None
        if b is None or b.get("settings", {}).get("max_tokens") != self.a.quality_max_tokens or \
                b.get("settings", {}).get("no_think") != nt or b.get("total") != len(quality_check.TASKS):
            f, _, note = resolve(base["gguf_repo"], base["quant"], self.token)
            if not f:
                R["notes"].append(f"quality: Q4_K_M file of {base_name} not found ({note})")
                return
            local = self.models_dir / Path(f).name
            fetched = not local.exists()
            if fetched:
                say(tag, f"quality: downloading the Q4_K_M file of {base_name}")
                code = run([self.dynalm, "pull", f"{base['gguf_repo']}/{f}", "-o", str(self.models_dir)],
                           d / "quality-base-pull.log", self.a.pull_timeout, tag)
                if code != 0 or not local.exists():
                    R["notes"].append(f"quality: pull of {base_name} failed (exit {code})")
                    return
            try:
                say(tag, f"quality: {len(quality_check.TASKS)} tasks on {base_name} ({base['quant']})")
                b = quality_check.run_tasks(self.dynalm, str(local), d / "quality-base.server.log",
                                            self.a.quality_max_tokens, nt)
                b.update(short_name=base_name, file=f, sha256=sha256(local))
                cache.write_text(json.dumps(b, indent=1))
            finally:
                if fetched and not self.a.keep:
                    local.unlink(missing_ok=True)
        say(tag, f"quality: {len(quality_check.TASKS)} tasks on {row['short_name']} ({row['quant']})")
        q = quality_check.run_tasks(self.dynalm, str(path), d / "quality.server.log", self.a.quality_max_tokens, nt)
        (d / "quality.json").write_text(json.dumps(q, indent=1))
        c = quality_check.compare(q, b, self.a.quality_max_drop)
        c["base_name"] = base_name
        R["quality"] = c
        say(tag, f"quality: {c['passed']}/{c['total']} vs {base_name} {c['base_passed']}/{c['total']}: {c['verdict']}"
                 f" (lost {', '.join(c['lost']) or '-'}; gained {', '.join(c['gained']) or '-'})")

    # 4. smoke
    def smoke(self, path: Path, d: Path, tag: str, R: dict) -> None:
        texts = {}
        for name, opts in SMOKE_PATHS.items():
            txt, log = d / f"smoke-{name}.txt", d / f"smoke-{name}.log"
            say(tag, f"smoke {name}: {' '.join(opts)}, {self.a.tokens} tokens, greedy")
            cmd = [self.dynalm, "run", str(path), *opts, "-p", PROMPT, "-n", str(self.a.tokens), "--temp", "0", "--ctx", "2048"]
            code = run(cmd, log, self.a.run_timeout, tag, stdout=txt)
            lt = log.read_text(errors="replace")
            if code != 0 and "no recognized chat template" in lt:
                # Base models (and chat models whose template DynaLM does not recognize): the prompt as-is.
                if "chat template: not recognized, smoke used --raw" not in R["notes"]:
                    R["notes"].append("chat template: not recognized, smoke used --raw")
                say(tag, f"smoke {name}: no recognized chat template; again with --raw")
                code = run(cmd + ["--raw"], log, self.a.run_timeout, tag, stdout=txt)
                lt = log.read_text(errors="replace")
            dev = re.findall(r"Device: (?:compiled/)?([A-Za-z-]+/[^,\n]*)", lt)
            tps = re.findall(r"generated \d+ tok, ([0-9.]+) tok/s", lt)
            out = txt.read_text(errors="replace") if txt.exists() else ""
            ok, why = readable(out) if code == 0 else (False, "timeout" if code == 124 else f"exit {code}")
            R[f"smoke_{name}"] = "ok" if ok else f"fail: {why}"
            R[f"smoke_{name}_device"] = dev[-1].strip() if dev else ""
            R[f"smoke_{name}_tok_s"] = float(tps[-1]) if tps else None
            if ok:
                texts[name] = out
            err = "" if code == 0 else " | " + (re.findall(r"(?im)^.*(?:error|unsupported|not supported).*$", lt) or [""])[0][:160]
            say(tag, f"smoke {name}: {R[f'smoke_{name}']}, device {R[f'smoke_{name}_device'] or '?'}, "
                     f"{R[f'smoke_{name}_tok_s'] or '-'} tok/s{err}")
            say(tag, f"  text: {out.strip()[:200]!r}")
        for name in ("auto", "cpu"):
            if name in texts and "exact" in texts:
                R[f"{name}_matches_exact"] = texts[name] == texts["exact"]
        R["smoke"] = "pass" if ("cpu" in texts or "auto" in texts) else "fail"

    # 5. speed
    def speed(self, path: Path, d: Path, tag: str, R: dict) -> None:
        run_dir = d / "speed"
        if (run_dir / "manifest.txt").exists():
            shutil.rmtree(run_dir)  # an interrupted earlier attempt: baseline.sh refuses a used dir
        engines = [e for e in self.a.engines if e != "llama" or self.llama_bin]
        if "llama" in self.a.engines and not self.llama_bin:
            R["notes"].append("llama.cpp skipped: LLAMA_BIN not set")
        if "ollama" in engines and not self.ollama:
            engines.remove("ollama")
            R["notes"].append("Ollama skipped: ollama not found")
        env = {
            "SERVER": self.dynalm, "CLIENT": self.dynalm, "MODELS_DIR": str(path.parent),
            "LLAMA": str(self.llama_bin / "llama-server") if self.llama_bin else "",
            "LLAMA_COMMIT": os.environ.get("LLAMA_COMMIT", self.llama_bin.name if self.llama_bin else ""),
            "OLLAMA": self.ollama, "DYNALM_BUILD": str(self.build),
            "SINGLE_PROMPTS": os.environ.get("SINGLE_PROMPTS", "512"), "SINGLE_REQ": os.environ.get("SINGLE_REQ", "3"),
            "CPU_CONC": os.environ.get("CPU_CONC", "4"), "GPU_CONC": os.environ.get("GPU_CONC", "4"),
            "MULTI_MIN": os.environ.get("MULTI_MIN", "8"), "MULTI_PER_USER": os.environ.get("MULTI_PER_USER", "2"),
        }
        stem = path.name[:-5]
        say(tag, f"speed: {', '.join(engines)} on {', '.join(self.a.devices)}, {self.a.rounds} round(s) "
                 f"(waits for AC power and load < 3 unless REQUIRE_AC=0)")
        code = run(["bash", str(HERE / "baseline.sh"), "--out", str(run_dir), "--models", stem, "--devices",
                    ",".join(self.a.devices), "--engines", ",".join(engines), "--rounds", str(self.a.rounds)],
                   d / "speed.log", self.a.speed_timeout, tag, env=env, echo=True)
        if code != 0:
            R["notes"].append(f"baseline.sh exit {code}")
        errs = run_dir / "errors.txt"
        if errs.exists():
            for line in errs.read_text().splitlines():
                R["notes"].append(line)
                say(tag, f"speed error: {line}")
        cl = run_dir / "conditions.log"
        starts = [l for l in cl.read_text().splitlines() if " start: " in l] if cl.exists() else []
        R["speed_conditions"] = {"server_starts": len(starts), "on_battery": sum("BATTERY" in l for l in starts),
                                 "uncontrolled": sum("[uncontrolled]" in l for l in starts)}
        pts = report.load(run_dir) if run_dir.exists() else {}
        rss: dict = {}
        for f in sorted(run_dir.glob("*.server.log")):
            m = SERVER_LOG.match(f.name)
            v = RSS.search(f.read_text(errors="replace")) if m else None
            if v:
                rss.setdefault((m["dev"], m["eng"]), []).append(int(v.group(1)) / 2**30)
        S: dict = {}
        for (model, dev, conc, prompt), engs in pts.items():
            for eng, rounds in engs.items():
                good = [d0 for d0, ok in rounds.values() if ok]
                if not good:
                    S[f"{dev}_c{conc}_p{prompt}_{eng}"] = {"comparable": False}
                    continue
                med = lambda g: statistics.median(g(x) for x in good)  # noqa: E731
                S[f"{dev}_c{conc}_p{prompt}_{eng}"] = {
                    "comparable": len(good) == len(rounds), "rounds": len(good),
                    "output_tok_s": round(med(lambda x: x["output_tok_s"]), 2),
                    "ttft_p50_ms": round(med(lambda x: x["ttft_ms"]["p50"]), 1),
                    "ttft_p95_ms": round(med(lambda x: x["ttft_ms"]["p95"]), 1),
                    "itl_p50_ms": round(med(lambda x: x["itl_ms"]["p50"]), 2),
                    "itl_p99_ms": round(med(lambda x: x["itl_ms"]["p99"]), 2),
                    "e2e_p50_ms": round(med(lambda x: x["e2e_ms"]["p50"]), 1),
                }
        for (dev, eng), v in rss.items():
            S[f"{dev}_peak_rss_gb_{eng}"] = round(max(v), 2)
        R["speed"] = S
        for dev in self.a.devices:
            parts = []
            for eng in ENGINES:
                one = S.get(f"{dev}_c1_p512_{eng}", {})
                four = next((v for k, v in S.items() if k.startswith(f"{dev}_c4_") and k.endswith(f"_{eng}")), {})
                if one or four:
                    parts.append(f"{eng}: 1 user {one.get('output_tok_s', '-')} tok/s, first token "
                                 f"{one.get('ttft_p50_ms', '-')} ms, 4 users {four.get('output_tok_s', '-')} tok/s, "
                                 f"peak {S.get(f'{dev}_peak_rss_gb_{eng}', '-')} GiB")
            say(tag, f"speed {dev}: " + (" | ".join(parts) if parts else "no results"))
        shutil.rmtree(run_dir / "bin", ignore_errors=True)
        shutil.rmtree(run_dir / "ollama-models", ignore_errors=True)

    # 6. parity
    def parity(self, path: Path, d: Path, tag: str, R: dict) -> None:
        pdir = d / "parity"
        shutil.rmtree(pdir, ignore_errors=True)
        paths = ",".join(p for p in ("metal" if "gpu" in self.a.devices else "", "cpu" if "cpu" in self.a.devices else "") if p)
        say(tag, f"parity: llama_parity.py, {self.a.chunks} chunks of 512 tokens, paths {paths}")
        code = run([sys.executable, str(HERE / "llama_parity.py"), "--out", str(pdir), "--text", str(self.text),
                    "--model", str(path), "--paths", paths, "--chunks", str(self.a.chunks), "--no-repeat",
                    "--build", str(self.build), "--llama-bin", str(self.llama_bin)],
                   d / "parity.log", self.a.parity_timeout, tag, echo=True)
        pj = pdir / "parity.json"
        rows = json.loads(pj.read_text())["rows"] if pj.exists() else []
        P = {}
        for r in rows:
            if "error" in r:
                P[r["path"]] = {"error": r["error"]}
            else:
                P[r["path"]] = {"top1": round(r["top1"], 2), "kl_mean": r["kl_mean"], "ppl_dynalm": round(r["ppl_dynalm"], 3),
                                "ppl_llama": round(r["ppl_llama"], 3), "setup_ok": r["setup_ok"],
                                "verdict": "SETUP MISMATCH" if not r["setup_ok"] else ("PASS" if r["top1"] >= r["target"] else "FAIL"),
                                "target": r["target"]}
            say(tag, f"parity {r['path']}: {P[r['path']]}")
        if not rows:
            R["notes"].append(f"parity: no result (exit {code})")
        shutil.rmtree(pdir / "kld", ignore_errors=True)  # full-vocabulary log-probabilities, ~1 GB per model
        R["parity"] = P

    def one(self, row: dict, n: int, total: int) -> dict:
        tag = row["short_name"]
        say(tag, f"===== [{n}/{total}] {tag}: {row['gguf_repo']} {row['quant']} {row['size_gb']} GB, "
                 f"{row['arch']} ({row['kind']}); {conditions()}, disk free {free_gb(self.models_dir):.0f} GB")
        d = self.out / tag.replace(":", "_").replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        R: dict = {k: row[k] for k in ("short_name", "gguf_repo", "quant", "size_gb", "arch", "kind")}
        R.update(notes=[], started=time.strftime("%Y-%m-%dT%H:%M:%S"))
        t0 = time.time()
        # 1. resolve
        f, size, note = resolve(row["gguf_repo"], row["quant"], self.token)
        say(tag, f"resolve: {f or 'none'} ({size / 2**30:.2f} GiB) {note}")
        if note:
            R["notes"].append(note)
        R["file"] = f
        if not f:
            R["status"] = "not found"
            return R
        need = size / 2**30 * (2 if "ollama" in self.a.engines and not self.a.no_speed else 1) + 10
        if free_gb(self.models_dir) < need:
            R["status"] = "skipped: disk"
            R["notes"].append(f"needs {need:.0f} GB free, has {free_gb(self.models_dir):.0f}")
            say(tag, R["notes"][-1])
            return R
        entry = f"{row['gguf_repo']}/{f}"
        # 2. check
        code = run([self.dynalm, "pull", "--check", entry], d / "check.log", 180, tag)
        ct = (d / "check.log").read_text(errors="replace")
        say(tag, "check: " + (ct.strip().splitlines() or ["(no output)"])[-1][:200])
        if code != 0:
            R["status"] = "unsupported"
            R["notes"].append("check: " + (ct.strip().splitlines() or [""])[-1][:200])
            return R
        # 3. download
        local = self.models_dir / Path(f).name
        downloaded = not local.exists()
        if downloaded:
            t1 = time.time()
            code = run([self.dynalm, "pull", entry, "-o", str(self.models_dir)], d / "pull.log", self.a.pull_timeout, tag)
            dt = time.time() - t1
            if code != 0 or not local.exists():
                R["status"] = "download failed"
                R["notes"].append(f"pull exit {code}")
                return R
            R["download_s"] = round(dt)
            R["download_mb_s"] = round(local.stat().st_size / 2**20 / max(dt, 1), 1)
            say(tag, f"download: {local.stat().st_size / 2**30:.2f} GiB in {dt:.0f}s ({R['download_mb_s']} MB/s)")
        else:
            say(tag, f"download: already present, kept after the run: {local}")
        R["file_gib"] = round(sum(p.stat().st_size for p in local.parent.glob(local.name.split("-00001-of-")[0] + "*")
                                  if p.name.endswith(".gguf")) / 2**30, 2)
        R["sha256"] = sha256(local)
        say(tag, f"sha256 {R['sha256']}")
        try:
            # 4. smoke
            self.smoke(local, d, tag, R)
            if R["smoke"] != "pass":
                R["status"] = "smoke failed"
                return R
            # 5. speed
            if self.a.no_speed:
                R["notes"].append("speed: not run (--no-speed)")
            elif R["file_gib"] > self.a.speed_max_gb:
                R["notes"].append(f"speed: skipped, {R['file_gib']} GiB > --speed-max-gb {self.a.speed_max_gb}")
                say(tag, R["notes"][-1])
            else:
                self.speed(local, d, tag, R)
            # 6. parity
            if self.a.no_parity:
                R["notes"].append("parity: not run (--no-parity)")
            elif not (self.llama_bin and self.text.exists()):
                R["notes"].append("parity: skipped (LLAMA_BIN or --text missing)")
            elif R["file_gib"] > self.a.speed_max_gb:
                R["notes"].append("parity: skipped (above --speed-max-gb)")
            else:
                self.parity(local, d, tag, R)
            # 6b. quality
            if self.a.quality:
                self.quality(local, d, tag, R, row)
            R["status"] = "pass"
            if R.get("quality", {}).get("verdict") == "FAIL":
                R["status"] = "quality failed"
        finally:
            # 7. clean
            if downloaded and not self.a.keep:
                parts = [local] + (list(local.parent.glob(local.name.split("-00001-of-")[0] + "-0*-of-*.gguf"))
                                   if "-00001-of-" in local.name else [])
                for p in parts:
                    p.unlink(missing_ok=True)
                if local.exists():
                    R["notes"].append(f"could not delete {local}")
                say(tag, f"deleted {local.name} (downloaded by this run)")
            R["seconds"] = round(time.time() - t0)
        return R


# ---------------------------------------------------------------- summary
def gmean(v: list[float]) -> float | None:
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else None


def fmt(x, nd=1) -> str:
    return "–" if x is None or x == "" else f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def summarize(out: Path, results: list[dict], a: argparse.Namespace, header: list[str]) -> None:
    cols = ["short_name", "status", "size_gb", "arch", "kind", "smoke_auto", "smoke_auto_device", "smoke_auto_tok_s",
            "smoke_cpu", "smoke_cpu_tok_s", "auto_matches_exact", "cpu_matches_exact"]
    spk = []
    for dev in a.devices:
        for eng in ENGINES:
            spk += [(f"{dev}_c1_p512_{eng}", "output_tok_s", f"{dev}_1user_tok_s_{eng}"),
                    (f"{dev}_c1_p512_{eng}", "ttft_p50_ms", f"{dev}_ttft_p50_ms_{eng}"),
                    (f"{dev}_c1_p512_{eng}", "itl_p50_ms", f"{dev}_itl_p50_ms_{eng}"),
                    (f"{dev}_c4_p512_{eng}", "output_tok_s", f"{dev}_4user_tok_s_{eng}"),
                    (None, f"{dev}_peak_rss_gb_{eng}", f"{dev}_peak_rss_gb_{eng}")]
    pcols = [f"parity_{p}_{k}" for p in ("metal", "cpu") for k in ("top1", "kl_mean", "verdict")]
    qcols = ["quality_score", "quality_base_score", "quality_verdict"]
    with open(out / "results.tsv", "w") as f:
        f.write("\t".join(cols + [c[2] for c in spk] + pcols + qcols + ["seconds", "notes"]) + "\n")
        for R in results:
            S, P = R.get("speed", {}), R.get("parity", {})
            v = [R.get(c, "") for c in cols]
            v += [S.get(k, {}).get(m) if k else S.get(m) for k, m, _ in spk]
            v += [P.get(p, {}).get(k, "") for p in ("metal", "cpu") for k in ("top1", "kl_mean", "verdict")]
            Q = R.get("quality", {})
            v += [Q.get("score", ""), Q.get("base_score", ""), Q.get("verdict", "")]
            v += [R.get("seconds", ""), "; ".join(R.get("notes", []))]
            f.write("\t".join("" if x is None else str(x) for x in v) + "\n")

    L = ["# DynaLM model sweep", "", *header, ""]
    st = {}
    for R in results:
        st[R.get("status", "?")] = st.get(R.get("status", "?"), 0) + 1
    L += ["Models: " + ", ".join(f"{k} {v}" for k, v in sorted(st.items())) + f" (of {len(results)}).", ""]
    for dev in a.devices:
        for other in ("llama", "ollama"):
            for key, lab in ((f"{dev}_c1_p512", "1 user output tok/s"), (f"{dev}_c4_p512", "4 users output tok/s")):
                r = [R["speed"][f"{key}_dynalm"]["output_tok_s"] / R["speed"][f"{key}_{other}"]["output_tok_s"]
                     for R in results if R.get("speed", {}).get(f"{key}_dynalm", {}).get("comparable")
                     and R["speed"].get(f"{key}_{other}", {}).get("comparable")]
                g = gmean(r)
                if g:
                    L.append(f"- {dev.upper()}, {lab}: DynaLM / {report.LABEL[other]} geometric mean **{g:.2f}x** over "
                             f"{len(r)} models (min {min(r):.2f}x, max {max(r):.2f}x)")
    L += ["", "Ratios > 1: DynaLM faster. Each model's numbers are the median over its rounds; one round is a "
          "screen, not a release result (tools/bench/report.py needs 2+ rounds for a verdict).", ""]
    for dev in a.devices:
        L += [f"## {dev.upper()}", "",
              "| Model | Size GB | Smoke | 1 user tok/s D / L / O | First token ms D / L / O | 4 users tok/s D / L / O | "
              "Peak GiB D / L / O | Top-1 vs llama.cpp | Notes |", "|---|---|---|---|---|---|---|---|---|"]
        for R in results:
            S = R.get("speed", {})
            tri = lambda key, m, nd=1: " / ".join(fmt(S.get(f"{key}_{e}", {}).get(m), nd) for e in ENGINES)  # noqa: E731
            rss = " / ".join(fmt(S.get(f"{dev}_peak_rss_gb_{e}"), 1) for e in ENGINES)
            p = R.get("parity", {}).get("metal" if dev == "gpu" else "cpu", {})
            par = f"{p['top1']:.2f}% {p['verdict']}" if "top1" in p else (p.get("error", "–")[:40] if p else "–")
            smoke = R.get("smoke_auto" if dev == "gpu" else "smoke_cpu", R.get("status", "–"))
            L.append(f"| {R['short_name']} | {R['size_gb']} | {smoke} | {tri(f'{dev}_c1_p512', 'output_tok_s')} | "
                     f"{tri(f'{dev}_c1_p512', 'ttft_p50_ms', 0)} | {tri(f'{dev}_c4_p512', 'output_tok_s')} | {rss} | {par} | "
                     f"{'; '.join(R.get('notes', []))[:160]} |")
        L.append("")
    L += ["D = DynaLM, L = llama.cpp (llama-server), O = Ollama; – = not measured (see Notes).", ""]
    if any("quality" in R for R in results):
        L += ["## Quality against Q4_K_M", "",
              f"{len(quality_check.TASKS)} tasks (tools/bench/quality_check.py), `dynalm serve --cpu`, greedy. "
              f"PASS: the score drops by at most {a.quality_max_drop:.2f}.", "",
              "| Name | Score | Q4_K_M name | Q4_K_M score | Verdict | Lost | Gained |", "|---|---|---|---|---|---|---|"]
        for R in results:
            Q = R.get("quality")
            if Q:
                L.append(f"| {R['short_name']} | {Q['passed']}/{Q['total']} | {Q['base_name']} | {Q['base_passed']}/{Q['total']} "
                         f"| {Q['verdict']} | {', '.join(Q['lost']) or '–'} | {', '.join(Q['gained']) or '–'} |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def base_short_name(name: str) -> str:
    """The Q4_K_M name of another quantization's name: qwen3:8b-q3_k_m -> qwen3:8b."""
    return re.sub(r"-(?:ud-)?(?:i?q\d[a-z0-9_]*|tq\d_0|bf16|f16|f32|mxfp4(?:_moe)?)$", "", name, flags=re.I)


def load_list(p: Path) -> list[dict]:
    lines = [l for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def main() -> int:
    global LOG
    ap = argparse.ArgumentParser(description="Model sweep (see the module docstring).")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", default=str(HERE / "models-200.tsv"))
    ap.add_argument("--min-gb", type=float, default=0.0, help="sizes above this (GB, the list's size_gb)")
    ap.add_argument("--max-gb", type=float, default=6.0, help="sizes up to this")
    ap.add_argument("--names", default="", help="only these short names (comma-separated)")
    ap.add_argument("--kind", choices=["dense", "moe"], default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--engines", default="dynalm,llama,ollama", type=lambda s: s.split(","))
    ap.add_argument("--devices", default="gpu,cpu", type=lambda s: s.split(","))
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--speed-max-gb", type=float, default=16.0, help="no speed or parity runs above this file size")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--text", default=str(Path.home() / ".dynalm/cpu-report/wikitext/wikitext-2-raw/wiki.test.raw"))
    ap.add_argument("--no-speed", action="store_true")
    ap.add_argument("--no-parity", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep downloaded files")
    ap.add_argument("--dry-run", action="store_true", help="list the models and exit")
    ap.add_argument("--run-timeout", type=int, default=600)
    ap.add_argument("--pull-timeout", type=int, default=7200)
    ap.add_argument("--speed-timeout", type=int, default=14400)
    ap.add_argument("--parity-timeout", type=int, default=3600)
    ap.add_argument("--quality", action="store_true", help="step 6b: task score against the Q4_K_M file")
    ap.add_argument("--quality-base-list", default=str(HERE / "models-200.tsv"), help="where the Q4_K_M names are")
    ap.add_argument("--quality-max-drop", type=float, default=0.10, help="largest allowed score drop (fraction)")
    ap.add_argument("--quality-max-tokens", type=int, default=384)
    ap.add_argument("--quality-no-think", choices=["auto", "on", "off"], default="auto",
                    help="add /no_think to the prompts (auto: Qwen3 models)")
    ap.add_argument("--dynalm", default=os.environ.get("DYNALM") or shutil.which("dynalm") or "")
    a = ap.parse_args()

    rows = [r for r in load_list(Path(a.list)) if a.min_gb < float(r["size_gb"]) <= a.max_gb or
            (a.min_gb == 0 and float(r["size_gb"]) == 0)]
    if a.names:
        want = set(a.names.split(","))
        rows = [r for r in rows if r["short_name"] in want]
    if a.kind:
        rows = [r for r in rows if r["kind"] == a.kind]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} models, {a.min_gb} < size <= {a.max_gb} GB, {sum(float(r['size_gb']) for r in rows):.0f} GB "
          f"of downloads in total (one at a time)")
    if a.dry_run:
        for r in rows:
            print(f"  {r['short_name']:34} {r['size_gb']:>6} GB  {r['kind']:5} {r['arch']:14} {r['gguf_repo']}")
        return 0
    if not a.dynalm or not os.access(a.dynalm, os.X_OK):
        print("error: DYNALM=path to the dynalm binary (or --dynalm)", file=sys.stderr)
        return 1
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "sweep.log"
    sw = Sweep(a)
    ver = subprocess.run([a.dynalm, "--version"], capture_output=True, text=True).stdout.splitlines()
    header = [
        f"- Date: {time.strftime('%Y-%m-%d')}; machine: "
        + subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        + f", {ram_gb():.0f} GiB",
        f"- DynaLM: {' | '.join(ver[:3])} ({a.dynalm})",
        f"- llama.cpp: {os.environ.get('LLAMA_COMMIT', sw.llama_bin.name if sw.llama_bin else 'not used')} "
        f"({sw.llama_bin or '-'})",
        "- Ollama: " + ((subprocess.run([sw.ollama, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
                         or ["?"])[-1] if sw.ollama else "not used"),
        f"- Models: {a.min_gb} < size <= {a.max_gb} GB from {Path(a.list).name}; engines {','.join(a.engines)}; "
        f"devices {','.join(a.devices)}; rounds {a.rounds}; speed and parity up to {a.speed_max_gb} GiB; "
        f"parity {a.chunks} chunks of 512 tokens",
        "- Conditions per server start: each model's speed/conditions.log (baseline.sh waits for AC power and "
        "load < 3 unless REQUIRE_AC=0" + (", which this run set: uncontrolled" if os.environ.get("REQUIRE_AC") == "0" else "") + ")",
    ]
    for h in header:
        say("sweep", h)
    jl = out / "results.jsonl"
    done = {json.loads(l)["short_name"]: json.loads(l) for l in jl.read_text().splitlines() if l.strip()} if jl.exists() else {}
    for n, row in enumerate(rows, 1):
        if row["short_name"] in done:
            say(row["short_name"], f"[{n}/{len(rows)}] already in results.jsonl ({done[row['short_name']].get('status')}), skipped")
            continue
        try:
            R = sw.one(row, n, len(rows))
        except KeyboardInterrupt:
            say("sweep", "interrupted; restart with the same --out to continue")
            return 130
        except Exception as e:  # noqa: BLE001 -- one model's failure must not stop the queue
            R = {k: row[k] for k in ("short_name", "gguf_repo", "quant", "size_gb", "arch", "kind")}
            R.update(status="error", notes=[f"{type(e).__name__}: {e}"])
            say(row["short_name"], f"ERROR {type(e).__name__}: {e}")
        say(R["short_name"], f"result: {R.get('status')} in {R.get('seconds', '-')}s; notes: {'; '.join(R.get('notes', [])) or '-'}")
        with open(jl, "a") as f:
            f.write(json.dumps(R) + "\n")
        done[R["short_name"]] = R
        summarize(out, [done[r["short_name"]] for r in load_list(Path(a.list)) if r["short_name"] in done], a, header)
    summarize(out, [done[r["short_name"]] for r in load_list(Path(a.list)) if r["short_name"] in done], a, header)
    say("sweep", f"done: {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
