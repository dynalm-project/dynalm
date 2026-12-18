#!/usr/bin/env python3
"""MoE models in a small memory budget: speed and peak memory of `dynalm serve`
(docs/perf/moe-ssd-plan.md, "Small memory budgets"). The workload was fixed before any result.

One config = one `dynalm serve` process (CPU, ctx 4096) under /usr/bin/time -l (macOS).
Workload: the fixed ~100-word prompt below, 128 output tokens, greedy, ignore_eos.
  warm-up: 1 request of 16 tokens (not counted)
  1 user : 3 runs, one request each        -> decode tok/s, TTFT; median reported
  4 users: 3 runs, 4 concurrent requests   -> total output tok/s; median reported
Then /v1/status is saved and the server is stopped (SIGINT) so time -l prints peak memory.

usage: moe_budget_bench.py <model.gguf> <label> <outdir> [extra serve flags...]
  DYNALM_BIN=<path> selects the binary (default: dynalm on PATH).
  Example: moe_budget_bench.py Qwen3-30B-A3B-Q4_K_M.gguf 4g out --experts-from-disk --expert-cache 4GB
"""
import json, os, signal, statistics, subprocess, sys, threading, time, urllib.request

BIN = os.environ.get('DYNALM_BIN') or 'dynalm'
PORT = 8091
PROMPT = ("You are helping a small team plan a weekend trip to the mountains. Five people are going, "
          "two of them have never hiked before, and one person is vegetarian. They will drive about "
          "three hours each way, stay two nights in a cabin with a small kitchen, and want at least "
          "one easy hike and one longer hike with a good view. The weather forecast says it may rain "
          "on Saturday afternoon. Write a detailed plan for the whole weekend: what to pack, what to "
          "cook for each meal, which hikes to do and when, and what to do if it rains. Be specific.")
N_TOKENS = 128
RUNS = 3


def stream(max_tokens, out):
    body = json.dumps({'messages': [{'role': 'user', 'content': PROMPT}], 'max_tokens': max_tokens,
                       'temperature': 0, 'ignore_eos': True, 'stream': True,
                       'stream_options': {'include_usage': True}}).encode()
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter(); stamps = []; usage = None
    with urllib.request.urlopen(req, timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith('data: ') or line == 'data: [DONE]':
                continue
            j = json.loads(line[6:])
            if j.get('usage'):
                usage = j['usage']
            for c in j.get('choices', []):
                if c.get('delta', {}).get('content'):
                    stamps.append(time.perf_counter() - t0)
    n = (usage or {}).get('completion_tokens') or len(stamps)
    out.update(ttft=stamps[0], end=stamps[-1], tokens=n, chunks=len(stamps),
               decode_tps=(n - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else None)


def get(path):
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}{path}', timeout=30) as r:
        return json.loads(r.read())


def main():
    model, label, outdir, extra = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(outdir, exist_ok=True)
    log = open(f'{outdir}/{label}.server.log', 'w')
    cmd = ['/usr/bin/time', '-l', BIN, 'serve', model, '--cpu', '-c', '4096', '--port', str(PORT), *extra]
    print('$', ' '.join(cmd), flush=True)
    t_start = time.time()
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    while True:
        try:
            get('/v1/models'); break
        except Exception:
            if p.poll() is not None:
                print('server exited during load; see log'); sys.exit(1)
            time.sleep(1)
    res = {'label': label, 'model': os.path.basename(model), 'flags': extra, 'load_s': round(time.time() - t_start, 1)}
    print(f"loaded in {res['load_s']} s", flush=True)
    stream(16, {})
    one = []
    for i in range(RUNS):
        o = {}; stream(N_TOKENS, o); one.append(o)
        print(f"  1 user  run {i+1}: {o['tokens']} tok, decode {o['decode_tps']:.2f} tok/s, TTFT {o['ttft']*1000:.0f} ms", flush=True)
    four = []
    for i in range(RUNS):
        outs = [{} for _ in range(4)]
        th = [threading.Thread(target=stream, args=(N_TOKENS, o)) for o in outs]
        t0 = time.perf_counter()
        for t in th: t.start()
        for t in th: t.join()
        wall = time.perf_counter() - t0
        tot = sum(o['tokens'] for o in outs)
        four.append({'wall': wall, 'tokens': tot, 'tps': tot / wall, 'ttft_max': max(o['ttft'] for o in outs)})
        print(f"  4 users run {i+1}: {tot} tok in {wall:.1f} s = {tot/wall:.2f} tok/s", flush=True)
    try:
        res['status'] = get('/v1/status')
    except Exception as e:
        res['status'] = str(e)
    kids = subprocess.run(['pgrep', '-P', str(p.pid)], capture_output=True, text=True).stdout.split()
    for k in kids: os.kill(int(k), signal.SIGINT)
    try:
        p.wait(timeout=120)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
    log.close()
    txt = open(f'{outdir}/{label}.server.log').read()
    for key, name in (('peak memory footprint', 'peak_footprint_gb'), ('maximum resident set size', 'max_rss_gb')):
        for ln in txt.splitlines():
            if ln.strip().endswith(key):
                res[name] = round(int(ln.split()[0]) / 1e9, 2)
    try: res['status_peak_gb'] = round(res['status']['memory']['process_peak_bytes'] / 1e9, 2)
    except Exception: pass
    res['one_user'] = one; res['four_users'] = four
    res['one_user_decode_tps_median'] = round(statistics.median(o['decode_tps'] for o in one), 2)
    res['one_user_ttft_ms_median'] = round(statistics.median(o['ttft'] for o in one) * 1000)
    res['four_users_tps_median'] = round(statistics.median(f['tps'] for f in four), 2)
    json.dump(res, open(f'{outdir}/{label}.json', 'w'), indent=1)
    print(f"RESULT {label}: 1 user {res['one_user_decode_tps_median']} tok/s (TTFT {res['one_user_ttft_ms_median']} ms) | "
          f"4 users {res['four_users_tps_median']} tok/s | peak {res.get('peak_footprint_gb')} GB (status {res.get('status_peak_gb')} GB)", flush=True)


if __name__ == '__main__':
    main()
