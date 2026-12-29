#!/usr/bin/env python3
"""Multi-turn chat against an OpenAI-compatible server: first-token time per turn.
  python3 tools/bench/chat_turns.py PORT OUT.json
Two conversations (different system prompts), 3 user turns each, greedy,
max_tokens 96. Each turn sends the whole history (assistant content only, as
chat clients do)."""
import json, sys, time, urllib.request

PORT, OUT = int(sys.argv[1]), sys.argv[2]
DOC = {
 "A": ("You are a support assistant for a small open-source inference engine. " +
       " ".join(f"Rule {i}: when a user reports a problem with feature {i}, ask for the version, the operating "
                f"system, the exact command, and the full error text, then suggest checking the documentation "
                f"section {i} before opening an issue." for i in range(1, 25))),
 "B": ("You are a cooking assistant. Here is the pantry list: " +
       ", ".join(f"item {i} ({['rice','beans','lentils','flour','sugar','salt','oil','onion'][i % 8]}, "
                 f"{i * 3 % 17 + 1} units)" for i in range(1, 70)) + ". Answer briefly."),
}
QS = {
 "A": ["My build fails on feature 7. What do you need from me?", "It says 'undefined symbol'. Next step?",
       "Which documentation section should I read?"],
 "B": ["What can I cook with rice and beans?", "How many units of lentils do I have in total?",
       "Suggest a dessert using flour and sugar."],
}

def turn(messages):
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": 96, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", body,
                                 {"Content-Type": "application/json"})
    t0 = time.time(); first = None; content = ""; reasoning = ""; usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices", []):
                delta = ch.get("delta", {})
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece and first is None:
                    first = time.time() - t0
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning_content") or ""
    return dict(ttft_ms=round(first * 1000, 1) if first else None, total_ms=round((time.time() - t0) * 1000, 1),
                content=content, reasoning=reasoning, usage=usage)

res = []
for conv in ("A", "B"):
    msgs = [{"role": "system", "content": DOC[conv]}]
    for i, q in enumerate(QS[conv]):
        msgs.append({"role": "user", "content": q})
        r = turn(msgs)
        r.update(conv=conv, turn=i + 1)
        res.append(r)
        print(f"{conv}{i+1} ttft {r['ttft_ms']} ms total {r['total_ms']} ms usage {r['usage']}", flush=True)
        msgs.append({"role": "assistant", "content": r["content"]})
json.dump(res, open(OUT, "w"), indent=1)
