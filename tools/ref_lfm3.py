#!/usr/bin/env python3
"""Independent NumPy reference forward pass for LFM3 GGUF models (fp64).

Generates golden logits for the C++ runtime tests (tiny_lfm3_gguf) and checks
real files. Written from llama.cpp b13759's src/models/lfm3.cpp and
lfm-base.cpp graphs (not from the C++ runtime), in fp64 with no cache (full
recompute per step), as ref_model.py.

Covered: short convolution layers (in_proj to [b | c | x], a causal depthwise
convolution of b * x over shortconv.l_cache tokens, times c, out_proj), and
grouped-query attention layers with per-head Q/K RMSNorm, NeoX RoPE (sliding
window layers: rope.freq_base_swa without rope_freqs; full layers:
rope.freq_base with rope_freqs), a causal sliding window (keys with
query - key < window) and a per-head sigmoid output gate; sandwich norms when
present; a SwiGLU FFN; tied output.

    python tools/ref_lfm3.py tiny-lfm3.gguf --tokens 1 2 3 --steps 8 --out ref.txt

Output file: as ref_model.py (tokens, greedy, top 32 logits, stats).
--forced IDS: also score these continuation tokens teacher-forced and print,
per position, the reference's top 2 ids with their logit margin.
"""
import argparse

import numpy as np
from gguf import GGUFReader

from ref_model import load


def arrays(path, arch):
    """The integer / bool array fields ref_model.load skips."""
    out = {}
    for f in GGUFReader(path).fields.values():
        if f.name in (arch + ".attention.head_count_kv", arch + ".attention.sliding_window_pattern"):
            out[f.name.split(".", 1)[1]] = [int(f.parts[i][0]) for i in f.data]
    return out


def rms(x, g, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g


def rope_neox(x, pos, base, factors):
    """x: [T, H, D]; theta_i = pos * base^(-2i/D) / factors[i]."""
    d = x.shape[-1]
    half = d // 2
    inv = base ** (-2.0 * np.arange(half, dtype=np.float64) / d)
    if factors is not None:
        inv = inv / factors
    ang = pos[:, None].astype(np.float64) * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)


def forward(kv, arr, w, tokens):
    A = kv["general.architecture"]
    g = lambda k: kv[A + "." + k]
    W = lambda n: w[n].astype(np.float64)
    L, nh, eps = g("block_count"), g("attention.head_count"), g("attention.layer_norm_rms_epsilon")
    kvh, swa = arr["attention.head_count_kv"], arr["attention.sliding_window_pattern"]
    win, lc = g("attention.sliding_window"), g("shortconv.l_cache")
    base, base_swa = g("rope.freq_base"), g("rope.freq_base_swa")
    factors = W("rope_freqs.weight") if "rope_freqs.weight" in w else None
    T = len(tokens)
    pos = np.arange(T)
    x = w.rows("token_embd.weight", np.array(tokens)).astype(np.float64)
    for l in range(L):
        p = f"blk.{l}."
        h = rms(x, W(p + "attn_norm.weight"), eps)
        if kvh[l] == 0:
            bcx = h @ W(p + "shortconv.in_proj.weight").T
            H = x.shape[1]
            b, c, xx = bcx[:, :H], bcx[:, H:2 * H], bcx[:, 2 * H:]
            bx = np.concatenate([np.zeros((lc - 1, H)), b * xx], axis=0)
            k = W(p + "shortconv.conv.weight")  # [H, lc]
            conv = np.stack([np.sum(bx[t:t + lc] * k.T, axis=0) for t in range(T)])
            out = (c * conv) @ W(p + "shortconv.out_proj.weight").T
        else:
            nkv = kvh[l]
            q = (h @ W(p + "attn_q.weight").T).reshape(T, nh, -1)
            kk = (h @ W(p + "attn_k.weight").T).reshape(T, nkv, -1)
            v = (h @ W(p + "attn_v.weight").T).reshape(T, nkv, -1)
            hd = q.shape[-1]
            q = rms(q, W(p + "attn_q_norm.weight"), eps)
            kk = rms(kk, W(p + "attn_k_norm.weight"), eps)
            if swa[l]:
                q, kk = rope_neox(q, pos, base_swa, None), rope_neox(kk, pos, base_swa, None)
            else:
                q, kk = rope_neox(q, pos, base, factors), rope_neox(kk, pos, base, factors)
            diff = pos[:, None] - pos[None, :]
            mask = (diff >= 0) & ((diff < win) if swa[l] else True)
            o = np.zeros((T, nh, hd))
            for hh in range(nh):
                j = hh // (nh // nkv)
                s = (q[:, hh] @ kk[:, j].T) / np.sqrt(hd)
                s = np.where(mask, s, -np.inf)
                s = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, hh] = (s / s.sum(axis=1, keepdims=True)) @ v[:, j]
            gate = 1 / (1 + np.exp(-(h @ W(p + "attn_gate.weight").T)))
            o = o * gate[:, :, None]
            out = o.reshape(T, -1) @ W(p + "attn_output.weight").T
        if p + "post_attention_norm.weight" in w:
            out = rms(out, W(p + "post_attention_norm.weight"), eps)
        x = x + out
        f = rms(x, W(p + "ffn_norm.weight"), eps)
        gt, up = f @ W(p + "ffn_gate.weight").T, f @ W(p + "ffn_up.weight").T
        f = (gt / (1 + np.exp(-gt)) * up) @ W(p + "ffn_down.weight").T
        if p + "post_ffw_norm.weight" in w:
            f = rms(f, W(p + "post_ffw_norm.weight"), eps)
        x = x + f
    x = rms(x, W("output_norm.weight"), eps)
    out_name = "output.weight" if "output.weight" in w else "token_embd.weight"
    E = W(out_name)  # [V, H]
    return x @ E.T  # [T, V]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--forced", type=int, nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    kv, w = load(a.model)
    arr = arrays(a.model, kv["general.architecture"])
    tokens = list(a.tokens)
    if a.forced:
        lg = forward(kv, arr, w, tokens + a.forced)
        n = len(tokens)
        for i in range(len(a.forced) + 1):
            row = lg[n - 1 + i]
            t2 = np.argsort(-row)[:2]
            nxt = a.forced[i] if i < len(a.forced) else -1
            print(f"{i} next {nxt} top {t2[0]} {t2[1]} margin {row[t2[0]] - row[t2[1]]:.4f}")
        return
    logits0 = forward(kv, arr, w, tokens)[-1]
    greedy, logits = [], logits0
    for _ in range(a.steps):
        nxt = int(np.argmax(logits))
        greedy.append(nxt)
        logits = forward(kv, arr, w, tokens + greedy)[-1]
    top = np.argsort(-logits0)[:32]
    with open(a.out, "w", newline="\n") as f:
        f.write("tokens: " + " ".join(map(str, a.tokens)) + "\n")
        f.write("greedy: " + " ".join(map(str, greedy)) + "\n")
        f.write("top: " + " ".join(f"{i}:{logits0[i]:.6f}" for i in top) + "\n")
        f.write(f"stats: {float(np.sum(logits0)):.6f} {float(np.sum(logits0 ** 2)):.6f}\n")
    print(f"greedy {greedy}; top1 {top[0]} ({logits0[top[0]]:.4f})")


if __name__ == "__main__":
    main()
