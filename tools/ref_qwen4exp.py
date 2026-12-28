#!/usr/bin/env python3
"""Independent NumPy reference forward pass for qwen4exp GGUF models.

Generates golden logits for the C++ runtime tests (tiny_qwen4exp_gguf).
Written from llama.cpp's src/models/qwen4exp.cpp graph (not from the C++
runtime), in fp32 with no cache (full recompute per step), as ref_model.py.

Covered: hyper-connections (the mixers around every block and the output
head), the qwen4exp Gated DeltaNet (merged or separate projections), gated
full attention with Q/K norm and partial NeoX RoPE (interleaved M-RoPE for
text positions), the routed MoE with a sigmoid-gated shared expert. Dense
attention only (exact up to 2051 tokens); no PLE / engram; the multi-token
prediction layers are skipped.

    python tools/ref_qwen4exp.py tiny-qwen4exp.gguf --tokens 1 2 3 --steps 8 --out ref.txt

Output file: as ref_model.py (tokens, greedy, top 32 logits, stats).
"""
import argparse

import numpy as np
from gguf import GGUFReader

from ref_model import load, moe, rms_norm, rope, silu


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def array_field(path, key):
    r = GGUFReader(path)
    f = r.fields.get(key)
    if f is None:
        return None
    return [f.parts[i].tolist()[0] for i in f.data]


class Model:
    def __init__(self, path):
        self.kv, self.w = load(path)
        g = lambda k, d=None: self.kv.get(f"qwen4exp.{k}", d)
        if array_field(path, "qwen4exp.ple.layers"):
            raise SystemExit("PLE (engram) is not covered by this reference")
        self.L = g("block_count") - g("nextn_predict_layers", 0)
        self.H, self.NH, self.NKV = g("embedding_length"), g("attention.head_count"), g("attention.head_count_kv")
        self.hd = g("attention.key_length")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.base, self.rot = g("rope.freq_base"), g("rope.dimension_count")
        self.S, self.r = g("hyper_connection.count"), g("hyper_connection.low_rank")
        self.sh, self.nk, self.nv, self.ck = g("ssm.state_size"), g("ssm.group_count"), g("ssm.time_step_rank"), g("ssm.conv_kernel")
        self.n_used = g("expert_used_count")
        rec = array_field(path, "qwen4exp.attention.recurrent_layers")
        if rec is None:
            n = g("full_attention_interval", 4)
            rec = [(l + 1) % n != 0 for l in range(self.L)]
        self.recurrent = [bool(x) for x in rec[: self.L]]

    def pair(self, merged, a, b, n_a):
        """Rows of a merged [a | b] weight, or the two separate weights."""
        w = self.w
        if merged in w:
            m = w[merged]
            return m[:n_a], m[n_a:]
        return w[a], w[b]

    # qwen4exp.cpp build_hc_mix: R is [T, S, H].
    def hc_mix(self, R, prefix, inject):
        T, S, H = R.shape
        w = self.w
        xn = rms_norm(R, w[prefix + "_norm.weight"].reshape(S, H), self.eps)  # RMS over each stream
        x = xn.reshape(T, S * H)
        if inject:
            down, inj_w = self.pair(prefix + "_down_inject.weight", prefix + "_down.weight", prefix + "_inject.weight", self.r)
        else:
            down, inj_w = w[prefix + "_down.weight"], None
        lo = silu((x @ down.T) / np.float32(S))
        gate = (lo @ w[prefix + "_up.weight"].T).reshape(T, S, H)
        mixed = (xn * sigmoid(gate)).sum(axis=1) / np.float32(S)
        return mixed, (x @ inj_w.T if inject else None)

    # qwen4exp.cpp build_hc_combine.
    def hc_combine(self, R, y, inj):
        wgt = 2 * sigmoid(inj / np.float32(self.S))  # [T, S]
        return R + y[:, None, :] * wgt[:, :, None]

    # qwen4exp.cpp build_layer_attn_linear + delta-net-base.cpp (recurrent form).
    def deltanet(self, a, p):
        w = self.w
        T = a.shape[0]
        sh, nk, nv, K = self.sh, self.nk, self.nv, self.ck
        kd, vd = sh * nk, sh * nv
        cc = 2 * kd + vd
        wqkv, wz = self.pair(p + "attn_qkv_gate.weight", p + "attn_qkv.weight", p + "attn_gate.weight", cc)
        qkv, z = a @ wqkv.T, a @ wz.T
        wb, wa = self.pair(p + "ssm_beta_alpha.weight", p + "ssm_beta.weight", p + "ssm_alpha.weight", nv)
        beta = sigmoid(a @ wb.T)  # [T, nv]
        g = softplus(a @ wa.T + w[p + "ssm_dt.bias"]) * w[p + "ssm_a"]  # ssm_a = -exp(A_log)
        conv_w = w[p + "ssm_conv1d.weight"]  # [cc, K]: tap K-1 is the current token
        xp = np.concatenate([np.zeros((K - 1, cc), np.float32), qkv])
        c = np.stack([(xp[t : t + K] * conv_w.T).sum(0) for t in range(T)])
        c = silu(c)
        q = c[:, :kd].reshape(T, nk, sh)
        k = c[:, kd : 2 * kd].reshape(T, nk, sh)
        v = c[:, 2 * kd :].reshape(T, nv, sh)
        l2 = lambda x: x / np.sqrt((x.astype(np.float64) ** 2).sum(-1, keepdims=True) + self.eps).astype(np.float32)
        q = l2(q) / np.float32(np.sqrt(sh))
        k = l2(k)
        out = np.zeros((T, nv, sh), np.float32)
        for h in range(nv):
            kh = h % nk  # V heads tile the K heads (ggml_repeat)
            M = np.zeros((sh, sh), np.float32)  # M @ k predicts v
            for t in range(T):
                M = M * np.exp(g[t, h])
                d = beta[t, h] * (v[t, h] - M @ k[t, kh])
                M = M + np.outer(d, k[t, kh])
                out[t, h] = M @ q[t, kh]
        out = rms_norm(out, w[p + "ssm_norm.weight"], self.eps) * sigmoid(z.reshape(T, nv, sh))  # sigmoid gate
        return out.reshape(T, vd) @ w[p + "ssm_out.weight"].T

    # qwen4exp.cpp build_layer_attn (dense).
    def attention(self, a, p):
        w = self.w
        T, NH, NKV, hd = a.shape[0], self.NH, self.NKV, self.hd
        qg = (a @ w[p + "attn_q.weight"].T).reshape(T, NH, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, NH * hd)
        q = rms_norm(q, w[p + "attn_q_norm.weight"], self.eps)
        k = rms_norm((a @ w[p + "attn_k.weight"].T).reshape(T, NKV, hd), w[p + "attn_k_norm.weight"], self.eps)
        v = (a @ w[p + "attn_v.weight"].T).reshape(T, NKV, hd)
        pos = np.arange(T)
        q, k = rope(q, pos, self.base, self.rot, "half"), rope(k, pos, self.base, self.rot, "half")
        rep = NH // NKV
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
        s = np.einsum("thd,shd->hts", q, k) / np.float32(np.sqrt(hd))
        causal = np.arange(T)[None, :] <= np.arange(T)[:, None]
        s = np.where(causal[None], s, -np.inf)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", s, v).reshape(T, NH * hd) * sigmoid(gate)
        return o @ w[p + "attn_output.weight"].T

    def forward(self, tokens):
        w = self.w
        e = w.rows("token_embd.weight", tokens)
        R = np.repeat(e[:, None, :], self.S, axis=1)  # hc copies of the embedding
        for l in range(self.L):
            p = f"blk.{l}."
            a, inj = self.hc_mix(R, p + "hc_attn", True)
            y = self.deltanet(a, p) if self.recurrent[l] else self.attention(a, p)
            R = self.hc_combine(R, y, inj)
            f, inj = self.hc_mix(R, p + "hc_ffn", True)
            R = self.hc_combine(R, moe(f, w, p, self.n_used, True, silu), inj)
        h, _ = self.hc_mix(R[-1:], "output_hc", False)  # no output_norm: the head mixer is it
        lm = "output.weight" if "output.weight" in w else "token_embd.weight"
        return (h @ w[lm].T)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = Model(a.model)
    tokens = list(a.tokens)
    logits0 = m.forward(tokens)
    greedy, logits = [], logits0
    for _ in range(a.steps):
        nxt = int(np.argmax(logits))
        greedy.append(nxt)
        logits = m.forward(tokens + greedy)
    top = np.argsort(-logits0)[:32]
    with open(a.out, "w", newline="\n") as f:
        f.write("tokens: " + " ".join(map(str, a.tokens)) + "\n")
        f.write("greedy: " + " ".join(map(str, greedy)) + "\n")
        f.write("top: " + " ".join(f"{i}:{logits0[i]:.6f}" for i in top) + "\n")
        l64 = logits0.astype(np.float64)
        f.write(f"stats: {float(np.sum(l64)):.6f} {float(np.sum(l64 ** 2)):.6f}\n")
    print(f"greedy {greedy}; top1 {top[0]} ({logits0[top[0]]:.4f})")


if __name__ == "__main__":
    main()
