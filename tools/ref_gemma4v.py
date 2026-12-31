#!/usr/bin/env python3
"""Independent NumPy reference of the gemma4v vision encoder (Gemma 4 mmproj).

Written from llama.cpp's tools/mtmd/models/gemma4v.cpp and the generic
build_vit (mtmd-graph.cpp), in fp64: pixels scaled to [-1, 1], the patch conv
(no bias), x / y position tables, RMS-norm ViT layers with per-head Q/K norms,
V RMS norm without a weight, 2-D NeoX RoPE (x on the first half of each head,
y on the second, base 100), attention scale 1, clamped linears
(Gemma4ClippableLinear), gated GELU (tanh) FFN, post norms, k x k average
pooling times sqrt(width), the optional standardization (x - v.std_bias) *
v.std_scale (the 26B-A4B mmproj), RMS norm and the input projection.

    python tools/ref_gemma4v.py mmproj.gguf --pixels px.bin --out rows.bin [--merge 3] [--f16-patches]

--f16-patches rounds the scaled pixels and the patch kernel to f16 before the
patch projection, as ggml_conv_2d does (its im2col is always f16). It is only
for explaining llama.cpp's rows: the 26B-A4B encoder amplifies that 1e-4
rounding to a few percent on some rows.

px.bin: as bench_vision writes it (planar [3][h][w] values in [0, 1]).
"""
import argparse

import numpy as np
from gguf import GGUFReader

from ref_model import load


def scalar(r, name, default):
    for t in r.tensors:
        if t.name == name:
            return float(np.asarray(t.data).reshape(-1)[0])
    return default


def encode(path, px, merge, f16_patches=False):
    kv, w = load(path)
    r = GGUFReader(path)
    get = lambda n: w[n].astype(np.float64)
    E = kv["clip.vision.embedding_length"]
    nh = kv["clip.vision.attention.head_count"]
    L = kv["clip.vision.block_count"]
    ps = kv["clip.vision.patch_size"]
    eps = kv["clip.vision.attention.layer_norm_epsilon"]
    hd = E // nh
    _, H, W = px.shape
    npx, npy = W // ps, H // ps
    n = npx * npy

    def lin(x, base):
        lo_i, hi_i = scalar(r, base + ".input_min", -np.inf), scalar(r, base + ".input_max", np.inf)
        lo_o, hi_o = scalar(r, base + ".output_min", -np.inf), scalar(r, base + ".output_max", np.inf)
        y = np.clip(x, lo_i, hi_i) @ get(base + ".weight").T
        return np.clip(y, lo_o, hi_o)

    def rms(x, wt=None):
        y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
        return y if wt is None else y * wt

    p = 2.0 * px - 1.0
    patches = np.stack([p[:, (i // npx) * ps:(i // npx + 1) * ps, (i % npx) * ps:(i % npx + 1) * ps].reshape(-1)
                        for i in range(n)])
    kernel = get("v.patch_embd.weight").reshape(E, -1)
    if f16_patches:  # ggml_conv_2d: im2col (and so the product) in f16
        patches, kernel = (a.astype(np.float16).astype(np.float64) for a in (patches, kernel))
    x = patches @ kernel.T
    pe = get("v.position_embd.weight")  # [2, side, E]
    cols, rows = np.arange(n) % npx, np.arange(n) // npx
    x = x + pe[0][cols] + pe[1][rows]
    half, q4 = hd // 2, hd // 4
    inv = 100.0 ** (-2.0 * np.arange(q4) / half)

    def rope(t):  # t [n, nh, hd]
        out = t.copy()
        for part, pos in ((0, cols), (1, rows)):
            s = t[..., part * half:(part + 1) * half]
            ang = pos[:, None].astype(np.float64) * inv[None]
            c, sn = np.cos(ang)[:, None], np.sin(ang)[:, None]
            a, b = s[..., :q4], s[..., q4:]
            out[..., part * half:(part + 1) * half] = np.concatenate([a * c - b * sn, a * sn + b * c], -1)
        return out

    def gelu(v):
        return 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v ** 3)))

    for l in range(L):
        b = f"v.blk.{l}."
        h = rms(x, get(b + "ln1.weight"))
        q = rms(lin(h, b + "attn_q").reshape(n, nh, hd), get(b + "attn_q_norm.weight"))
        k = rms(lin(h, b + "attn_k").reshape(n, nh, hd), get(b + "attn_k_norm.weight"))
        v = rms(lin(h, b + "attn_v").reshape(n, nh, hd))
        q, k = rope(q), rope(k)
        att = np.einsum("qhd,khd->hqk", q, k)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", att, v).reshape(n, E)
        x = x + rms(lin(o, b + "attn_out"), get(b + "attn_post_norm.weight"))
        h = rms(x, get(b + "ln2.weight"))
        f = lin(gelu(lin(h, b + "ffn_gate")) * lin(h, b + "ffn_up"), b + "ffn_down")
        x = x + rms(f, get(b + "ffn_post_norm.weight"))
    ox, oy = npx // merge, npy // merge
    g = x.reshape(npy, npx, E)[:oy * merge, :ox * merge].reshape(oy, merge, ox, merge, E).mean((1, 3)).reshape(-1, E)
    g = g * np.sqrt(E)
    if "v.std_bias" in w:
        g = (g - get("v.std_bias")) * get("v.std_scale")
    return lin(rms(g), "mm.input_projection")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("--pixels")
    ap.add_argument("--out")
    ap.add_argument("--tiny", action="store_true", help="the fixed 24 x 24 pixels of test_gemma4_vision")
    ap.add_argument("--merge", type=int, default=3)
    ap.add_argument("--f16-patches", action="store_true", help="round pixels and patch kernel to f16 (ggml_conv_2d)")
    a = ap.parse_args()
    if a.tiny:
        i = np.arange(3 * 24 * 24, dtype=np.float32)
        px = ((np.sin(np.float32(0.05) * i).astype(np.float32) + np.float32(1)) * np.float32(0.5)).reshape(3, 24, 24)
        rows = encode(a.mmproj, px.astype(np.float64), a.merge)
        flat = rows.reshape(-1)
        idx = [0, 1, 2, 3, 64, 100, 200, 255]
        print("    const std::pair<size_t, float> kRef[] = {" + ", ".join(f"{{{j}, {flat[j]:.6f}f}}" for j in idx) + "};")
        print(f"    const double kRefSum = {flat.sum():.6f};")
        return
    hdr = np.fromfile(a.pixels, dtype=np.int32, count=2)
    px = np.fromfile(a.pixels, dtype=np.float32, offset=8).reshape(3, int(hdr[0]) // 3, int(hdr[1])).astype(np.float64)
    rows = encode(a.mmproj, px, a.merge, a.f16_patches).astype(np.float32)
    with open(a.out, "wb") as f:
        np.array(rows.shape, dtype=np.int32).tofile(f)
        rows.tofile(f)


if __name__ == "__main__":
    main()
