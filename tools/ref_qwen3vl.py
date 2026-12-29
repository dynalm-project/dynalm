#!/usr/bin/env python3
"""Independent NumPy reference of the qwen3vl_merger vision encoder (mmproj).

Written from llama.cpp's tools/mtmd/models/qwen3vl.cpp graph (not from the
C++ runtime), in fp64: the temporal patch conv (both kernels on the same
still frame), learned position embeddings (bilinear, aligned corners, to the
patch grid), 2x2 patch merging order, the ViT layers (LayerNorm, fused QKV
with bias, 2-D vision RoPE with positions (y, x, y, x), bidirectional
attention, GELU (tanh) FFN), the deepstack mergers and the final merger.

    python tools/ref_qwen3vl.py mmproj.gguf --pixels px.bin --out rows.bin
    python tools/ref_qwen3vl.py tiny-mmproj.gguf --tiny      # the test_engine values

px.bin: int32 rows (3 * height), int32 width, then float32 planar
[3][height][width] pixels, already resized and normalized (bench_vision
writes it). rows.bin: int32 rows, int32 cols, float32 [rows][cols].
--tiny: the fixed 24 x 16 pixels of test_vision_engine; prints the values the
test checks.
"""
import argparse

import numpy as np

from ref_model import load
from ref_qwen4exp import array_field


def layer_norm(v, w, b, eps):
    m = v.mean(-1, keepdims=True)
    s = ((v - m) ** 2).mean(-1, keepdims=True)
    return (v - m) / np.sqrt(s + eps) * w + b


def gelu_tanh(v):
    return 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v ** 3)))


def encode(path, px):
    kv, w = load(path)
    get = lambda name: w[name].astype(np.float64)
    ps = kv["clip.vision.patch_size"]
    E = kv["clip.vision.embedding_length"]
    nh = kv["clip.vision.attention.head_count"]
    L = kv["clip.vision.block_count"]
    eps = kv["clip.vision.attention.layer_norm_epsilon"]
    ds_flags = array_field(path, "clip.vision.is_deepstack_layers") or [False] * L
    _, H_img, W = px.shape
    npx, npy = W // ps, H_img // ps
    n, hd = npx * npy, E // nh
    order = [(2 * tx + dx, 2 * ty + dy) for ty in range(npy // 2) for tx in range(npx // 2)
             for dy in range(2) for dx in range(2)]
    K = (get("v.patch_embd.weight") + get("v.patch_embd.weight.1")).reshape(E, -1)
    patches = np.stack([px[:, y * ps:(y + 1) * ps, x * ps:(x + 1) * ps].reshape(-1) for x, y in order])
    x = patches @ K.T + get("v.patch_embd.bias")

    pe = get("v.position_embd.weight")
    side = int(round(np.sqrt(pe.shape[0])))
    pe = pe.reshape(side, side, E)

    def pos(ox, oy):  # ggml_interpolate, bilinear with aligned corners
        if npx == side and npy == side:
            return pe[oy, ox]
        sfx = (npx - 1) / (side - 1) if npx > 1 else npx / side
        sfy = (npy - 1) / (side - 1) if npy > 1 else npy / side
        fx, fy = ox / sfx, oy / sfy
        x0, y0 = int(np.floor(fx)), int(np.floor(fy))
        x1, y1 = min(x0 + 1, side - 1), min(y0 + 1, side - 1)
        x0, y0 = min(max(x0, 0), side - 1), min(max(y0, 0), side - 1)
        dx, dy = min(max(fx - x0, 0), 1), min(max(fy - y0, 0), 1)
        return (pe[y0, x0] * (1 - dx) * (1 - dy) + pe[y0, x1] * dx * (1 - dy) + pe[y1, x0] * (1 - dx) * dy
                + pe[y1, x1] * dx * dy)

    x = x + np.stack([pos(ox, oy) for ox, oy in order])
    half, sec = hd // 2, hd // 4
    inv = 10000.0 ** (-2.0 * np.arange(sec) / half)
    ys = np.array([o[1] for o in order], dtype=np.float64)
    xs = np.array([o[0] for o in order], dtype=np.float64)
    ang = np.concatenate([ys[:, None] * inv[None], xs[:, None] * inv[None]], 1)
    cs, sn = np.cos(ang)[:, None], np.sin(ang)[:, None]

    def rope(t):  # pairs (i, i + hd/2): y for the first quarter of the pairs, x after
        a, b = t[..., :half], t[..., half:]
        return np.concatenate([a * cs - b * sn, a * sn + b * cs], -1)

    deepstack = []
    for l in range(L):
        p = f"v.blk.{l}."
        h = layer_norm(x, get(p + "ln1.weight"), get(p + "ln1.bias"), eps)
        qkv = h @ get(p + "attn_qkv.weight").T + get(p + "attn_qkv.bias")
        q, k, v = [qkv[:, i * E:(i + 1) * E].reshape(n, nh, hd) for i in range(3)]
        q, k = rope(q), rope(k)
        att = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(hd)
        att = np.exp(att - att.max(-1, keepdims=True))
        att /= att.sum(-1, keepdims=True)
        o = np.einsum("hqk,khd->qhd", att, v).reshape(n, E)
        x = x + o @ get(p + "attn_out.weight").T + get(p + "attn_out.bias")
        h = layer_norm(x, get(p + "ln2.weight"), get(p + "ln2.bias"), eps)
        h = gelu_tanh(h @ get(p + "ffn_up.weight").T + get(p + "ffn_up.bias"))
        x = x + h @ get(p + "ffn_down.weight").T + get(p + "ffn_down.bias")
        if ds_flags[l]:
            d = f"v.deepstack.{l}."
            f = layer_norm(x.reshape(n // 4, 4 * E), get(d + "norm.weight"), get(d + "norm.bias"), eps)
            f = gelu_tanh(f @ get(d + "fc1.weight").T + get(d + "fc1.bias"))
            deepstack.append(f @ get(d + "fc2.weight").T + get(d + "fc2.bias"))
    x = layer_norm(x, get("v.post_ln.weight"), get("v.post_ln.bias"), eps).reshape(n // 4, 4 * E)
    x = gelu_tanh(x @ get("mm.0.weight").T + get("mm.0.bias")) @ get("mm.2.weight").T + get("mm.2.bias")
    return np.concatenate([x] + deepstack, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("--pixels")
    ap.add_argument("--out")
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.tiny:
        w, h = 24, 16
        i = np.arange(3 * w * h, dtype=np.float32)
        px = (np.sin(np.float32(0.05) * i).astype(np.float32) * np.float32(0.9)).reshape(3, h, w).astype(np.float64)
    else:
        hdr = np.fromfile(a.pixels, dtype=np.int32, count=2)
        px = np.fromfile(a.pixels, dtype=np.float32, offset=8).reshape(3, int(hdr[0]) // 3, int(hdr[1]))
        px = px.astype(np.float64)
    rows = encode(a.mmproj, px)
    if a.tiny:
        P = rows.shape[1] // 2
        flat = rows.reshape(-1)
        idx = [r * rows.shape[1] + c for r in (0, rows.shape[0] - 1) for c in (0, 1, 2, 3, P, P + 1, P + 2, P + 3)]
        print("rows", rows.shape)
        print("    const std::pair<size_t, float> kRef[] = {" +
              ", ".join(f"{{{i}, {flat[i]:.6f}f}}" for i in idx) + "};")
        print(f"    const double kRefSum = {flat.sum():.6f};")
    if a.out:
        out = rows.astype(np.float32)
        with open(a.out, "wb") as f:
            np.array(out.shape, dtype=np.int32).tofile(f)
            out.tofile(f)


if __name__ == "__main__":
    main()
