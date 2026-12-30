#!/usr/bin/env python3
"""Independent NumPy reference of the gemma4uv vision embedder (Gemma 4 12B mmproj).

Written from llama.cpp's tools/mtmd/models/gemma4uv.cpp, in fp64: patches of
patch_size * 3 pixels (pixels as given, laid out (channel, y, x) as ggml's
im2col), LayerNorm (eps 1e-5), the patch linear with bias, LayerNorm, x / y
position tables, LayerNorm, RMS norm without a weight (the file's eps) and the
input projection. No ViT layers, no pooling.

    python tools/ref_gemma4uv.py mmproj.gguf --pixels px.bin --out rows.bin
    python tools/ref_gemma4uv.py mmproj.gguf --tiny

px.bin: as bench_vision writes it (planar [3][h][w] values in [0, 1]).
"""
import argparse

import numpy as np

from ref_model import load


def encode(path, px, merge=3):
    kv, w = load(path)
    get = lambda n: w[n].astype(np.float64)
    E = kv["clip.vision.embedding_length"]
    ps = kv["clip.vision.patch_size"] * merge
    eps = kv["clip.vision.attention.layer_norm_epsilon"]
    _, H, W = px.shape
    npx, npy = W // ps, H // ps
    n = npx * npy

    def layer_norm(x, i):
        m = x.mean(-1, keepdims=True)
        v = ((x - m) ** 2).mean(-1, keepdims=True)
        return (x - m) / np.sqrt(v + 1e-5) * get(f"v.patch_norm.{i}.weight") + get(f"v.patch_norm.{i}.bias")

    patches = np.stack([px[:, (i // npx) * ps:(i // npx + 1) * ps, (i % npx) * ps:(i % npx + 1) * ps].reshape(-1)
                        for i in range(n)])
    x = layer_norm(patches, 1) @ get("v.patch_embd.weight").T + get("v.patch_embd.bias")
    x = layer_norm(x, 2)
    pe = get("v.position_embd.weight")  # [2, side, E]
    cols, rows = np.arange(n) % npx, np.arange(n) // npx
    x = layer_norm(x + pe[0][cols] + pe[1][rows], 3)
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    return x @ get("mm.input_projection.weight").T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("--pixels")
    ap.add_argument("--out")
    ap.add_argument("--tiny", action="store_true", help="the fixed 24 x 24 pixels of test_gemma4_vision")
    ap.add_argument("--merge", type=int, default=3)
    a = ap.parse_args()
    if a.tiny:
        i = np.arange(3 * 24 * 24, dtype=np.float32)
        px = ((np.sin(np.float32(0.05) * i).astype(np.float32) + np.float32(1)) * np.float32(0.5)).reshape(3, 24, 24)
        flat = encode(a.mmproj, px.astype(np.float64), a.merge).reshape(-1)
        idx = [0, 1, 2, 3, 64, 100, 200, 255]
        print("    const std::pair<size_t, float> kRef[] = {" + ", ".join(f"{{{j}, {flat[j]:.6f}f}}" for j in idx) + "};")
        print(f"    const double kRefSum = {flat.sum():.6f};")
        return
    hdr = np.fromfile(a.pixels, dtype=np.int32, count=2)
    px = np.fromfile(a.pixels, dtype=np.float32, offset=8).reshape(3, int(hdr[0]) // 3, int(hdr[1])).astype(np.float64)
    rows = encode(a.mmproj, px, a.merge).astype(np.float32)
    with open(a.out, "wb") as f:
        np.array(rows.shape, dtype=np.int32).tofile(f)
        rows.tofile(f)


if __name__ == "__main__":
    main()
