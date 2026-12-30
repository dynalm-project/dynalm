#!/usr/bin/env python3
"""Independent NumPy reference (fp64) of the LFM3-Audio encoder (mmproj
clip.audio.projector_type lfm3a).

Written from llama.cpp b13759's tools/mtmd/models/lfm3a.cpp and
mtmd_audio_preprocessor_lfm3a (not from the C++ runtime). Generates the golden
rows of the C++ tests and checks real files:

    python tools/ref_lfm3a.py mmproj.gguf audio.wav --out rows.bin [--mel mel.bin]
    python tools/ref_lfm3a.py mmproj.gguf --sine 4800 --out rows.bin   (a test tone)

Output files: int32 rows, int32 cols, then float32 values (row-major), as
DynaLM's bench_audio and llama.cpp's reference dumps.
"""
import argparse
import math
import struct
import wave

import numpy as np
from gguf import GGUFReader

from ref_model import load


def read_wav16k(path):
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getframerate() != 16000:
            raise SystemExit("expects 16-bit 16 kHz WAV")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
        return x.reshape(-1, w.getnchannels()).mean(axis=1)


def log_mel(x, n_mel):
    n_fft, hop = 400, 160
    n = len(x)
    padded = n_fft if n <= n_fft else n + (hop - (n - n_fft) % hop) % hop
    x = np.concatenate([x, np.zeros(padded - n)])
    frames = (padded - n_fft) // hop + 1
    win = 0.5 * (1 - np.cos(2 * np.pi * np.arange(n_fft) / n_fft))
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    spec = np.fft.rfft(x[idx] * win, axis=1)
    power = spec.real ** 2 + spec.imag ** 2  # [frames, 201]
    # Slaney mel scale, area-normalized triangles over 0 .. 8 kHz
    def hz_to_mel(f):
        return f * 3 / 200 if f < 1000 else 15 + math.log(f / 1000) / (math.log(6.4) / 27)

    def mel_to_hz(m):
        return m * 200 / 3 if m < 15 else 1000 * math.exp((m - 15) * (math.log(6.4) / 27))

    lo, hi = hz_to_mel(0), hz_to_mel(8000)
    hz = [mel_to_hz(lo + (hi - lo) * i / (n_mel + 1)) for i in range(n_mel + 2)]
    fb = np.zeros((n_mel, n_fft // 2 + 1))
    for m in range(n_mel):
        fl, fc, fr = hz[m], hz[m + 1], hz[m + 2]
        for k in range(n_fft // 2 + 1):
            f = k * 16000 / n_fft
            w = (f - fl) / (fc - fl) if fl <= f <= fc else ((fr - f) / (fr - fc) if fc < f <= fr else 0.0)
            fb[m, k] = w * 2 / (fr - fl)
    mel = power @ fb.T
    return (np.log10(np.maximum(mel, 1e-12)) + 4) / 4  # [frames, n_mel]


def conv_s2(a, w, b, depthwise):
    """a: [T, F, Cin]; w: [Cout, Cin|1, 3 (freq), 3 (time)]; stride 2, padding 1."""
    T, F, Cin = a.shape
    To, Fo = (T + 1) // 2, (F + 1) // 2
    p = np.zeros((T + 2, F + 2, Cin))
    p[1:T + 1, 1:F + 1] = a
    out = np.zeros((To, Fo, w.shape[0])) + b
    for kh in range(3):
        for kw in range(3):
            patch = p[kw:kw + 2 * To:2, kh:kh + 2 * Fo:2, :]  # [To, Fo, Cin]
            if depthwise:
                out += patch * w[:, 0, kh, kw]
            else:
                out += patch @ w[:, :, kh, kw].T
    return out


def rms(x, g, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * g


def silu(x):
    return x / (1 + np.exp(-x))


def encode(kv, w, x):
    W = lambda n: w[n].astype(np.float64)
    n_mel = kv["clip.audio.num_mel_bins"]
    H, nh, nkv = kv["clip.audio.embedding_length"], kv["clip.audio.attention.head_count"], kv["clip.audio.attention.head_count_kv"]
    win, eps = kv["clip.audio.window_size"], kv["clip.audio.attention.layer_norm_epsilon"]
    hd = H // nh
    mel = log_mel(x, n_mel)
    a = mel[:, :, None]
    a = silu(conv_s2(a, W("a.conv1d.0.weight"), W("a.conv1d.0.bias").reshape(-1), False))
    for dw, pw in ((2, 3), (5, 6)):
        a = conv_s2(a, W(f"a.conv1d.{dw}.weight"), W(f"a.conv1d.{dw}.bias").reshape(-1), True)
        a = silu(a @ W(f"a.conv1d.{pw}.weight")[:, :, 0, 0].T + W(f"a.conv1d.{pw}.bias").reshape(-1))
    T, Fq, C = a.shape
    flat = a.transpose(0, 2, 1).reshape(T, C * Fq)  # frequency fastest
    h = flat @ W("a.pre_encode.out.weight").T + W("a.pre_encode.out.bias")
    pos = np.arange(T)
    inv = 1e6 ** (-2.0 * np.arange(hd // 2) / hd)
    ang = pos[:, None] * inv[None, :]
    cs, sn = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    def rope(t):
        a0, a1 = t[..., :hd // 2], t[..., hd // 2:]
        return np.concatenate([a0 * cs - a1 * sn, a0 * sn + a1 * cs], axis=-1)

    l = 0
    while f"a.blk.{l}.ln1.weight" in w:
        p = f"a.blk.{l}."
        z = rms(h, W(p + "ln1.weight"), eps)
        if p + "conv_dw.weight" in w:
            bcx = z @ W(p + "conv_pw1.weight").T
            b, c, xx = bcx[:, :H], bcx[:, H:2 * H], bcx[:, 2 * H:]
            k = W(p + "conv_dw.weight")  # [H, K]
            K = k.shape[1]
            bx = np.concatenate([np.zeros((K - 1, H)), b * xx])
            conv = np.stack([np.sum(bx[t:t + K] * k.T, axis=0) for t in range(T)])
            y = (c * conv) @ W(p + "conv_pw2.weight").T
        else:
            q = rope(rms((z @ W(p + "attn_q.weight").T).reshape(T, nh, hd), W(p + "attn_q_norm.weight"), eps))
            kk = rope(rms((z @ W(p + "attn_k.weight").T).reshape(T, nkv, hd), W(p + "attn_k_norm.weight"), eps))
            v = (z @ W(p + "attn_v.weight").T).reshape(T, nkv, hd)
            d = pos[:, None] - pos[None, :]
            mask = (d >= 0) & (d < win)
            o = np.zeros((T, nh, hd))
            for hh in range(nh):
                g = hh // (nh // nkv)
                s = np.where(mask, (q[:, hh] @ kk[:, g].T) / math.sqrt(hd), -np.inf)
                s = np.exp(s - s.max(axis=1, keepdims=True))
                o[:, hh] = (s / s.sum(axis=1, keepdims=True)) @ v[:, g]
            y = o.reshape(T, H) @ W(p + "attn_out.weight").T
        h = h + y
        z = rms(h, W(p + "ln2.weight"), eps)
        h = h + (silu(z @ W(p + "ffn_gate.weight").T) * (z @ W(p + "ffn_up.weight").T)) @ W(p + "ffn_down.weight").T
        l += 1
    h = rms(h, W("a.post_ln.weight"), eps)
    mu = h.mean(axis=1, keepdims=True)
    h = (h - mu) / np.sqrt(((h - mu) ** 2).mean(axis=1, keepdims=True) + 1e-5) * W("mm.a.mlp.0.weight") + W("mm.a.mlp.0.bias")
    u = h @ W("mm.a.mlp.1.weight").T + W("mm.a.mlp.1.bias")
    from math import erf
    u = 0.5 * u * (1 + np.vectorize(erf)(u / math.sqrt(2)))
    return mel, u @ W("mm.a.mlp.3.weight").T + W("mm.a.mlp.3.bias")


def dump(path, a):
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", a.shape[0], a.shape[1]))
        f.write(a.astype(np.float32).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("wav", nargs="?")
    ap.add_argument("--sine", type=int, help="instead of a WAV: this many samples of the test tone")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mel")
    a = ap.parse_args()
    kv, w = load(a.mmproj)
    if a.sine:
        t = np.arange(a.sine)
        x = 0.4 * np.sin(2 * np.pi * 440 * t / 16000) + 0.2 * np.sin(2 * np.pi * 1250 * t / 16000 + 0.3)
    else:
        x = read_wav16k(a.wav)
    mel, rows = encode(kv, w, x)
    dump(a.out, rows)
    if a.mel:
        dump(a.mel, mel)
    print(f"{rows.shape[0]} rows of {rows.shape[1]}; sum {rows.sum():.6f}; sumsq {(rows ** 2).sum():.6f}")


if __name__ == "__main__":
    main()
