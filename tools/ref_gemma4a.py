#!/usr/bin/env python3
"""Independent NumPy reference of the gemma4a audio encoder (Gemma 4 mmproj).

Written from llama.cpp's tools/mtmd/models/gemma4a.cpp and
mtmd_audio_preprocessor_gemma4a (b13759), in fp64: log-mel (periodic 320-sample
Hann window at the start of a 512-point frame, 10 ms hop, 160 samples of left
padding, HTK mel without area normalization, log of the magnitude clamped at
0.001), two stride-2 3 x 3 convolutions with a channel LayerNorm (weight only)
and ReLU, Conformer blocks (half-step SiLU feed-forwards with post norms,
causal attention over the last 12 frames with sinusoidal relative positions,
q / k scaling and a tanh softcap of 50, causal depthwise convolution with RMS
norms), the output projection, RMS norm and the input projection; clamped
linears (Gemma4ClippableLinear). One 30 s segment.

    python tools/ref_gemma4a.py mmproj.gguf --wav speech.wav --out rows.bin [--mel-out mel.bin]
    python tools/ref_gemma4a.py mmproj.gguf --samples s.f32 --out rows.bin

rows.bin / mel.bin: int32 rows, int32 cols, then float32 values (bench_audio's format).
"""
import argparse
import wave

import numpy as np

from ref_model import load

EPS = 1e-6
CHUNK, PAST = 12, 12


def dump(path, a):
    a = np.asarray(a, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(np.array(a.shape, dtype=np.int32).tobytes())
        f.write(a.tobytes())


def scalar(w, name, default):
    return float(w[name].reshape(-1)[0]) if name in w else default


def linear(w, base, x):
    """Gemma4ClippableLinear: optional input / output clamps beside the weight."""
    lo, hi = scalar(w, base + ".input_min", -np.inf), scalar(w, base + ".input_max", np.inf)
    y = np.clip(x, lo, hi) @ w[base + ".weight"].astype(np.float64).T
    return np.clip(y, scalar(w, base + ".output_min", -np.inf), scalar(w, base + ".output_max", np.inf))


def rms(x, g=None):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)
    return y if g is None else y * g


def log_mel(samples, n_mel):
    n = len(samples)
    with_left = n + 160
    frames = (with_left - 321) // 160 + 1
    needed = (frames - 1) * 160 + 512
    pad = max(needed - n, 160)
    x = np.zeros(pad + n)
    x[160:160 + n] = samples
    win = np.zeros(512)
    win[:320] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(320) / 320)
    idx = np.arange(512)[None, :] + 160 * np.arange(frames)[:, None]
    mag = np.abs(np.fft.rfft(x[idx] * win, axis=1))
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), n_mel + 2))
    f = np.arange(257) * (16000.0 / 512)
    fb = np.zeros((n_mel, 257))
    for m in range(n_mel):
        l, c, r = pts[m], pts[m + 1], pts[m + 2]
        up = (f >= l) & (f <= c)
        dn = (f > c) & (f <= r)
        fb[m, up] = (f[up] - l) / max(1e-30, c - l)
        fb[m, dn] = (r - f[dn]) / max(1e-30, r - c)
    return np.log(np.maximum(mag @ fb.T, 0.001))  # [frames, mels]


def conv_ln_relu(x, wt, g):
    """x [T][W][C]; wt [Co][C][3][3] (time, freq); stride 2, padding 1; LayerNorm over Co; ReLU."""
    T, W, C = x.shape
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    To, Wo = (T - 1) // 2 + 1, (W - 1) // 2 + 1
    out = np.zeros((To, Wo, wt.shape[0]))
    for kh in range(3):
        for kw in range(3):
            patch = xp[kh:kh + 2 * To:2, kw:kw + 2 * Wo:2, :]  # [To, Wo, C]
            out += patch @ wt[:, :, kh, kw].T
    mu = out.mean(-1, keepdims=True)
    var = ((out - mu) ** 2).mean(-1, keepdims=True)
    return np.maximum((out - mu) / np.sqrt(var + EPS) * g, 0.0)


def encode(kv, w, mel):
    H = int(kv["clip.audio.embedding_length"])
    nh = int(kv["clip.audio.attention.head_count"])
    hd = H // nh
    layers = int(kv["clip.audio.block_count"])
    f64 = lambda n: w[n].astype(np.float64)
    x = mel[:, :, None]
    for i in range(2):
        x = conv_ln_relu(x, f64(f"a.conv1d.{i}.weight"), f64(f"a.conv1d.{i}.norm.weight"))
    T = x.shape[0]
    x = x.reshape(T, -1) @ f64("a.input_projection.weight").T  # [time][freq * ch], channel fastest
    half = H // 2
    inc = np.log(10000.0) / max(half - 1, 1)
    dist = np.arange(PAST, -1, -1, dtype=np.float64)  # rows for distances 12 ... 0
    ang = dist[:, None] * np.exp(-np.arange(half) * inc)[None, :]
    pe = np.concatenate([np.sin(ang), np.cos(ang)], axis=1)
    q_scale = (1.0 / np.sqrt(hd)) / np.log(2.0)
    k_scale = np.log(1.0 + np.e) / np.log(2.0)
    silu = lambda v: v / (1.0 + np.exp(-v))
    for l in range(layers):
        p = f"a.blk.{l}."
        def ffn(sfx):
            h = linear(w, p + "ffn_up" + sfx, rms(x, f64(p + "ffn_norm" + sfx + ".weight")))
            h = linear(w, p + "ffn_down" + sfx, silu(h))
            return 0.5 * rms(h, f64(p + "ffn_post_norm" + sfx + ".weight"))
        x = x + ffn("")
        h = rms(x, f64(p + "attn_pre_norm.weight"))
        q = linear(w, p + "attn_q", h).reshape(T, nh, hd) * q_scale * f64(p + "per_dim_scale.weight")
        k = linear(w, p + "attn_k", h).reshape(T, nh, hd) * k_scale
        v = linear(w, p + "attn_v", h).reshape(T, nh, hd)
        rk = (pe @ f64(p + "attn_k_rel.weight").T).reshape(PAST + 1, nh, hd)
        o = np.zeros((T, nh, hd))
        for t in range(T):
            j0 = max(0, t - (PAST - 1))
            js = np.arange(j0, t + 1)
            ac = np.einsum("hd,jhd->hj", q[t], k[js])
            bd = np.einsum("hd,jhd->hj", q[t], rk[PAST - (t - js)])
            s = 50.0 * np.tanh((ac + bd) / 50.0)
            s = np.exp(s - s.max(1, keepdims=True))
            s /= s.sum(1, keepdims=True)
            o[t] = np.einsum("hj,jhd->hd", s, v[js])
        x = x + rms(linear(w, p + "attn_out", o.reshape(T, H)), f64(p + "attn_post_norm.weight"))
        # convolution module ("conv_norm" before, "norm_conv" after: swapped names in the GGUF)
        g2 = linear(w, p + "conv_pw1", rms(x, f64(p + "conv_norm.weight")))
        g = g2[:, :H] / (1.0 + np.exp(-g2[:, H:]))
        dw = f64(p + "conv_dw.weight")  # [H][K]
        K = dw.shape[1]
        gp = np.pad(g, ((K - 1, 0), (0, 0)))
        y = sum(gp[kk:kk + T] * dw[:, kk] for kk in range(K))
        y = silu(rms(y, f64(p + "norm_conv.weight")))
        x = x + linear(w, p + "conv_pw2", y)
        x = x + ffn("_1")
        x = rms(x, f64(p + "ln2.weight"))
    x = linear(w, "a.pre_encode.out", x) + f64("a.pre_encode.out.bias")
    x = rms(x)
    return linear(w, "mm.a.input_projection", x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mmproj")
    ap.add_argument("--wav")
    ap.add_argument("--samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mel-out")
    a = ap.parse_args()
    if a.wav:
        with wave.open(a.wav) as f:
            assert f.getframerate() == 16000 and f.getnchannels() == 1 and f.getsampwidth() == 2, "16 kHz mono 16-bit WAV"
            s = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float64) / 32768.0
    else:
        s = np.fromfile(a.samples, dtype=np.float32).astype(np.float64)
    s = s[:30 * 16000]
    kv, w = load(a.mmproj)
    mel = log_mel(s, int(kv["clip.audio.num_mel_bins"]))
    if a.mel_out:
        dump(a.mel_out, mel)
    dump(a.out, encode(kv, w, mel))


if __name__ == "__main__":
    main()
