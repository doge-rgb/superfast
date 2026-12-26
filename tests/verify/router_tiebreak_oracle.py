#!/usr/bin/env python3
"""tests/verify/router_tiebreak_oracle.py — verifier oracle (repo-model).

Reproduces oMLX's exact Layer-0 MoE router top-8 selection from the golden
input `c1_L0_mlp_hc_mixed` and shows the rule a raw-Metal router must follow
to match `c1_L0_moe_top8_indices` bit-for-bit:

  1. logits = quantized_matmul(x_bf16, gate_q8) -> **bf16** (MLX output dtype = input dtype)
  2. probs  = softmax(logits, precise=True)     -> **bf16**
  3. top-8 by bf16 prob; on exact bf16 ties at the cut, MLX argpartition keeps
     the **highest expert index** (12/12 tie rows on smoke_math).

Run (offline oracle only, never linked into superfast):
  python3 -I tests/verify/router_tiebreak_oracle.py
"""
import glob
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "tests/golden"
meta = json.loads((G / "layer_trace_4bit.json").read_text())["tensors"]
raw = (G / "layer_trace_4bit.bin").read_bytes()


def get(name):
    e = meta[name]
    dt = np.float32 if e["dtype"] == "float32" else np.int32
    return np.frombuffer(raw, dt, count=e["nbytes"] // 4, offset=e["offset"]).reshape(e["shape"])


x = mx.array(get("c1_L0_mlp_hc_mixed")).astype(mx.bfloat16)
gold = get("c1_L0_moe_top8_indices")
W = {}
for f in sorted(glob.glob(str(ROOT / "models/Qwen4-35B-A3B-Unbound-MLX-4bit/model-*.safetensors"))):
    d = mx.load(f)
    for k in ("weight", "scales", "biases"):
        for kk in d:
            if kk.endswith("layers.0.mlp.gate." + k) and "mtp" not in kk:
                W[k] = d[kk]

logits_bf16 = mx.quantized_matmul(x, W["weight"], W["scales"], W["biases"], transpose=True, group_size=64, bits=8)
p_bf16 = mx.softmax(logits_bf16, axis=-1, precise=True)
Wf = mx.dequantize(W["weight"], W["scales"], W["biases"], group_size=64, bits=8).astype(mx.float32)
p_f32 = mx.softmax(x.astype(mx.float32) @ Wf.T, axis=-1)
mx.eval(p_bf16, p_f32)
P = np.array(p_bf16.astype(mx.float32))
PF = np.array(p_f32)


def topk_rule(p, highest_index_on_tie):
    out = []
    for r in range(p.shape[0]):
        idx = np.arange(p.shape[1])
        key = idx if highest_index_on_tie else -idx
        order = np.lexsort((key, p[r]))[::-1]  # primary prob desc, secondary per rule
        out.append(order[:8])
    return np.array(out)


def setmatch(a, b):
    return sum(len(set(a[r]) & set(b[r])) for r in range(len(a)))


ties = sum(int(np.sort(P[r])[::-1][7] == np.sort(P[r])[::-1][8]) for r in range(P.shape[0]))
print(f"rows with bf16 tie at the 8/9 cut: {ties}/{P.shape[0]}")
print("FP32 logits + ascending-ID tie-break     :", setmatch(topk_rule(PF, False), gold), "/304")
print("bf16 logits/probs + ascending-ID tie     :", setmatch(topk_rule(P, False), gold), "/304")
print("bf16 logits/probs + HIGHEST-ID tie (oMLX):", setmatch(topk_rule(P, True), gold), "/304")
