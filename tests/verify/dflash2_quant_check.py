#!/usr/bin/env python3
"""tests/verify/dflash2_quant_check.py — verifier oracle (repo-model).

Question: superfast packs the DFlash2 drafter as Q4_G64 by default
(`sf_pack_qwen4.py --dflash-quant q4_g64`), while `tests/golden/layer_trace_4bit`
recorded a BF16 drafter. oMLX's own baseline ran with
`dflash_draft_quant_enabled=True` (4-bit, group 64). How much do BF16 vs Q4
drafts differ, and what acceptance does each get on the 8 golden cases?

Method: teacher-force each golden case (prompt + golden greedy output) through
the 4-bit target once, capture DFlash2 `stream_mean` taps at layers
{19,23,27,31,35}, then for every anchor position draft a causal block-8 with
(a) the BF16 drafter and (b) the drafter quantized by oMLX's own
`quantize_drafter(bits=4, group_size=64)`, scoring leading-match acceptance
against the golden continuation.

Offline oracle only (never linked into superfast):
  python3 -I tests/verify/dflash2_quant_check.py
"""
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models/Qwen4-35B-A3B-Unbound-MLX-4bit"
DFLASH_DIR = ROOT / "models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent"
OUT = ROOT / "tests/verify/dflash2_quant_check.json"


def main():
    t0 = time.time()
    configure_qwen4_exp_runtime(MODEL_DIR, mode="resident", mtp_enabled=True)
    from mlx_vlm.utils import load_model
    from mlx_vlm.models.qwen3_5.language import _create_qwen3_5_attention_mask, _create_qwen3_5_ssm_mask
    from omlx.speculative.dflash import load_dflash_drafter
    from omlx.speculative.dflash import kernels as dk
    from omlx.speculative.dflash import variants as dv
    from omlx.speculative.dflash import selection as dsel

    vlm = load_model(MODEL_DIR)
    lm = vlm.language_model
    qm = lm.model
    drafters = {
        "bf16": load_dflash_drafter(str(DFLASH_DIR), vlm, block_size=8, quant_enabled=False, verify_mode="dflash").model,
        "q4g64": load_dflash_drafter(str(DFLASH_DIR), vlm, block_size=8, quant_enabled=True,
                                     quant_bits=4, quant_group_size=64, verify_mode="dflash").model,
    }
    taps_ids = list(drafters["bf16"].config.target_layer_ids)
    mask_id = int(drafters["bf16"].config.mask_token_id)
    print(f"loaded target + 2 drafters in {time.time() - t0:.1f}s, taps={taps_ids}", flush=True)

    def target_taps(tokens):
        inputs = mx.array([tokens], dtype=mx.int32)
        T = len(tokens)
        cache = lm.make_cache()
        H = mx.tile(qm.embed_tokens(inputs), (1, 1, qm.args.hc_count))
        fa = _create_qwen3_5_attention_mask(H, cache[qm.fa_idx])
        ssm = _create_qwen3_5_ssm_mask(H, cache[qm.ssm_idx])
        for i in qm._ple_layer_ids:
            qm.layers[i]["ple"].ple_embedding.schedule_host_inputs(inputs, cache[i])
        caps = {}
        for idx, layer in enumerate(qm.layers):
            H = layer(H, inputs, mask=(ssm if layer.is_linear else fa), cache=cache[idx], position_ids=None)
            if idx in taps_ids:
                caps[idx] = H.reshape(1, T, qm.args.hc_count, -1).mean(axis=-2)
        cat = mx.concatenate([caps[i] for i in taps_ids], axis=-1)
        mx.eval(cat)
        return cat

    def draft(model, h_ctx, anchor, q_off):
        T = h_ctx.shape[1]
        B = 8
        ids = mx.array([[anchor] + [mask_id] * (B - 1)], dtype=mx.int32)
        h = model._embed_input_tokens(ids)
        pos = mx.arange(B)
        mask = mx.concatenate(
            [mx.ones((1, 1, B, T), dtype=mx.bool_), (pos[None, :] <= pos[:, None])[None, None]], axis=-1
        )
        base = mx.array([0], dtype=mx.int32)
        qo = mx.array([q_off], dtype=mx.int32)
        for layer in model.layers:
            at = layer.self_attn
            res = h
            x, ka = dk.conv_prepare(layer.attention_conv, layer.input_layernorm(h))
            q, ck, cv, bk, bv = dv.project_qkv(at, x, h_ctx)
            ck = at.k_norm(ck.reshape(1, T, at.n_kv_heads, at.head_dim)).transpose(0, 2, 1, 3)
            cv = cv.reshape(1, T, at.n_kv_heads, at.head_dim).transpose(0, 2, 1, 3)
            q = at.q_norm(q.reshape(1, B, at.n_heads, at.head_dim)).transpose(0, 2, 1, 3)
            bk = at.k_norm(bk.reshape(1, B, at.n_kv_heads, at.head_dim)).transpose(0, 2, 1, 3)
            bv = bv.reshape(1, B, at.n_kv_heads, at.head_dim).transpose(0, 2, 1, 3)
            if layer.use_rope:
                ck = model.rope(ck, offset=base)
                q = model.rope(q, offset=qo)
                bk = model.rope(bk, offset=qo)
            a = mx.fast.scaled_dot_product_attention(
                q, mx.concatenate([ck, bk], axis=2), mx.concatenate([cv, bv], axis=2), scale=at.scale, mask=mask
            ).transpose(0, 2, 1, 3).reshape(1, B, -1)
            h = res + dk.conv_finish(layer.attention_conv, at.o_proj(a), ka)
            res = h
            m, km = dk.conv_prepare(layer.mlp_conv, layer.post_attention_layernorm(h))
            h = res + dk.conv_finish(layer.mlp_conv, layer.mlp(m), km)
        dn = model.norm(h[:, 1:])
        toks = model.candidate_selector.select(
            dn, model._logits(dn), mx.array([anchor], dtype=mx.int32), dsel.greedy_proposals
        )
        mx.eval(toks)
        return np.array(toks[0]).tolist()

    cases = json.loads((ROOT / "tests/golden/golden_4bit_greedy.json").read_text())["cases"]
    report = {"cases": {}, "note": "acceptance = leading draft tokens equal to golden greedy continuation"}
    tot = {k: [0, 0] for k in drafters}  # accepted, blocks
    same_blocks = 0
    n_blocks = 0
    for c in cases:
        p, o = c["prompt_token_ids"], c["output_token_ids"]
        toks = p + o
        cat = target_taps(toks)
        per = {k: [] for k in drafters}
        hctx = {k: m.hidden_norm(m.fc(cat)) for k, m in drafters.items()}
        for t in range(len(p) - 1, len(toks) - 2):
            anchor = toks[t + 1]
            gold = toks[t + 2: t + 9]
            outs = {}
            for k, m in drafters.items():
                d = draft(m, hctx[k][:, : t + 1], anchor, t + 1)
                outs[k] = d
                acc = 0
                for a, b in zip(d, gold):
                    if a != b:
                        break
                    acc += 1
                per[k].append(acc)
                tot[k][0] += acc
                tot[k][1] += 1
            same_blocks += int(outs["bf16"] == outs["q4g64"])
            n_blocks += 1
        report["cases"][c["id"]] = {
            k: {"blocks": len(v), "mean_accepted": float(np.mean(v)) if v else 0.0} for k, v in per.items()
        }
        print(c["id"], {k: round(float(np.mean(v)), 3) for k, v in per.items()}, flush=True)
    report["overall"] = {
        k: {"blocks": b, "mean_accepted_per_block": a / max(1, b), "tokens_per_verify": 1 + a / max(1, b)}
        for k, (a, b) in tot.items()
    }
    report["identical_draft_blocks_bf16_vs_q4"] = f"{same_blocks}/{n_blocks}"
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["overall"], indent=2), "\nidentical blocks:", report["identical_draft_blocks_bf16_vs_q4"])
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
