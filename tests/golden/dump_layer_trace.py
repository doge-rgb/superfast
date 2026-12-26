#!/usr/bin/env python3
"""One-time offline reference oracle dumping per-layer binary float32/int32 traces
for Qwen4-35B-A3B-Unbound-MLX-4bit + MTP + DFlash2 into layer_trace_4bit.{bin,json}.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime

GOLDEN_DIR = Path(__file__).resolve().parent
ROOT = GOLDEN_DIR.parents[1]
MODEL_DIR = ROOT / "models/Qwen4-35B-A3B-Unbound-MLX-4bit"
DFLASH_DIR = ROOT / "models/Qwen4-35B-A3B-Dflash2-Uncensored-Agent"


class BinaryTraceWriter:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        self.fh = open(bin_path, "wb")
        self.offset = 0
        self.entries: dict[str, dict] = {}

    def add(self, name: str, arr, dtype: str = "float32") -> np.ndarray:
        if isinstance(arr, mx.array):
            mx.eval(arr)
            if arr.dtype == mx.bfloat16:
                arr = arr.astype(mx.float32)
            np_arr = np.array(arr)
        else:
            np_arr = np.asarray(arr)
        target_dt = np.dtype("<f4") if dtype == "float32" else np.dtype("<i4")
        np_arr = np.ascontiguousarray(np_arr.astype(target_dt))
        raw = np_arr.tobytes()
        # 16-byte align every tensor entry
        pad = (16 - (self.offset % 16)) % 16
        if pad:
            self.fh.write(b"\x00" * pad)
            self.offset += pad
        self.entries[name] = {
            "offset": self.offset,
            "nbytes": len(raw),
            "dtype": dtype,
            "shape": list(np_arr.shape),
            "l2_norm": float(np.linalg.norm(np_arr.astype(np.float64))),
            "sum": float(np.sum(np_arr.astype(np.float64))),
            "first8": np_arr.reshape(-1)[:8].tolist(),
        }
        self.fh.write(raw)
        self.offset += len(raw)
        return np_arr

    def close(self):
        self.fh.close()


def topk_np(logits_1d: np.ndarray, k: int = 16):
    idx = np.argsort(-logits_1d)[:k].astype(np.int32)
    vals = logits_1d[idx].astype(np.float32)
    return idx, vals


def main():
    t0 = time.time()
    print("== Configuring Qwen4-Exp runtime (MTP enabled) & loading 4-bit model ==", flush=True)
    configure_qwen4_exp_runtime(MODEL_DIR, mode="resident", mtp_enabled=True)
    from mlx_vlm.utils import load_model
    from mlx_vlm.models.qwen3_5.language import (
        _create_qwen3_5_attention_mask,
        _create_qwen3_5_ssm_mask,
    )

    vlm_model = load_model(MODEL_DIR)
    lm = vlm_model.language_model
    qmodel = lm.model
    mtp_mod = lm.get_mtp_module()
    assert mtp_mod is not None, "Expected embedded MTP module to be loaded!"
    print(f"  Loaded target model + MTP in {time.time() - t0:.1f}s", flush=True)

    # Load DFlash2 drafter via omlx.speculative.dflash (which enables causal block_size=8 DFlash2!)
    from omlx.speculative.dflash import load_dflash_drafter
    from omlx.speculative.dflash import kernels as df_kernels
    from omlx.speculative.dflash import variants as df_variants

    df_drafter = load_dflash_drafter(
        str(DFLASH_DIR),
        vlm_model,
        block_size=8,
        quant_enabled=False,
        verify_mode="dflash",
    )
    dflash = df_drafter.model
    df_cfg = dflash.config
    print(
        f"  Loaded DFlash2 drafter (BF16, causal={df_drafter.causal}, block_size={df_drafter.block_size}, "
        f"target_layers={df_drafter.target_layer_ids})",
        flush=True,
    )

    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    writer = BinaryTraceWriter(GOLDEN_DIR / "layer_trace_4bit.bin")
    meta: dict = {
        "model_path": str(MODEL_DIR.relative_to(ROOT)),
        "dflash2_path": str(DFLASH_DIR.relative_to(ROOT)),
        "cases": {},
    }

    # =========================================================================
    # CASE 1: smoke_math ("17 乘以 23 等于多少？只回答数字。", thinking off)
    # =========================================================================
    print("== Running Case 1: smoke_math prefill + 1 decode + MTP + DFlash2 ==", flush=True)
    user_prompt = "17 乘以 23 等于多少？只回答数字。"
    rendered = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    prompt_ids = tok.encode(rendered, add_special_tokens=False).ids
    T = len(prompt_ids)
    inputs = mx.array([prompt_ids], dtype=mx.int32)
    writer.add("c1_prompt_token_ids", np.array(prompt_ids, dtype=np.int32), "int32")

    cache = lm.make_cache()
    embed_out = qmodel.embed_tokens(inputs)
    writer.add("c1_embed_out", embed_out[0])
    H = mx.tile(embed_out, (1, 1, qmodel.args.hc_count))
    writer.add("c1_H_init_last", H[0, -1])

    fa_mask = _create_qwen3_5_attention_mask(H, cache[qmodel.fa_idx])
    ssm_mask = _create_qwen3_5_ssm_mask(H, cache[qmodel.ssm_idx])

    for index in qmodel._ple_layer_ids:
        qmodel.layers[index]["ple"].ple_embedding.schedule_host_inputs(inputs, cache[index])

    dflash_captures_mean = {}
    dflash_captures_mixer = {}
    dflash_captures_attnin = {}
    target_tap_set = set(df_cfg.target_layer_ids)  # {19, 23, 27, 31, 35}

    for idx, layer in enumerate(qmodel.layers):
        lcache = cache[idx]
        lmask = ssm_mask if layer.is_linear else fa_mask

        if idx == 0:
            # Trace Layer 0 step-by-step
            mixed_a, hyper_in_a, inj_a = layer.attn_hyper_connection(H)
            writer.add("c1_L0_attn_hc_mixed", mixed_a[0])
            writer.add("c1_L0_attn_hc_inj", inj_a[0])
            attn_out = layer.linear_attn(mixed_a, mask=lmask, cache=lcache)
            writer.add("c1_L0_linear_attn_out", attn_out[0])
            # Inspect GDN conv state (lcache[0]) and recurrent state (lcache[1])
            mx.eval(lcache[0], lcache[1])
            writer.add("c1_L0_gdn_conv_state", lcache[0][0])
            gdn_state_np = np.array(lcache[1][0].astype(mx.float32))  # [32, 128, 128]
            writer.add("c1_L0_gdn_state_head0", gdn_state_np[0])
            H = hyper_in_a + (attn_out[..., None, :] * inj_a[..., None]).reshape(hyper_in_a.shape)
            writer.add("c1_L0_H_after_attn_last", H[0, -1])

            mixed_m, hyper_in_m, inj_m = layer.mlp_hyper_connection(H)
            writer.add("c1_L0_mlp_hc_mixed", mixed_m[0])
            writer.add("c1_L0_mlp_hc_inj", inj_m[0])

            # Trace MoE routing + shared + routed on Layer 0
            moe = layer.mlp
            gates = mx.softmax(moe.gate(mixed_m), axis=-1, precise=True)
            k_top = moe.top_k
            inds = mx.argpartition(gates, kth=-k_top, axis=-1)[..., -k_top:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            if moe.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)
            # Sort top-8 by descending score for deterministic comparison
            mx.eval(inds, scores)
            inds_np = np.array(inds[0], dtype=np.int32)
            scores_np = np.array(scores[0].astype(mx.float32))
            order = np.argsort(-scores_np, axis=-1)
            inds_sorted = np.take_along_axis(inds_np, order, axis=-1)
            scores_sorted = np.take_along_axis(scores_np, order, axis=-1)
            writer.add("c1_L0_moe_top8_indices", inds_sorted, "int32")
            writer.add("c1_L0_moe_top8_scores", scores_sorted, "float32")

            routed_y = (moe.switch_mlp(mixed_m, inds) * scores[..., None]).sum(axis=-2)
            shared_scale = moe._shared_expert_scale(mixed_m)
            shared_y = shared_scale * moe.shared_expert(mixed_m)
            mlp_out = routed_y + shared_y
            writer.add("c1_L0_moe_routed_out", routed_y[0])
            writer.add("c1_L0_moe_shared_scale", shared_scale[0])
            writer.add("c1_L0_moe_shared_out", shared_y[0])
            writer.add("c1_L0_mlp_out", mlp_out[0])

            H = hyper_in_m + (mlp_out[..., None, :] * inj_m[..., None]).reshape(hyper_in_m.shape)
            writer.add("c1_L0_H_out", H[0])

        elif idx == 1:
            # Trace Layer 1 PLE step-by-step
            ple = layer.ple
            ple_emb_mod = ple.ple_embedding
            # Compute exact ngram_ids too
            prev_ctx = mx.full((1, ple_emb_mod.context_len), ple_emb_mod.eos_token_id, dtype=mx.int64)
            tok_hist = mx.concatenate([prev_ctx, inputs.astype(mx.int64)], axis=-1)
            shifted = [ple_emb_mod._shift_right_ignore_eos(tok_hist, s) for s in range(ple_emb_mod.ngram_size)]
            blocks = []
            for ng in range(2, ple_emb_mod.ngram_size + 1):
                st = (ng - 2) * ple_emb_mod.heads_per_ngram
                en = st + ple_emb_mod.heads_per_ngram
                mixed_ids = shifted[0] * ple_emb_mod.layer_multipliers[0]
                for pos_i in range(1, ng):
                    mixed_ids = mx.bitwise_xor(mixed_ids, shifted[pos_i] * ple_emb_mod.layer_multipliers[pos_i])
                ng_ids = (mixed_ids[..., None] % ple_emb_mod.ngram_heads_vocab_sizes[st:en][None, None]) + ple_emb_mod.ngram_heads_offsets[st:en][None, None]
                blocks.append(ng_ids)
            ngram_ids = mx.concatenate(blocks, axis=-1)[:, -T:]
            writer.add("c1_L1_ple_ngram_ids", np.array(ngram_ids[0], dtype=np.int32), "int32")

            ple_emb = ple.ple_embedding(inputs, lcache).astype(H.dtype)
            writer.add("c1_L1_ple_emb", ple_emb[0])
            keys = ple.norm_key(ple.key_proj(ple_emb)).reshape(1, T, ple.hc_count, ple.hidden_size)
            vals = ple.value_proj(ple_emb)
            queries = ple.norm_query(H).reshape(1, T, ple.hc_count, ple.hidden_size)
            gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(ple.hidden_size)
            gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
            gated_vals = (mx.sigmoid(gate) * vals[..., None, :]).reshape(1, T, -1)
            normed_c = ple.norm_conv(gated_vals)
            conv_res = ple._short_conv(normed_c, lcache)
            conv_c = conv_res[0] if isinstance(conv_res, tuple) else conv_res
            writer.add("c1_L1_ple_gated_last", gated_vals[0, -1])
            writer.add("c1_L1_ple_conv_out_last", conv_c[0, -1])
            H = H + gated_vals + conv_c
            writer.add("c1_L1_H_after_ple_last", H[0, -1])

            # Rest of Layer 1
            mixed_a, hyper_in_a, inj_a = layer.attn_hyper_connection(H)
            attn_out = layer.linear_attn(mixed_a, mask=lmask, cache=lcache)
            H = hyper_in_a + (attn_out[..., None, :] * inj_a[..., None]).reshape(hyper_in_a.shape)
            mixed_m, hyper_in_m, inj_m = layer.mlp_hyper_connection(H)
            mlp_out = layer.mlp(mixed_m)
            H = hyper_in_m + (mlp_out[..., None, :] * inj_m[..., None]).reshape(hyper_in_m.shape)
            writer.add("c1_L1_H_out_last", H[0, -1])

        elif idx == 3:
            mixed_a, hyper_in_a, inj_a = layer.attn_hyper_connection(H)
            writer.add("c1_L3_attn_hc_mixed", mixed_a[0])
            attn_out = layer.self_attn(mixed_a, mask=lmask, cache=lcache)
            writer.add("c1_L3_full_attn_out", attn_out[0])
            H = hyper_in_a + (attn_out[..., None, :] * inj_a[..., None]).reshape(hyper_in_a.shape)
            mixed_m, hyper_in_m, inj_m = layer.mlp_hyper_connection(H)
            mlp_out = layer.mlp(mixed_m)
            H = hyper_in_m + (mlp_out[..., None, :] * inj_m[..., None]).reshape(hyper_in_m.shape)
            writer.add("c1_L3_H_out_last", H[0, -1])

        else:
            if idx in target_tap_set:
                mixed_tap, _, _ = layer.attn_hyper_connection(H)
                dflash_captures_attnin[idx] = mixed_tap
            H = layer(H, inputs, mask=lmask, cache=lcache, position_ids=None)

        if idx == 19:
            writer.add("c1_L19_H_out_last", H[0, -1])
        if idx == 39:
            writer.add("c1_L39_H_out_all", H[0])
            writer.add("c1_L39_H_out_last", H[0, -1])
        if idx in target_tap_set:
            dflash_captures_mean[idx] = H.reshape(1, T, qmodel.args.hc_count, -1).mean(axis=-2)
            dflash_captures_mixer[idx] = qmodel.hyper_connection_mixer(H)

    H_prefill_all = H
    final_mixed = qmodel.hyper_connection_mixer(H)
    writer.add("c1_prefill_final_mixer_out", final_mixed[0, -1])
    logits_last = lm.lm_head(final_mixed[:, -1:, :])[0, 0].astype(mx.float32)
    mx.eval(logits_last)
    logits_np = np.array(logits_last)
    top16_ids, top16_vals = topk_np(logits_np, 16)
    argmax_tok0 = int(top16_ids[0])
    writer.add("c1_prefill_top16_ids", top16_ids, "int32")
    writer.add("c1_prefill_top16_logits", top16_vals, "float32")

    # MTP trace: prime MTP cache on prompt[0..T-2] paired with prompt[1..T-1],
    # then step MTP on H_prefill_all[:, -1:, :] paired with argmax_tok0!
    mtp_cache = lm.make_mtp_cache()
    if T > 1:
        _ = lm.mtp_forward(H_prefill_all[:, :-1, :], inputs[:, 1:], mtp_cache)
    next_tok_arr = mx.array([[argmax_tok0]], dtype=mx.int32)
    mtp_fused = mtp_mod.fuse_inputs(qmodel.embed_tokens(next_tok_arr), H_prefill_all[:, -1:, :])
    writer.add("c1_mtp_fused_H", mtp_fused[0, 0])
    mtp_logits = lm.mtp_forward(H_prefill_all[:, -1:, :], next_tok_arr, mtp_cache)[0, 0].astype(mx.float32)
    mx.eval(mtp_logits)
    mtp_top16_ids, mtp_top16_vals = topk_np(np.array(mtp_logits), 16)
    mtp_argmax = int(mtp_top16_ids[0])
    writer.add("c1_mtp_top16_ids", mtp_top16_ids, "int32")
    writer.add("c1_mtp_top16_logits", mtp_top16_vals, "float32")

    # DFlash2 trace: exact causal block_size=8 forward matching omlx.speculative.dflash.drafter._draft_batched!
    def run_dflash_once(cap_dict):
        cc = mx.concatenate([cap_dict[lid] for lid in df_cfg.target_layer_ids], axis=-1)
        hc = dflash.hidden_norm(dflash.fc(cc))  # [1, T, 2048]
        bids = mx.array([[argmax_tok0] + [int(df_cfg.mask_token_id)] * (df_cfg.block_size - 1)], dtype=mx.int32)
        dh = dflash._embed_input_tokens(bids)  # [1, 8, 2048]
        B_blk = int(df_cfg.block_size)
        # Causal mask over [T context tokens + 8 block tokens]:
        # every block row j in 0..7 sees all T context tokens (within sliding_window-1=2047) + block cols 0..j!
        ctx_mask = mx.ones((1, 1, B_blk, T), dtype=mx.bool_)
        pos_b = mx.arange(B_blk)
        blk_mask = (pos_b[None, :] <= pos_b[:, None])[None, None, :, :]
        full_mask = mx.concatenate([ctx_mask, blk_mask], axis=-1)  # [1, 1, 8, T+8]
        base_arr = mx.array([0], dtype=mx.int32)
        q_off = mx.array([T], dtype=mx.int32)
        l_outs = []
        for l_i, df_l in enumerate(dflash.layers):
            attn = df_l.self_attn
            res = dh
            x_n = df_l.input_layernorm(dh)
            x_p, kern_a = df_kernels.conv_prepare(df_l.attention_conv, x_n)
            q_raw, ck_raw, cv_raw, bk_raw, bv_raw = df_variants.project_qkv(attn, x_p, hc)
            ck = attn.k_norm(ck_raw.reshape(1, T, attn.n_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            cv = cv_raw.reshape(1, T, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            if df_l.use_rope:
                ck = dflash.rope(ck, offset=base_arr)
            qq = attn.q_norm(q_raw.reshape(1, B_blk, attn.n_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            bk = attn.k_norm(bk_raw.reshape(1, B_blk, attn.n_kv_heads, attn.head_dim)).transpose(0, 2, 1, 3)
            bv = bv_raw.reshape(1, B_blk, attn.n_kv_heads, attn.head_dim).transpose(0, 2, 1, 3)
            if df_l.use_rope:
                qq = dflash.rope(qq, offset=q_off)
                bk = dflash.rope(bk, offset=q_off)
            att = mx.fast.scaled_dot_product_attention(
                qq,
                mx.concatenate([ck, bk], axis=2),
                mx.concatenate([cv, bv], axis=2),
                scale=attn.scale,
                mask=full_mask,
            ).transpose(0, 2, 1, 3).reshape(1, B_blk, -1)
            att = attn.o_proj(att)
            att = df_kernels.conv_finish(df_l.attention_conv, att, kern_a)
            dh = res + att

            res = dh
            m_n = df_l.post_attention_layernorm(dh)
            m_p, kern_m = df_kernels.conv_prepare(df_l.mlp_conv, m_n)
            m_o = df_l.mlp(m_p)
            m_o = df_kernels.conv_finish(df_l.mlp_conv, m_o, kern_m)
            dh = res + m_o
            l_outs.append(dh)
        dn = dflash.norm(dh[:, 1:, :])
        dl = dflash._logits(dn).astype(mx.float32)
        mx.eval(hc, dn, dl, *l_outs)
        return hc, l_outs, dn, np.array(dl[0])

    def run_selector_np(dn_arr, dl_np):
        sel = dflash.candidate_selector
        c_ids_7x16 = np.zeros((7, 16), dtype=np.int32)
        u_7x16 = np.zeros((7, 16), dtype=np.float32)
        s_7x16 = np.zeros((7, 16), dtype=np.float32)
        d_7 = np.zeros((7,), dtype=np.int32)
        ph = np.array(sel.hidden_projection(dn_arr)[0].astype(mx.float32))
        pid = argmax_tok0
        for p in range(7):
            c_ids, c_unary = topk_np(dl_np[p], 16)
            c_ids_7x16[p] = c_ids
            u_7x16[p] = c_unary
            pred_vec = np.array(sel.predecessor_codebook(mx.array([pid], dtype=mx.int32))[0].astype(mx.float32))
            succ_mat = np.array(sel.successor_codebook(mx.array(c_ids, dtype=mx.int32)).astype(mx.float32))
            edges = np.sum(pred_vec[None, :] * ph[p, None, :] * succ_mat, axis=-1)
            tot = c_unary + edges
            s_7x16[p] = tot
            pid = int(c_ids[int(np.argmax(tot))])
            d_7[p] = pid
        return c_ids_7x16, u_7x16, s_7x16, d_7

    h_ctx, df_layer_outs, df_norm_out, df_logits_np = run_dflash_once(dflash_captures_mean)
    _, _, df_norm_mixer, df_logits_mixer_np = run_dflash_once(dflash_captures_mixer)
    _, _, df_norm_attnin, df_logits_attnin_np = run_dflash_once(dflash_captures_attnin)
    cand_ids_7x16, unary_7x16, scores_7x16, draft_7 = run_selector_np(df_norm_out, df_logits_np)
    _, _, _, draft_7_mixer = run_selector_np(df_norm_mixer, df_logits_mixer_np)
    _, _, _, draft_7_attnin = run_selector_np(df_norm_attnin, df_logits_attnin_np)
    print(
        f"  DFlash2 feature comparison on smoke_math (expected suffix '91<|im_end|>'):\n"
        f"    stream_mean drafts : {draft_7.tolist()} -> {tok.decode(draft_7.tolist(), skip_special_tokens=False)!r}\n"
        f"    hc_mixer drafts    : {draft_7_mixer.tolist()} -> {tok.decode(draft_7_mixer.tolist(), skip_special_tokens=False)!r}\n"
        f"    attn_in drafts     : {draft_7_attnin.tolist()} -> {tok.decode(draft_7_attnin.tolist(), skip_special_tokens=False)!r}",
        flush=True,
    )

    writer.add("c1_dflash2_h_ctx", h_ctx[0])
    for l_idx, l_out in enumerate(df_layer_outs):
        writer.add(f"c1_dflash2_L{l_idx}_out", l_out[0])
    writer.add("c1_dflash2_norm_out", df_norm_out[0])

    writer.add("c1_dflash2_top16_cand_ids", cand_ids_7x16, "int32")
    writer.add("c1_dflash2_top16_unary_logits", unary_7x16, "float32")
    writer.add("c1_dflash2_selector_scores", scores_7x16, "float32")
    writer.add("c1_dflash2_draft_ids", draft_7, "int32")

    # 1st Decode step on target model (input = next_tok_arr = [[argmax_tok0]])
    dec_out = lm(next_tok_arr, cache=cache, return_hidden=True)
    dec_H39 = dec_out.hidden_states[0]  # [1, 1, 8192]
    dec_mixed = qmodel.hyper_connection_mixer(dec_H39)
    dec_logits = dec_out.logits[0, 0].astype(mx.float32)
    mx.eval(dec_H39, dec_mixed, dec_logits)
    writer.add("c1_decode1_L39_H_out", dec_H39[0, 0])
    writer.add("c1_decode1_final_mixer_out", dec_mixed[0, 0])
    dec_top16_ids, dec_top16_vals = topk_np(np.array(dec_logits), 16)
    argmax_tok1 = int(dec_top16_ids[0])
    writer.add("c1_decode1_top16_ids", dec_top16_ids, "int32")
    writer.add("c1_decode1_top16_logits", dec_top16_vals, "float32")

    meta["cases"]["case1_smoke_math"] = {
        "user_prompt": user_prompt,
        "rendered_chatml": rendered,
        "prompt_len": T,
        "prompt_token_ids": prompt_ids,
        "L0_gdn_state_stats": {
            "shape": list(gdn_state_np.shape),
            "sum": float(np.sum(gdn_state_np, dtype=np.float64)),
            "l2_norm": float(np.linalg.norm(gdn_state_np.astype(np.float64))),
            "min": float(np.min(gdn_state_np)),
            "max": float(np.max(gdn_state_np)),
        },
        "prefill_argmax_id": argmax_tok0,
        "prefill_argmax_piece": tok.decode([argmax_tok0], skip_special_tokens=False),
        "decode1_argmax_id": argmax_tok1,
        "decode1_argmax_piece": tok.decode([argmax_tok1], skip_special_tokens=False),
        "mtp_argmax_id": mtp_argmax,
        "mtp_argmax_piece": tok.decode([mtp_argmax], skip_special_tokens=False),
        "dflash2_draft_ids": draft_7.tolist(),
        "dflash2_draft_text": tok.decode(draft_7.tolist(), skip_special_tokens=False),
    }
    print(
        f"  Case 1 OK: prefill_argmax={argmax_tok0} ({meta['cases']['case1_smoke_math']['prefill_argmax_piece']!r}), "
        f"decode1_argmax={argmax_tok1} ({meta['cases']['case1_smoke_math']['decode1_argmax_piece']!r}), "
        f"mtp_argmax={mtp_argmax} ({meta['cases']['case1_smoke_math']['mtp_argmax_piece']!r}), "
        f"dflash2_drafts={draft_7.tolist()} ({meta['cases']['case1_smoke_math']['dflash2_draft_text']!r})",
        flush=True,
    )

    # =========================================================================
    # CASE 2: 2,304-token prefix (> 2,051 so QSA top-512 block indexer activates!)
    # =========================================================================
    print("== Running Case 2: 2,304-token long prefix (QSA top-512 block indexer active) ==", flush=True)
    docs = json.loads((GOLDEN_DIR / "qwen4_bench_docs.json").read_text())["docs"]
    doc_7500 = docs["7500@0"]
    c2_ids = tok.encode(doc_7500, add_special_tokens=False).ids[:2304]
    assert len(c2_ids) == 2304
    writer.add("c2_token_ids", np.array(c2_ids, dtype=np.int32), "int32")

    c2_inputs = mx.array([c2_ids], dtype=mx.int32)
    c2_cache = lm.make_cache()
    # Prefill first 2303 tokens in chunks of 512, then trace token 2304 (pos = 2303, S=1 decode/verify style OR full prefill)
    # Wait: look at Qwen4ExpQSAIndexer.select_from_projected:
    # For seq_len == 1, max_complete_blocks = 2304 // 4 = 576 > 512 (block_topk), so select_from_projected DOES run and returns top-512 blocks!
    # Let's prefill 2302 tokens first, then feed the last 2 tokens (S=2, pos 2302..2303) so BOTH indexer selection AND indexed QSA sparse kernel engage!
    for start in range(0, 2302, 512):
        end = min(start + 512, 2302)
        _ = lm(c2_inputs[:, start:end], cache=c2_cache)
        mx.eval([c.state for c in c2_cache])

    tail_in = c2_inputs[:, 2302:2304]  # S=2, positions 2302 and 2303 (query_end=2304 -> 576 complete blocks > 512!)
    H2 = mx.tile(qmodel.embed_tokens(tail_in), (1, 1, qmodel.args.hc_count))
    fa_mask2 = _create_qwen3_5_attention_mask(H2, c2_cache[qmodel.fa_idx])
    ssm_mask2 = _create_qwen3_5_ssm_mask(H2, c2_cache[qmodel.ssm_idx])

    for index in qmodel._ple_layer_ids:
        qmodel.layers[index]["ple"].ple_embedding.schedule_host_inputs(tail_in, c2_cache[index])

    for idx, layer in enumerate(qmodel.layers):
        lcache = c2_cache[idx]
        lmask = ssm_mask2 if layer.is_linear else fa_mask2
        if idx == 3:
            mixed_a, hyper_in_a, inj_a = layer.attn_hyper_connection(H2)
            attn = layer.self_attn
            indexer = attn.indexer
            # Run actual QSA self_attn (updates lcache to 2304 keys = 576 complete blocks)
            attn_out2 = attn(mixed_a, mask=lmask, cache=lcache, position_ids=None)
            writer.add("c2_L3_self_attn_out_last", attn_out2[0, -1])

            # Extract exact QSA block scores & top-512 selected block IDs for last query (pos=2303)
            qk_last = indexer.index_qk_proj(mixed_a[:, -1:, :]).reshape(
                1, 1, indexer.n_heads + indexer.kv_heads, indexer.head_dim
            )
            q_idx = indexer.q_layernorm(qk_last[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
            pos_last = indexer._default_position_ids(1, 2303, 1)
            q_idx = indexer._apply_rope(q_idx, pos_last)  # [1, 4, 1, 128]
            pooled_keys = lcache.pooled_indexer_keys(
                indexer.compress_ratio,
                indexer.k_layernorm,
                indexer._apply_rope,
                cache_tag=indexer,
            )  # [1, 576, 128]
            raw_scores = q_idx.astype(mx.float32) @ mx.expand_dims(pooled_keys, axis=1).astype(mx.float32).transpose(0, 1, 3, 2)
            blk_scores = mx.sum(mx.maximum(raw_scores, 0), axis=1)[0, 0] / math.sqrt(indexer.head_dim)  # [576]
            mx.eval(blk_scores)
            blk_scores_np = np.array(blk_scores, dtype=np.float32)
            assert blk_scores_np.shape == (576,), f"Expected 576 blocks, got {blk_scores_np.shape}"
            top512_unsorted = np.argpartition(blk_scores_np, -indexer.block_topk)[-indexer.block_topk:]
            sel_blocks_last = np.sort(top512_unsorted.astype(np.int32))
            writer.add("c2_L3_qsa_block_scores_last", blk_scores_np, "float32")
            writer.add("c2_L3_qsa_selected_blocks_last", sel_blocks_last, "int32")

            H2 = hyper_in_a + (attn_out2[..., None, :] * inj_a[..., None]).reshape(hyper_in_a.shape)
            mixed_m, hyper_in_m, inj_m = layer.mlp_hyper_connection(H2)
            mlp_out2 = layer.mlp(mixed_m)
            H2 = hyper_in_m + (mlp_out2[..., None, :] * inj_m[..., None]).reshape(hyper_in_m.shape)
        else:
            H2 = layer(H2, tail_in, mask=lmask, cache=lcache, position_ids=None)

    c2_mixed = qmodel.hyper_connection_mixer(H2)
    writer.add("c2_final_mixer_out_last", c2_mixed[0, -1])
    c2_logits = lm.lm_head(c2_mixed[:, -1:, :])[0, 0].astype(mx.float32)
    mx.eval(c2_logits)
    c2_top16_ids, c2_top16_vals = topk_np(np.array(c2_logits), 16)
    c2_argmax = int(c2_top16_ids[0])
    writer.add("c2_top16_ids", c2_top16_ids, "int32")
    writer.add("c2_top16_logits", c2_top16_vals, "float32")

    meta["cases"]["case2_long_qsa_2304"] = {
        "seq_len": 2304,
        "last_query_pos": 2303,
        "complete_blocks_count": 2304 // 4,
        "selected_blocks_count": int(len(sel_blocks_last)),
        "selected_blocks_first16": sel_blocks_last[:16].tolist(),
        "selected_blocks_last16": sel_blocks_last[-16:].tolist(),
        "argmax_id": c2_argmax,
        "argmax_piece": tok.decode([c2_argmax], skip_special_tokens=False),
    }
    print(
        f"  Case 2 OK: L=2304, selected {len(sel_blocks_last)}/576 QSA blocks, "
        f"argmax={c2_argmax} ({meta['cases']['case2_long_qsa_2304']['argmax_piece']!r})",
        flush=True,
    )

    writer.close()
    meta["binary_file"] = "layer_trace_4bit.bin"
    meta["binary_total_bytes"] = writer.offset
    meta["tensors"] = writer.entries
    (GOLDEN_DIR / "layer_trace_4bit.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"== Saved layer_trace_4bit.bin ({writer.offset / (1024*1024):.2f} MiB, {len(writer.entries)} tensors) & layer_trace_4bit.json in {time.time() - t0:.1f}s ==", flush=True)


if __name__ == "__main__":
    main()
