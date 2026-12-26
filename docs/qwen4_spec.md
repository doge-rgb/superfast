# Qwen4-35B-A3B & DFlash2 Bit-Exact Operator Specification

This document defines the exact tensor formats, bit-packing layouts, and mathematical equations for running **`Qwen4-35B-A3B` Uncensored** (both **MLX 4/8-bit Affine** `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit` and **Full BF16** `OpenUncensored/Qwen4-35B-A3B-Uncensored`), its embedded **Lightning MTP** head, and the **DFlash2** block-diffusion drafter (`quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent` / `incoai/Qwen4-35B-A3B-DFlash2`) in `superfast`.

All formulas and bit layouts below have been empirically cross-checked against `oMLX 0.8.9` (`mlx_vlm.models.qwen4_exp` and `omlx.speculative.dflash`) on Apple M3 Ultra.

---

## 1. Global Model Constants

| Parameter | `Qwen4-35B-A3B` Value | `DFlash2` Drafter Value |
|---|---|---|
| `model_type` | `qwen4_moe` (`qwen4_moe_text`) | `qwen3` (`DFlash2DraftModel`) |
| `vocab_size` | `248,320` (`248,044` BPE + `276` specials) | `248,320` (reuses target `embed_tokens` & `lm_head`) |
| `tie_word_embeddings` | `false` (separate `embed_tokens` and `lm_head`) | `false` (`has_embed_tokens: false`) |
| `hidden_size` ($H$) | `2,048` | `2,048` |
| `num_hidden_layers` | `40` (`0..39`) + `1` MTP (`mtp.layers.0`) | `5` (`0..4`) |
| `hc_count` ($S_{\text{hc}}$) | `4` (4 residual streams $\implies H_{\text{hc}} = 8,192$) | N/A (standard 1-stream residual) |
| `hc_lowrank` | `256` | N/A |
| `layer_types` | `[linear, linear, linear, full] * 10` (30 GDN, 10 QSA) | `["sliding_attention"] * 5` (`window = 2,048`) |
| `rms_norm_eps` ($\epsilon$) | `1e-6` | `1e-6` |
| `num_attention_heads` ($N_q$) | `16` (`head_dim = 256`, $N_q \cdot D = 4,096$) | `16` (`head_dim = 128`, $N_q \cdot D = 2,048$) |
| `num_key_value_heads` ($N_{kv}$) | `2` (GQA `8:1`, $N_{kv} \cdot D = 512$) | `2` (GQA `8:1`, $N_{kv} \cdot D = 256$) |
| `rope_theta` | `10,000,000.0` | `10,000,000.0` |
| `partial_rotary_factor` | `0.25` (rotates dims `0..63` of `256`) | `1.0` (rotates all `0..127` dims) |
| `mrope_section` | `[11, 11, 10]` (32 pairs = 64 dims, NeoX half-split) | Standard 1D NeoX half-split (`dims = 128`) |
| `linear_num_key_heads` ($H_k$) | `16` (`linear_key_head_dim` $D_k = 128 \implies 2,048$) | N/A |
| `linear_num_value_heads` ($H_v$) | `32` (`linear_value_head_dim` $D_v = 128 \implies 4,096$) | N/A |
| `linear_conv_kernel_dim` | `4` (`conv_dim = 2*2048 + 4096 = 8,192`) | N/A |
| `num_experts` / `top_k` | `256` experts, `top_k = 8`, `moe_intermediate_size = 512` | Dense SwiGLU (`intermediate_size = 6,144`) |
| `shared_expert_intermediate_size` | `512` (with scalar sigmoid `shared_expert_gate`) | N/A |
| `ple_layer_ids` | `[2]` (1-indexed $\implies$ **0-indexed `layers.1`**) | N/A |
| `indexer_*` (QSA) | `n_heads=4, kv_heads=1, head_dim=128, budget=2048, ratio=4` | N/A |
| Special Token IDs | `248044` `<\|endoftext\|>` (EOS/PAD), `248045` `<\|im_start\|>`, `248046` `<\|im_end\|>` (EOS), `248068` `<think>`, `248069` `</think>` | `248077` `<\|MASK\|>`, `block_size = 8`, `target_layer_ids = [19, 23, 27, 31, 35]` |

---

## 2. Weight Storage & Bit-Exact Quantization Formats

### 2.1 BF16 Format (`OpenUncensored/Qwen4-35B-A3B-Uncensored`)
- IEEE-754 `bfloat16` (`uint16_t`: 1 sign bit, 8 exponent bits, 7 mantissa bits; `float32_val = bit_cast<float>(uint32_t(bf16_bits) << 16)`).
- Linear weights have row-major shape `[N_out, K_in]`, computing $y = x W^\top$ where $x \in \mathbb{R}^{M \times K_{\text{in}}}, y \in \mathbb{R}^{M \times N_{\text{out}}}$.
- Routed experts are stored fused per layer (`0..39` and `mtp.layers.0`):
  - `...mlp.experts.gate_up_proj`: `BF16 [256, 1024, 2048]` (`[:, 0:512, :]` is `gate_proj`, `[:, 512:1024, :]` is `up_proj`).
  - `...mlp.experts.down_proj`: `BF16 [256, 2048, 512]`.
- Conv1d weights (`linear_attn.conv1d.weight` and `layers.1.ple.conv1d.weight`): stored in PyTorch layout `BF16 [8192, 1, 4]` (4 taps `[w_0, w_1, w_2, w_3]` contiguous in memory per channel).
- Root prefix: `model.language_model.layers.{L}.*`, `model.language_model.embed_tokens.weight`, `model.language_model.hyper_connection_mixer.*`, `lm_head.weight`, `mtp.*`.

### 2.2 MLX Affine 4-bit & 8-bit Format (`nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit`)
Every quantized linear/embedding/expert tensor `<path>` is stored as a triplet of contiguous row-major tensors in `.safetensors`:
1. `<path>.weight`: `U32 [..., N_out, K_in * bits / 32]` (little-endian `uint32_t`)
2. `<path>.scales`: `BF16 [..., N_out, K_in / group_size]`
3. `<path>.biases`: `BF16 [..., N_out, K_in / group_size]`

#### Exact `uint32_t` Bit-Packing Order (LSB-First)
- **4-bit (`bits = 4`, 8 codes per `uint32_t`)**:
  For row $n$ and input column $k \in [0, K_{\text{in}})$:
  $$\text{word} = \text{weight}[n, \lfloor k / 8 \rfloor], \qquad q_{n,k} = (\text{word} \gg (4 \cdot (k \bmod 8))) \ \& \ \text{0xF} \in \{0, \dots, 15\}$$
  *(Verified: `word = 0x76543210` unpacks in column order $k=0..7$ to `[0, 1, 2, 3, 4, 5, 6, 7]`.)*
- **8-bit (`bits = 8`, 4 codes per `uint32_t`)**:
  For row $n$ and input column $k \in [0, K_{\text{in}})$:
  $$\text{word} = \text{weight}[n, \lfloor k / 4 \rfloor], \qquad q_{n,k} = (\text{word} \gg (8 \cdot (k \bmod 4))) \ \& \ \text{0xFF} \in \{0, \dots, 255\}$$
  *(Verified: `word = 0x04030201` unpacks in column order $k=0..3$ to `[1, 2, 3, 4]`.)*

#### Exact Affine Dequantization Equation
For group size $G \in \{32, 64, 128\}$ and group index $g = \lfloor k / G \rfloor$:
$$W_{n, k} = \text{float}(q_{n, k}) \cdot \text{float}(\text{scales}[n, g]) + \text{float}(\text{biases}[n, g])$$
Note the **plus (`+`)** sign on `biases` (representing the minimum value $w_{\min}$ of the quantized group, corresponding to $q = 0$). Thus the dot product over a single group $g$ of width $G$ simplifies algebraically for fast SIMD/Metal kernels to:
$$\sum_{j=0}^{G-1} x_{gG+j} W_{n, gG+j} = \text{scales}[n, g] \sum_{j=0}^{G-1} x_{gG+j} \, q_{n, gG+j} + \text{biases}[n, g] \sum_{j=0}^{G-1} x_{gG+j}$$

#### Exact Per-Tensor Quantization Map in `nokeepai/Qwen4-35B-A3B-Unbound-MLX-4bit`
- **Root prefix**: `language_model.model.layers.{L}.*`, `language_model.model.embed_tokens.*`, `language_model.model.hyper_connection_mixer.*`, `language_model.lm_head.*`, `mtp.*`.
- **Routed experts** are pre-split into 3 tensors (`switch_mlp`):
  - `...mlp.switch_mlp.gate_proj.{weight,scales,biases}`: logical `[256, 512, 2048]` $\implies$ `weight: U32 [256, 512, 256]`, `scales/biases: BF16 [256, 512, 32]` (`4-bit, G=64`).
  - `...mlp.switch_mlp.up_proj.{weight,scales,biases}`: logical `[256, 512, 2048]` $\implies$ `weight: U32 [256, 512, 256]`, `scales/biases: BF16 [256, 512, 32]` (`4-bit, G=64`).
  - `...mlp.switch_mlp.down_proj.{weight,scales,biases}`: logical `[256, 2048, 512]` $\implies$ `weight: U32 [256, 2048, 64]`, `scales/biases: BF16 [256, 2048, 8]` (`4-bit, G=64`).
- **Bitwidth & Group-Size Assignment** (strictly `{4, 8}`-bit only — zero 5-bit or 6-bit tensors!):
  - **Default (`bits=4, group_size=64`)**: `embed_tokens`, `lm_head`, all 40-layer `linear_attn` projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), all 10-layer `self_attn` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `indexer.index_qk_proj`), all 40-layer `attn_hyper_connection` & `mlp_hyper_connection` & `hyper_connection_mixer` projections, `shared_expert.{gate_proj,up_proj,down_proj}`, `switch_mlp.{gate_proj,up_proj,down_proj}`, `layers.1.ple.{key_proj,value_proj}`, all 128 PLE shards `layers.1.ple.ple_embedding.ngram_embedding.shards.{0..127}` (`weight: U32 [1250028, 16]`, `scales/biases: BF16 [1250028, 2]`), and `mtp.layers.0.mlp.switch_mlp.*`.
  - **8-bit, `group_size=64` (`96` tensors)**:
    - All 40 layers' routers & shared gates: `language_model.model.layers.{0..39}.mlp.gate` and `...mlp.shared_expert_gate` (`80` tensors).
    - `mtp` dense projections (`16` tensors): `mtp.fc_embedding`, `mtp.fc_hidden`, `mtp.hyper_connection_mixer.{input_mix_weight_down,input_mix_weight_up}`, `mtp.layers.0.{attn,mlp}_hyper_connection.{input_mix_weight_down,input_mix_weight_up,block_inject_weight}`, `mtp.layers.0.self_attn.{q_proj,k_proj,v_proj,o_proj}`, `mtp.layers.0.self_attn.indexer.index_qk_proj`, `mtp.layers.0.mlp.shared_expert_gate`.
  - **8-bit, `group_size=128` (`3` tensors)**:
    - `mtp.layers.0.mlp.shared_expert.{gate_proj,up_proj,down_proj}`.
  - **Unquantized BF16 / I64 tensors**:
    - All RMSNorm weights (`hc_norm`, `q_norm`, `k_norm`, `q_layernorm`, `k_layernorm`, `linear_attn.norm`, `norm_key`, `norm_query`, `norm_conv`, `pre_fc_norm_*`).
    - All `conv1d.weight` (`BF16 [8192, 4, 1]` in MLX safetensors vs `BF16 [8192, 1, 4]` in HF BF16 safetensors — identical memory layout of `8192 * 4` BF16 elements!), `linear_attn.A_log [32]`, `linear_attn.dt_bias [32]`.
    - `mtp.layers.0.mlp.gate.weight` (`BF16 [256, 2048]`).
    - PLE integer metadata (`I64`): `layer_multipliers [3]`, `ngram_heads_offsets [16]`, `ngram_heads_vocab_sizes [16]`.
    - `vision_tower.*` (skip completely for text-only inference).

---

## 3. RMSNorm Variants (CRITICAL GOTCHA)

Qwen4 uses **two distinct RMSNorm parameterizations**. Mixing them up corrupts activations immediately:

### 3.1 Zero-Centered `Qwen4ExpRMSNorm` (`1.0 + weight`)
Used by: **ALL** `hc_norm`, `self_attn.q_norm`, `self_attn.k_norm`, `indexer.q_layernorm`, `indexer.k_layernorm`, `ple.norm_key`, `ple.norm_query`, `ple.norm_conv`, `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden`.
- Optional `group_size`:
  - `group_size = 2048` for all `8192`-wide norms EXCEPT `mtp.pre_fc_norm_hidden`! Specifically: `hc_norm [8192]`, `ple.norm_key [8192]`, `ple.norm_query [8192]`, and `ple.norm_conv [8192]` normalize **each of the 4 streams of width `2048` independently**.
  - **Subtle MTP exception**: `mtp.pre_fc_norm_hidden.weight [8192]` is constructed with `group_size = None`, so its RMS denominator averages across all `8192` elements at once!
  - `group_size = None` (full last dimension) for `q_norm [256]`, `k_norm [256]`, `q_layernorm [128]`, `k_layernorm [128]`, `mtp.pre_fc_norm_embedding [2048]`.
- Exact FP32 equation for segment $x_s \in \mathbb{R}^{D_g}$ and corresponding weight slice $w_s \in \mathbb{R}^{D_g}$:
  $$\text{rms} = \frac{1}{\sqrt{\frac{1}{D_g}\sum_{i=0}^{D_g-1} (\text{float}(x_{s,i}))^2 + 10^{-6}}}, \qquad y_{s,i} = \text{bf16}\!\left(\text{float}(x_{s,i}) \cdot \text{rms} \cdot (1.0 + \text{float}(w_{s,i}))\right)$$

### 3.2 Standard One-Centered RMSNorm (`weight`)
Used by:
1. **`linear_attn.norm` (`Qwen4ExpRMSNormGated`, `weight: BF16 [128]`)** on each of the 32 value heads $y_h, z_h \in \mathbb{R}^{128}$:
   $$\hat{y}_{h,i} = \text{float}(y_{h,i}) \cdot \frac{1}{\sqrt{\frac{1}{128}\sum_{j=0}^{127} (\text{float}(y_{h,j}))^2 + 10^{-6}}} \cdot \text{float}(w_i), \qquad \text{out}_{h,i} = \text{bf16}\!\left(\hat{y}_{h,i} \cdot \sigma(\text{float}(z_{h,i}))\right)$$
   where $\sigma(u) = \frac{1}{1 + e^{-u}}$ (`output_gate_type = "sigmoid"`).
2. **All DFlash2 RMSNorms** (`hidden_norm [2048]`, `input_layernorm [2048]`, `post_attention_layernorm [2048]`, `self_attn.q_norm [128]`, `self_attn.k_norm [128]`, final `norm [2048]`): standard `x * rsqrt(mean(x^2) + 1e-6) * weight`.

---

## 4. 4-Stream Gated Hyper-Connections (`Qwen4ExpGatedResidual`)

1. **Input Tiling**: Given token IDs `inputs` $[B, T]$, look up `e = embed_tokens(inputs)` $[B, T, 2048]$ and tile 4 times along the feature dimension:
   $$H^{(0)} = [e, e, e, e] \in \mathbb{R}^{B \times T \times 8192}$$
2. **Pre-Branch Mix & Injection Gate** (`attn_hyper_connection` and `mlp_hyper_connection` on every layer):
   - $U = \text{hc\_norm}(H)$ (`group_size = 2048`, 0-centered `1 + w`) $\in \mathbb{R}^{B \times T \times 8192}$
   - $m = \text{silu}\!\left(\frac{1}{4} (U W_{\text{down}}^\top)\right) \in \mathbb{R}^{B \times T \times 256}$, where $\text{silu}(v) = \frac{v}{1 + e^{-v}}$ (`W_down: [256, 8192]`)
   - $g_{\text{up}} = \sigma(m W_{\text{up}}^\top) \in \mathbb{R}^{B \times T \times 8192}$ (`W_up: [8192, 256]`), reshaped to $[B, T, 4, 2048]$
   - Reshape $U$ to $[B, T, 4, 2048]$ and average across the 4 streams:
     $$x_{\text{mixed}} = \frac{1}{4} \sum_{s=0}^{3} g_{\text{up}}[s] \odot U[s] \in \mathbb{R}^{B \times T \times 2048}$$
   - Injection scalar per stream (`W_inj: [4, 8192]`):
     $$\alpha = 2.0 \cdot \sigma\!\left(\frac{1}{4}(U W_{\text{inj}}^\top)\right) \in \mathbb{R}^{B \times T \times 4}$$
3. **Post-Branch Residual Update**: Given sublayer output $b = \text{Branch}(x_{\text{mixed}}) \in \mathbb{R}^{B \times T \times 2048}$:
   $$H'[s] = H[s] + \alpha_s \cdot b \quad \text{for } s \in \{0, 1, 2, 3\}$$
4. **Final Readout Mixer (`hyper_connection_mixer`)**: Same $U, m, g_{\text{up}}, x_{\text{mixed}}$ computation (no $W_{\text{inj}}$), mapping $H^{(40)} \in \mathbb{R}^{B \times T \times 8192} \to h_{\text{final}} \in \mathbb{R}^{B \times T \times 2048}$, then $\text{logits} = h_{\text{final}} W_{\text{lm\_head}}^\top \in \mathbb{R}^{B \times T \times 248320}$.

---

## 5. Layer 1 Per-Layer N-Gram Embedding (`layers.1.ple`)

Executed **only at 0-indexed `layer_idx = 1`** (`ple_layer_ids = [2]` 1-indexed), **before** `layers.1.attn_hyper_connection`:

1. **Token History & EOS Segment Reset**:
   - Maintains a 2-token history (`context_len = ngram_size - 1 = 2`), initialized to `eos_token_id = 248044`.
   - For token sequence $t_0, t_1, \dots$, define shifted history tokens $\tilde{t}_{p, s}$ for shift $s \in \{0, 1, 2\}$:
     - $\tilde{t}_{p, 0} = t_p$.
     - If any token in $\{t_{p-s}, \dots, t_{p-1}\}$ equals `248044` (or $p - s < \text{start}$), then $\tilde{t}_{p, s} = 248044$; otherwise $\tilde{t}_{p, s} = t_{p-s}$.
2. **Exact Int64 Hash & 128-Shard Gather**:
   - Multipliers (`I64 [3]`): $M_0 = 23703573157769,\; M_1 = 20109073645365,\; M_2 = 8052911324071$.
     *(Note: $\max(t) \cdot M_i < 2^{63}-1$, so 64-bit multiplication is strictly non-negative; signed `int64_t` and `uint64_t` `%` are identical.)*
   - 2-gram hash: $h_2 = (\tilde{t}_{p,0} \cdot M_0) \oplus (\tilde{t}_{p,1} \cdot M_1)$ for heads $j \in \{0..7\}$.
   - 3-gram hash: $h_3 = h_2 \oplus (\tilde{t}_{p,2} \cdot M_2)$ for heads $j \in \{8..15\}$.
   - Global row index for head $j \in \{0..15\}$:
     $$r_j = ((j < 8 \ ? \ h_2 : h_3) \bmod \text{vocab\_sizes}[j]) + \text{offsets}[j]$$
     where:
     - `vocab_sizes` = `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]`
     - `offsets` = `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]`
   - Each of the 128 shards `shard_{0..127}` has `1,250,028` rows of width `128`:
     $$\text{shard\_id} = \lfloor r_j / 1250028 \rfloor, \qquad \text{local\_row} = r_j \bmod 1250028$$
   - Gather all 16 slices of width `128` (dequantizing if 4-bit affine) and concatenate into $e_{\text{ple}} \in \mathbb{R}^{B \times T \times 2048}$.
3. **Stream Gating & Dilated Causal Conv1d**:
   - $K = \text{norm\_key}(e_{\text{ple}} W_{\text{key}}^\top) \in \mathbb{R}^{B \times T \times 4 \times 2048}$ (`key_proj: [8192, 2048]`, `norm_key`: 0-centered, `group_size=2048`)
   - $V = e_{\text{ple}} W_{\text{val}}^\top \in \mathbb{R}^{B \times T \times 2048}$ (`value_proj: [2048, 2048]`)
   - $Q = \text{norm\_query}(H) \in \mathbb{R}^{B \times T \times 4 \times 2048}$ (`norm_query`: 0-centered, `group_size=2048`)
   - Per-stream dot-product gate ($s \in \{0..3\}$):
     $$g_s = \frac{1}{\sqrt{2048}} \sum_{d=0}^{2047} K_{s,d} Q_{s,d}, \qquad \tilde{g}_s = \text{sign}(g_s) \cdot \sqrt{\max(|g_s|, 10^{-6})}, \qquad G_s = \sigma(\tilde{g}_s) \cdot V \in \mathbb{R}^{2048}$$
   - Flatten $G \in \mathbb{R}^{B \times T \times 8192}$ and normalize $C_{\text{in}} = \text{norm\_conv}(G)$ (0-centered, `group_size=2048`).
   - **Dilated Depthwise Causal Conv1d** (`kernel_size = 4, dilation = 3, groups = 8192`):
     - State ring buffer holds the **last `9` positions** (`(4 - 1) * 3 = 9`), zero-initialized at sequence start.
     - For channel $c \in [0, 8192)$ with 4 taps $w_{c,0}, w_{c,1}, w_{c,2}, w_{c,3}$:
       $$\text{conv}_{t, c} = \text{silu}\!\left(w_{c,0} C_{\text{in}}[t - 9, c] + w_{c,1} C_{\text{in}}[t - 6, c] + w_{c,2} C_{\text{in}}[t - 3, c] + w_{c,3} C_{\text{in}}[t, c]\right)$$
   - Residual update:
     $$H \leftarrow H + G + \text{conv}$$

---

## 6. Linear Attention Layers (`layers.{L}.linear_attn` — GatedDeltaNet)

Present on 30 layers: all $L \in \{0..39\}$ where $(L + 1) \bmod 4 \neq 0$. Input is $x = x_{\text{mixed}} \in \mathbb{R}^{B \times T \times 2048}$:

1. **Input Projections**:
   - `qkv = x @ in_proj_qkv.T` (`[8192, 2048]`) $\in \mathbb{R}^{B \times T \times 8192}$
   - `z = (x @ in_proj_z.T).reshape(B, T, 32, 128)` (`[4096, 2048]`)
   - `b = x @ in_proj_b.T` (`[32, 2048]`), `a = x @ in_proj_a.T` (`[32, 2048]`)
2. **Causal Depthwise Short Conv1d (`kernel_size = 4, dilation = 1, groups = 8192`)**:
   - State holds last **3** tokens of `qkv`, zero-initialized:
     $$\text{conv\_out}_{t, c} = \text{silu}\!\left(\sum_{m=0}^{3} w_{c, m} \, \text{qkv}_{t - (3 - m), c}\right)$$
   - Split `conv_out` (`8192`) into:
     - $q_{\text{raw}} \in [0..2048) \to [B, T, 16, 128]$
     - $k_{\text{raw}} \in [2048..4096) \to [B, T, 16, 128]$
     - $v \in [4096..8192) \to [B, T, 32, 128]$
3. **L2 Normalization & Head Repeat**:
   - For each 128-dim head vector:
     $$q = \frac{1}{\sqrt{128}} \cdot \frac{q_{\text{raw}}}{\sqrt{\sum_{i=0}^{127} q_{\text{raw}, i}^2 + 10^{-6}}}, \qquad k = \frac{k_{\text{raw}}}{\sqrt{\sum_{i=0}^{127} k_{\text{raw}, i}^2 + 10^{-6}}}$$
   - Repeat each key/query head $h_k \in \{0..15\}$ twice to match value heads $h_v \in \{0..31\}$: $h_k = \lfloor h_v / 2 \rfloor$.
4. **Gates (`FP32`)**:
   $$g_{t, h_v} = \exp\!\left(-\exp(\text{float}(A\_\text{log}[h_v])) \cdot \log(1 + \exp(\text{float}(a_{t, h_v}) + \text{float}(\text{dt\_bias}[h_v])))\right), \qquad \beta_{t, h_v} = \sigma(\text{float}(b_{t, h_v}))$$
5. **Recurrent State Update (`FP32` State $S \in \mathbb{R}^{B \times 32 \times 128(D_v) \times 128(D_k)}$, zero-initialized)**:
   For each step $t = 0 \dots T-1$, value head $h_v \in \{0..31\}$, row $d_v \in \{0..127\}$:
   $$S[d_v, :] \leftarrow g_{t, h_v} \cdot S[d_v, :]$$
   $$\text{kv\_mem}_{d_v} = \sum_{d_k=0}^{127} S[d_v, d_k] \, k_{t, h_k, d_k}, \qquad \delta_{d_v} = (v_{t, h_v, d_v} - \text{kv\_mem}_{d_v}) \cdot \beta_{t, h_v}$$
   $$S[d_v, d_k] \leftarrow S[d_v, d_k] + \delta_{d_v} \, k_{t, h_k, d_k}, \qquad y_{t, h_v, d_v} = \text{bf16}\!\left(\sum_{d_k=0}^{127} S[d_v, d_k] \, q_{t, h_k, d_k}\right)$$
   *(For prefill $T \ge 64$, the mathematically equivalent chunk-$C=64$ WY triangular solve $T_{\text{inv}} = (I + (\beta \odot \text{decay\_ratio} \odot (K K^\top))_{\text{strict\_tril}})^{-1}$ converts $O(T)$ serial steps into batched $64 \times 64$ / $64 \times 128$ matrix multiplications.)*
6. **Gated RMSNorm & Output Projection**:
   - $\text{out} = \text{Qwen4ExpRMSNormGated}(y, z)$ (Section 3.2, 1-centered `norm.weight [128]` + `sigmoid(z)`), reshaped to $[B, T, 4096]$.
   - Return $\text{out} \, W_{\text{out}}^\top \in \mathbb{R}^{B \times T \times 2048}$ (`out_proj: [2048, 4096]`).

---

## 7. Full / Qwen Sparse Attention (QSA) Layers (`layers.{L}.self_attn`)

Present on 10 layers: $L \in \{3, 7, 11, 15, 19, 23, 27, 31, 35, 39\}$. Input is $x = x_{\text{mixed}} \in \mathbb{R}^{B \times T \times 2048}$:

1. **Q + Gate, K, V Projections & Per-Head Norms**:
   - `q_gate = (x @ q_proj.T).reshape(B, T, 16, 512)` (`q_proj: [8192, 2048]`):
     - `q = q_gate[..., 0:256]` $\in \mathbb{R}^{B \times T \times 16 \times 256}$
     - `gate = q_gate[..., 256:512].reshape(B, T, 4096)`
   - `k = (x @ k_proj.T).reshape(B, T, 2, 256)` (`k_proj: [512, 2048]`)
   - `v = (x @ v_proj.T).reshape(B, T, 2, 256)` (`v_proj: [512, 2048]`)
   - Apply **0-centered** `q_norm [256]` to `q` and `k_norm [256]` to `k`.

2. **Exact Partial MRoPE (`rotary_dim = 64` of `256`, NeoX Half-Split Pairing)**:
   - Frequencies ($i \in \{0, \dots, 31\}$):
     $$\omega_i = 10000000.0^{-2i / 64} \quad (\text{FP32})$$
   - **3D Multimodal Axis Selector** (`mrope_section = [11, 11, 10]`, `style = "interleaved"`):
     `axis_sel[0..31] = [0, 1, 2, 0, 1, 2, ..., 0, 1, 2, 0, 1]` (`i % 3` for $i < 30$, `0` for $i=30$, `1` for $i=31$).
     For 1D text, all 3 axes equal scalar token position $p$, so $\theta_i = p \cdot \omega_i$.
   - **Half-Split Rotation on dims `0..63`** (dims `64..255` copied unchanged!):
     For $i \in \{0, \dots, 31\}$, using `cos_i = bf16(cos(theta_i))` and `sin_i = bf16(sin(theta_i))` (or FP32 in fused kernel):
     $$x'_i = \text{bf16}(x_i \cos\theta_i - x_{i+32} \sin\theta_i), \qquad x'_{i+32} = \text{bf16}(x_{i+32} \cos\theta_i + x_i \sin\theta_i)$$
   - Append rotated `k` and `v` to the KV cache (`[B, 2, L_kv, 256]`).

3. **QSA Block Indexer (`self_attn.indexer`)**:
   - `qk_idx = (x @ index_qk_proj.T).reshape(B, T, 5, 128)` (`[640, 2048]`):
     - $q_{\text{idx}} = \text{q\_layernorm}(\text{qk\_idx}[:, :, 0:4, :])$ (0-centered `[128]`), then apply the **exact same 64-dim partial RoPE** above to dims `0..63` of $q_{\text{idx}}$!
     - $k_{\text{raw}} = \text{qk\_idx}[:, :, 4, :] \in \mathbb{R}^{B \times T \times 128}$ is appended unnormalized & unrotated to the cache's `index_keys` buffer $[B, L_{kv}, 128]$.
   - **Short-Context Fast Path**: Let $N_{\text{blk}} = \lfloor L_{kv} / 4 \rfloor$ (`compress_ratio = 4`) and $K_{\text{top}} = 2048 / 4 = 512$ (`block_topk`).
     - Whenever $N_{\text{blk}} \le 512$ ($L_{kv} \le 2051$ tokens), **all tokens fit within the 2048-token budget** — QSA selection is bypassed and attention is **100% standard causal GQA**!
   - **Long-Context Sparse Selection ($N_{\text{blk}} > 512$)**:
     - Each complete 4-token block $m \in [0, N_{\text{blk}})$ (tokens $4m \dots 4m+3$) is summarized once and cached:
       $$\bar{k}_m = \text{RoPE}_{64}\!\left(\text{k\_layernorm}\!\left(\text{bf16}\!\left(\frac{1}{4}\sum_{r=0}^{3} \text{float}(k_{\text{raw}}[4m+r])\right)\right),\; \text{pos} = p_{4m}\right) \in \mathbb{R}^{128}$$
     - For query token at causal end $E = p_q + 1$ ($\text{complete\_blocks}(E) = \lfloor E / 4 \rfloor$):
       - If $\text{complete\_blocks}(E) \le 512$: attend causally to all tokens $[0, E)$.
       - Else: score every complete block $m < \lfloor E / 4 \rfloor$ in **FP32**:
         $$s_m = \frac{1}{\sqrt{128}} \sum_{h=0}^{3} \max\!\left(0.0,\; q_{\text{idx}, h} \cdot \bar{k}_m\right)$$
         Select the **top-512 blocks** $m$ with highest $s_m$ (sorted ascending for coalesced KV reads), and attend over `(all 4 tokens in each of the 512 winning blocks) UNION (incomplete tail tokens [4 * floor(E/4), E))` with scale $\frac{1}{\sqrt{256}} = \frac{1}{16}$.

4. **Output Sigmoid Gate & `o_proj`**:
   - Attention output `attn_out` $[B, T, 16, 256] \to [B, T, 4096]$:
     $$y = (\text{attn\_out} \odot \sigma(\text{gate})) \, W_o^\top \in \mathbb{R}^{B \times T \times 2048}$$

---

## 8. Sparse MoE Block (`layers.{0..39}.mlp` & `mtp.layers.0.mlp`)

Given $x = x_{\text{mixed}} \in \mathbb{R}^{B \times T \times 2048}$:
1. **Router (`top_k = 8` of `256`, softmax-then-topk-renorm)**:
   - $r = \text{float}(x W_{\text{gate}}^\top) \in \mathbb{R}^{256}$ (`mlp.gate: [256, 2048]`)
   - $p_e = \frac{\exp(r_e - \max r)}{\sum_{j=0}^{255} \exp(r_j - \max r)}$
   - Pick top-8 indices $\{e_0, \dots, e_7\}$ with largest $p_e$ and renormalize (`norm_topk_prob = true`):
     $$w_i = \frac{p_{e_i}}{\sum_{j=0}^{7} p_{e_j}}$$
2. **Routed Experts (`512` intermediate width each)**:
   $$y_{\text{routed}} = \sum_{i=0}^{7} w_i \cdot \left(\left(\text{silu}(x W_{\text{gate}, e_i}^\top) \odot (x W_{\text{up}, e_i}^\top)\right) W_{\text{down}, e_i}^\top\right)$$
3. **Gated Shared Expert (`512` intermediate width)**:
   $$y_{\text{shared}} = \sigma(x W_{\text{shared\_gate}}^\top) \cdot \left(\left(\text{silu}(x W_{\text{sh\_gate}}^\top) \odot (x W_{\text{sh\_up}}^\top)\right) W_{\text{sh\_down}}^\top\right)$$
4. **Total MLP Output**: $y = y_{\text{routed}} + y_{\text{shared}} \in \mathbb{R}^{B \times T \times 2048}$.

---

## 9. Embedded Native Lightning MTP Head (`mtp.*`)

- Consumes **unmixed 4-stream hidden state** $H^{(40)} \in \mathbb{R}^{B \times T \times 8192}$ (output of `layers.39` **before** `hyper_connection_mixer`) at position $t$, paired with the **next token** $x_{t+1}$ (`embed_tokens(next_token_id)` $\in \mathbb{R}^{B \times T \times 2048}$) to predict position $t+2$:
  1. $E' = \text{pre\_fc\_norm\_embedding}(e_{t+1}) W_{\text{fc\_emb}}^\top \in \mathbb{R}^{B \times T \times 2048}$ (0-centered `[2048]`, `fc_embedding: [2048, 2048]`)
  2. $H_{\text{norm}} = \text{pre\_fc\_norm\_hidden}(H^{(40)})$ (0-centered `[8192]`, `group_size = None`), reshaped to $[B, T, 4, 2048]$
  3. $H'_s = E' + H_{\text{norm}, s} W_{\text{fc\_hid}}^\top$ for $s \in \{0..3\}$ (`fc_hidden: [2048, 2048]`), reshaped to $H_{\text{mtp}}^{(0)} \in \mathbb{R}^{B \times T \times 8192}$
  4. Pass $H_{\text{mtp}}^{(0)}$ through `mtp.layers.0` (one standard QSA `full_attention` + 256-expert MoE + HC decoder layer, with its own independent QSA KV cache)
  5. Mix via `mtp.hyper_connection_mixer` $\to h_{\text{mtp}} \in \mathbb{R}^{B \times T \times 2048} \to \text{logits}_{t+2} = h_{\text{mtp}} W_{\text{lm\_head}}^\top$.

---

## 10. DFlash2 Block-Diffusion Drafter (`Qwen4-35B-A3B-DFlash2`)

Drafts `block_size - 1 = 7` speculative tokens in a **single parallel forward pass** of an 8-token block (`block_size = 8`) through a 5-layer dense model (`753.7 MiB` BF16):

1. **Target feature capture and projection**
   - For `qwen4_moe_text`, each zero-based tap $L \in \{19,23,27,31,35\}$ identifies a completed target layer. Feed its output through the **next** layer's attention hyper-connection and capture the BF16 mixed input to attention. This includes the learned gates and normalization.
     $$h^{(L)} = \operatorname{AttnHC}_{L+1}(H_{\text{out}}^{(L)}).\text{mixed} \in \mathbb{R}^{B \times S \times 2048}$$
   - The same feature is available in the HC up-projection epilogue during prefill, single-token decode and multi-row verification. During speculative verification only accepted rows enter the draft context. The older `qwen4_exp_text` stream-mean trace still serves as a standalone candidate-selector fixture.
   - Concatenate the 5 captures for committed tokens: $c_{\text{raw}} = [h^{(19)}, h^{(23)}, h^{(27)}, h^{(31)}, h^{(35)}] \in \mathbb{R}^{B \times S \times 10240}$.
   - Project once:
     $$h_{\text{ctx}} = \text{hidden\_norm}(c_{\text{raw}} W_{\text{fc}}^\top) \in \mathbb{R}^{B \times S \times 2048}$$
     (`fc.weight: [2048, 10240]`, 1-centered `hidden_norm.weight: [2048]`). Keep at most the newest `sliding_window - 1 = 2047` context tokens in a ring buffer per layer.

2. **Draft Input Block (`L = 8`)**:
   - Construct input IDs `[anchor_token, 248077, 248077, 248077, 248077, 248077, 248077, 248077]` where `anchor_token` is the newest emitted token, pending target verification at position $p_{\text{blk}}$ and `248077` is `<|MASK|>`.
   - Embed using **target model's `embed_tokens`**: $h^{(0)} = \text{embed\_tokens}(\text{block\_ids}) \in \mathbb{R}^{B \times 8 \times 2048}$.

3. **5 `DFlash2DecoderLayer`s (`layers.0..4`) with `GroupedDynamicCausalConv`**:
   - **`GroupedDynamicCausalConv` (`conv_kernel_size = 2, conv_group_size = 16, groups = 128`)**:
     - Weights: `base_kernel: BF16 [2, 2, 2048]` (`[set, offset, channel]`), `kernel_projection.weight: BF16 [512, 2048]`.
     - **`prepare(u)`** on normalized block $u \in \mathbb{R}^{B \times 8 \times 2048}$:
       1. Project dynamic weights: $d = (u W_{\text{kproj}}^\top).\text{reshape}(B, 8, 2, 2, 128)$ (`[b, t, set, offset, group]`).
       2. Convolve with `set = 0` across block positions $t \in \{0..7\}$, channel $c \in [0, 2048)$, group $g = \lfloor c / 16 \rfloor$ (**NOTE**: `offset = 0` is current $t$, `offset = 1` is $t - 1$ with zero-pad at $t = 0$, **no cross-block state**!):
          $$\text{prep}[b, t, c] = \sum_{o \in \{0, 1\}} \mathbf{1}_{t \ge o} \cdot (\text{base}[0, o, c] + d[b, t, 0, o, g]) \cdot u[b, t - o, c]$$
       3. Return $(\text{prep}, d)$.
     - **`finish(v, d)`** on sublayer output $v \in \mathbb{R}^{B \times 8 \times 2048}$ (reusing $d$ from `prepare`!):
       $$\text{fin}[b, t, c] = \sum_{o \in \{0, 1\}} \mathbf{1}_{t \ge o} \cdot (\text{base}[1, o, c] + d[b, t, 1, o, g]) \cdot v[b, t - o, c]$$
   - **Context + Block Sliding-Window Causal GQA (`16` Q heads, `2` KV heads, `head_dim = 128`)**:
     - Context KV (cached per committed token at its absolute position $p_{\text{ctx}}$):
       $K_{\text{ctx}} = \text{RoPE}_{\text{NeoX}, 128}(\text{k\_norm}(h_{\text{ctx}} W_k^\top), p_{\text{ctx}})$, $V_{\text{ctx}} = h_{\text{ctx}} W_v^\top$.
     - Block QKV (at absolute positions $p_{\text{blk}} + j$ for $j \in \{0..7\}$, where $p_{\text{blk}}$ is total committed tokens):
       $Q_{\text{blk}} = \text{RoPE}_{\text{NeoX}, 128}(\text{q\_norm}(x_{\text{prep}} W_q^\top), p_{\text{blk}} + j)$,
       $K_{\text{blk}} = \text{RoPE}_{\text{NeoX}, 128}(\text{k\_norm}(x_{\text{prep}} W_k^\top), p_{\text{blk}} + j)$,
       $V_{\text{blk}} = x_{\text{prep}} W_v^\top$.
     - Query $j \in \{0..7\}$ attends over `(latest <= 2047 context KV within sliding window 2048 of p_blk + j) CONCAT (causal block KV 0..j)` with scale $\frac{1}{\sqrt{128}}$, projected by $W_o^\top$ (`[2048, 2048]`).
   - **Layer Structure**:
     - $(x_{\text{prep}}, d_a) = \text{attention\_conv.prepare}(\text{input\_layernorm}(h))$
     - $h \leftarrow h + \text{attention\_conv.finish}(\text{SelfAttn}(x_{\text{prep}}, h_{\text{ctx}}), d_a)$
     - $(m_{\text{prep}}, d_m) = \text{mlp\_conv.prepare}(\text{post\_attention\_layernorm}(h))$
     - $h \leftarrow h + \text{mlp\_conv.finish}((\text{silu}(m_{\text{prep}} W_{\text{gate}}^\top) \odot (m_{\text{prep}} W_{\text{up}}^\top)) W_{\text{down}}^\top, d_m)$

4. **Readout & `CandidateSelector` Path Tracing (`top_k = 16, rank = 256`)**:
   - Discard anchor slot `0`; normalize draft positions `1..7`: $h_{\text{draft}} = \text{norm}(h[:, 1:8, :]) \in \mathbb{R}^{B \times 7 \times 2048}$.
   - Unary logits via **target `lm_head`**: $\ell = h_{\text{draft}} W_{\text{lm\_head}}^\top \in \mathbb{R}^{B \times 7 \times 248320}$.
   - For each position $p \in \{0..6\}$, find top-16 candidate token IDs $C_p = \{c_{p,0}, \dots, c_{p,15}\}$ with largest unary logits $\ell_{p, c}$.
   - Project hidden state: $z_p = h_{\text{draft}, p} W_{\text{hproj}}^\top \in \mathbb{R}^{256}$ (`candidate_selector.hidden_projection.weight: [256, 2048]`).
   - Initialize `prev_tok = anchor_token`. Sequentially for $p = 0 \dots 6$:
     $$\text{score}(c_{p, k}) = \text{float}(\ell_{p, c_{p, k}}) + \sum_{r=0}^{255} \text{float}(\text{pred\_cb}[\text{prev\_tok}, r]) \cdot \text{float}(z_{p, r}) \cdot \text{float}(\text{succ\_cb}[c_{p, k}, r])$$
     (`predecessor_codebook: BF16 [248320, 256]`, `successor_codebook: BF16 [248320, 256]`).
     - Greedy (`temperature = 0`): $\hat{k} = \arg\max_{k \in 0..15} \text{score}(c_{p, k})$; set $\text{draft}_p = c_{p, \hat{k}}$ and $\text{prev\_tok} = \text{draft}_p$.
   - For greedy requests, the drafter can score just IDs `0..98303` and `248000..248319` when the last 32 tokens are in those ranges. The selector sees the original token IDs, including EOS and tool markers. A recent token outside those ranges or a sampled request in the draft batch selects the full head. Set `SF_DFLASH_FULL_HEAD=1` to benchmark full-vocabulary drafting.
   - The scheduler estimates how many tokens each prefix will yield from cumulative selector probabilities. It divides by the measured cost of drafting and verifying those rows, then chooses the prefix with the highest expected throughput. Sustained losses trigger a cooldown. The target always verifies against the full vocabulary, confirms each match and supplies the next anchor.
