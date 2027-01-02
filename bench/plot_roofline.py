#!/usr/bin/env python3
"""Generate classic log-log Williams Physical Roofline SVGs (MLX-8bit vs. NVFP4).

Reads `bench/results/m5_max_128g_final/comparison.json` and writes:
  - docs/assets/roofline-zh.svg
  - docs/assets/roofline-en.svg

Plots the two physical rooflines on (Arithmetic Intensity FLOP/Byte vs. TFLOPS):
  1. Apple M5 Max · MLX-8bit (533.96 GB/s sustained UMA -> 64.41 TFLOPS BF16 matmul2d, ridge = 121)
  2. RTX Spark GB10B · NVFP4 (250.0 GB/s sustained LPDDR5X -> 500 TFLOPS dense FP4, ridge = 2000)
along with measured Decode (M=1, llm/C1, Code Rename) and 127.5K Cold Prefill working points.
"""
from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP_JSON = ROOT / "bench" / "results" / "m5_max_128g_final" / "comparison.json"
ASSETS_DIR = ROOT / "docs" / "assets"

FONT = (
    "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', "
    "'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"
)
MONO = "'JetBrains Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace"
HALO = 'paint-order="stroke" stroke="#ffffff" stroke-width="4.0" stroke-linejoin="round"'


def build_williams_roofline(lang: str, comp: dict) -> str:
    zh = lang == "zh"

    m5_hw = comp["m5_hardware"]
    bw_hw = comp["blackwell_hardware"]
    rf_q8 = {r["M"]: r for r in comp["roofline"]["m5_q8"]["verify_l128"]}
    rf_bw = {r["M"]: r for r in comp["roofline"]["blackwell_nvfp4"]["verify"]}
    pf_q8 = comp["roofline"]["m5_q8"]["prefill_4096"][0]
    sys_q8 = comp["systems"]["m5_q8_dflash2"]
    sys_bw = comp["systems"]["blackwell_direct_nvfp4"]

    # Hardware ceilings
    m5_bw_gbs = m5_hw["sustained_shared_read_GB_s"]      # 533.96 GB/s
    m5_peak_tflops = m5_hw["sustained_mpp_bf16_TFLOPS"]  # 64.41 TFLOPS
    m5_ridge = m5_peak_tflops * 1000.0 / m5_bw_gbs       # 120.63 FLOP/Byte

    sp_bw_gbs = bw_hw["sustained_dram_bw_GB_s"]          # 250.0 GB/s
    sp_peak_tflops = 500.0                               # 500 TFLOPS dense FP4 (1 PFLOP sparse)
    sp_ridge = sp_peak_tflops * 1000.0 / sp_bw_gbs       # 2000.0 FLOP/Byte

    # Active FLOPs per token for Qwen4-35B-A3B (24.059 TFLOP / 4096 = 5.8738 GFLOP/tok)
    gflop_tok = pf_q8["TFLOP"] * 1000.0 / pf_q8["M"]

    # 1. M=1 single-token decode
    ai_m5_m1 = gflop_tok / rf_q8[1]["verify_GB"]
    tf_m5_m1 = gflop_tok / rf_q8[1]["verify_gpu_ms"]
    u_m5_m1 = rf_q8[1]["verify_util_534_pct"]

    gb_sp_m1 = rf_bw[1]["floor_250_ms"] * 0.250
    ai_sp_m1 = gflop_tok / gb_sp_m1
    tf_sp_m1 = gflop_tok / rf_bw[1]["measured_ms"]
    u_sp_m1 = rf_bw[1]["util_250_pct"]

    # 2. llm/C1 single-stream tree decode (M=8 verify width)
    ai_m5_c1 = (8.0 * gflop_tok) / rf_q8[8]["verify_GB"]
    tf_m5_c1 = (8.0 * gflop_tok) / rf_q8[8]["verify_gpu_ms"]
    e2e_m5_c1 = sys_q8["llm/C1"]["e2e_tps"]
    ttft_m5_c1 = sys_q8["llm/C1"]["median_ttft_ms"]

    gb_sp_m8 = rf_bw[8]["floor_250_ms"] * 0.250
    ai_sp_c1 = (8.0 * gflop_tok) / gb_sp_m8
    tf_sp_c1 = (8.0 * gflop_tok) / rf_bw[8]["measured_ms"]
    e2e_sp_c1 = sys_bw["llm/C1"]["e2e_tps"]
    ttft_sp_c1 = sys_bw["llm/C1"]["median_ttft_ms"]

    # 3. Code Rename wide chain (37.25 accepted / ~38 verified tokens/step, U~55 experts/layer)
    per_exp_q8 = (rf_q8[16]["verify_GB"] - rf_q8[1]["verify_GB"]) / (rf_q8[16]["U"] - rf_q8[1]["U"])
    base_q8 = rf_q8[1]["verify_GB"] - rf_q8[1]["U"] * per_exp_q8
    gb_m5_code = base_q8 + 55.0 * per_exp_q8
    gflop_code = 38.0 * gflop_tok
    ai_m5_code = gflop_code / gb_m5_code
    tf_m5_code = gflop_code / sys_q8["sf/code/2"]["ms_per_step"]
    e2e_m5_code = sys_q8["sf/code/2"]["e2e_tps"]

    gb_sp_code = 2.42 + 55.0 * 0.07078
    sp_code_step_ms = (37.25 / sys_bw["sf/code/2"]["sum_decode_tps"]) * 1000.0
    ai_sp_code = gflop_code / gb_sp_code
    tf_sp_code = gflop_code / sp_code_step_ms
    e2e_sp_code = sys_bw["sf/code/2"]["e2e_tps"]

    # 4. 127.5K E2E Cold Prefill (M=4096 chunks, exact apples-to-apples active-MAC TFLOPS)
    ai_m5_pf = (pf_q8["TFLOP"] * 1000.0) / pf_q8["GB"]  # 700.4 FLOP/B
    tps_m5_128k = sys_q8["sf/128k/cold"]["prefill_tps"] # 2,862.6 tok/s
    ttft_m5_128k_s = sys_q8["sf/128k/cold"]["median_ttft_ms"] / 1000.0
    tf_m5_pf_128k = tps_m5_128k * gflop_tok / 1000.0    # 16.81 TFLOPS

    gb_sp_pf = 2.42 + 241.0 * 0.07078 + 1.50            # 20.98 GB per 4096-tok chunk
    ai_sp_pf = (pf_q8["TFLOP"] * 1000.0) / gb_sp_pf     # 1,146.9 FLOP/B
    tps_sp_128k = sys_bw["sf/128k/cold"]["prefill_tps"] # 3,390.4 tok/s
    ttft_sp_128k_s = sys_bw["sf/128k/cold"]["median_ttft_ms"] / 1000.0
    tf_sp_pf_128k = tps_sp_128k * gflop_tok / 1000.0    # 19.91 TFLOPS

    # Canvas & coordinate mapping: X in [1, 4096] (2^0 .. 2^12), Y in [0.25, 1024] (2^-2 .. 2^10)
    W, H = 1240, 640
    x0, x1 = 114, 1174
    y0, y1 = 104, 554

    def px(ai: float) -> float:
        return x0 + (math.log2(ai) / 12.0) * (x1 - x0)

    def py(tf: float) -> float:
        return y1 - ((math.log2(tf) + 2.0) / 12.0) * (y1 - y0)

    title = (
        "Qwen4-35B-A3B 单机屋顶线物理极限与实测工作点（M5 Max MLX-8bit vs RTX Spark NVFP4）"
        if zh
        else "Qwen4-35B-A3B Single-Host Physical Roofline & Working Points (M5 Max MLX-8bit vs. RTX Spark NVFP4)"
    )

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        '  <linearGradient id="cardBg" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#f8fafc"/>',
        '    <stop offset="100%" stop-color="#f1f5f9"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="12" y="10" width="{W - 24}" height="{H - 20}" rx="16" fill="url(#cardBg)" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<text x="{W / 2:.0f}" y="48" text-anchor="middle" font-family="{FONT}" font-size="19.5" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
    ]
    a = out.append

    y_hdr = "单机算力 (TFLOPS)" if zh else "Sustained Compute (TFLOPS)"
    a(f'<text x="{x0 - 18}" y="{y0 - 14}" font-family="{FONT}" font-size="13.2" font-weight="700" fill="#1e293b">{escape(y_hdr)}</text>')

    # Log2 minor & major gridlines
    for exp_x in range(0, 13):
        val = 2 ** exp_x
        xx = px(val)
        is_major = exp_x % 2 == 0
        col = "#e2e8f0" if is_major else "#f1f5f9"
        if 0 < exp_x < 12:
            a(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y1}" stroke="{col}" stroke-width="1"/>')
        if is_major:
            a(f'<line x1="{xx:.1f}" y1="{y1}" x2="{xx:.1f}" y2="{y1 + 6}" stroke="#64748b" stroke-width="1.2"/>')
            a(f'<text x="{xx:.1f}" y="{y1 + 23}" text-anchor="middle" font-family="{MONO}" font-size="12.2" font-weight="500" fill="#334155">{val}</text>')

    for exp_y in range(-2, 11):
        val = 2.0 ** exp_y
        yy = py(val)
        is_major = exp_y % 2 == 0
        col = "#e2e8f0" if is_major else "#f1f5f9"
        if -2 < exp_y < 10:
            a(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"/>')
        if is_major:
            a(f'<line x1="{x0 - 6}" y1="{yy:.1f}" x2="{x0}" y2="{yy:.1f}" stroke="#64748b" stroke-width="1.2"/>')
            lbl = "0.25" if exp_y == -2 else f"{int(val)}"
            a(f'<text x="{x0 - 12}" y="{yy + 4.5:.1f}" text-anchor="end" font-family="{MONO}" font-size="12.2" font-weight="500" fill="#334155">{lbl}</text>')

    a(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}" stroke="#64748b" stroke-width="1.4"/>')
    a(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#64748b" stroke-width="1.4"/>')

    x_hdr = "算术强度 Arithmetic Intensity (FLOP/Byte)" if zh else "Arithmetic Intensity (FLOP/Byte)"
    a(f'<text x="{(x0 + x1) / 2:.1f}" y="606" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">{escape(x_hdr)}</text>')

    C_M5 = "#1d4ed8"
    C_SP = "#059669"

    # --- Physical Roofline 2: Spark GB10B NVFP4 (250 GB/s -> 500 TFLOPS @ AI=2000) ---
    sp_p0 = (px(1.0), py(sp_bw_gbs / 1000.0))
    sp_pr = (px(sp_ridge), py(sp_peak_tflops))
    sp_p1 = (px(4096.0), py(sp_peak_tflops))
    a(f'<polyline points="{sp_p0[0]:.1f},{sp_p0[1]:.1f} {sp_pr[0]:.1f},{sp_pr[1]:.1f} {sp_p1[0]:.1f},{sp_p1[1]:.1f}" fill="none" stroke="{C_SP}" stroke-width="3.4" stroke-linejoin="round"/>')
    a(f'<circle cx="{sp_pr[0]:.1f}" cy="{sp_pr[1]:.1f}" r="5.0" fill="{C_SP}" stroke="#ffffff" stroke-width="1.8"/>')
    sp_ridge_lbl = "Spark NVFP4 500T (拐点 2000)" if zh else "Spark NVFP4 500T (Ridge 2000)"
    a(f'<text x="{sp_pr[0] - 8:.1f}" y="{sp_pr[1] - 12:.1f}" text-anchor="end" {HALO} font-family="{FONT}" font-size="12.2" font-weight="700" fill="#047857">{escape(sp_ridge_lbl)}</text>')

    # --- Physical Roofline 1: M5 Max MLX-8bit (534 GB/s -> 64.4 TFLOPS @ AI=121) ---
    m5_p0 = (px(1.0), py(m5_bw_gbs / 1000.0))
    m5_pr = (px(m5_ridge), py(m5_peak_tflops))
    m5_p1 = (px(4096.0), py(m5_peak_tflops))
    a(f'<polyline points="{m5_p0[0]:.1f},{m5_p0[1]:.1f} {m5_pr[0]:.1f},{m5_pr[1]:.1f} {m5_p1[0]:.1f},{m5_p1[1]:.1f}" fill="none" stroke="{C_M5}" stroke-width="3.4" stroke-linejoin="round"/>')
    a(f'<circle cx="{m5_pr[0]:.1f}" cy="{m5_pr[1]:.1f}" r="5.0" fill="{C_M5}" stroke="#ffffff" stroke-width="1.8"/>')
    m5_ridge_lbl = "M5 MLX-8bit 64.4T (拐点 121)" if zh else "M5 MLX-8bit 64.4T (Ridge 121)"
    a(f'<text x="{m5_pr[0] - 6:.1f}" y="{m5_pr[1] - 12:.1f}" text-anchor="end" {HALO} font-family="{FONT}" font-size="12.2" font-weight="700" fill="#1e40af">{escape(m5_ridge_lbl)}</text>')

    # --- Legend Card (top-left) ---
    a(f'<rect x="{x0 + 20}" y="{y0 + 16}" width="352" height="134" rx="10" fill="#ffffff" fill-opacity="0.97" stroke="#cbd5e1" stroke-width="1.2"/>')
    leg_rows = [
        ("line", C_M5, "M5 Max MLX-8bit 物理极限 (534 GB/s)" if zh else "M5 Max MLX-8bit Physical Limit (534 GB/s)"),
        ("line", C_SP, "RTX Spark NVFP4 物理极限 (250 GB/s)" if zh else "RTX Spark NVFP4 Physical Limit (250 GB/s)"),
        ("dot", C_M5, "M5 Max MLX-8bit 实测工作点 (8.5 bit/w)" if zh else "M5 Max MLX-8bit Measured Points (8.5 bit/w)"),
        ("dot", C_SP, "RTX Spark NVFP4 实测工作点 (4.5 bit/w)" if zh else "RTX Spark NVFP4 Measured Points (4.5 bit/w)"),
    ]
    for idx, (kind, col, txt) in enumerate(leg_rows):
        ly = y0 + 41 + idx * 28.5
        lx = x0 + 38
        if kind == "line":
            a(f'<line x1="{lx}" y1="{ly:.1f}" x2="{lx + 34}" y2="{ly:.1f}" stroke="{col}" stroke-width="3.4" stroke-linecap="round"/>')
        else:
            a(f'<circle cx="{lx + 17}" cy="{ly:.1f}" r="6.8" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>')
            a(f'<circle cx="{lx + 17}" cy="{ly:.1f}" r="3.0" fill="{col}"/>')
        a(f'<text x="{lx + 46}" y="{ly + 4.5:.1f}" font-family="{FONT}" font-size="12.1" font-weight="700" fill="#0f172a">{escape(txt)}</text>')

    def draw_bullseye(x: float, y: float, col: str) -> None:
        a(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7.4" fill="#ffffff" stroke="{col}" stroke-width="1.9"/>')
        a(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.3" fill="{col}"/>')

    def draw_pill(
        pt_x: float,
        pt_y: float,
        box_x: float,
        box_y: float,
        box_w: float,
        txt: str,
        stroke_col: str,
        fill_col: str,
        txt_col: str,
        anchor_frac_x: float,
        anchor_frac_y: float,
    ) -> None:
        box_h = 27.0
        lx = box_x + box_w * anchor_frac_x
        ly = box_y + box_h * anchor_frac_y
        a(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{pt_x:.1f}" y2="{pt_y:.1f}" stroke="{stroke_col}" stroke-width="1.5"/>')
        a(f'<rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" rx="6" fill="{fill_col}" stroke="{stroke_col}" stroke-opacity="0.65" stroke-width="1.2"/>')
        a(f'<text x="{box_x + box_w / 2:.1f}" y="{box_y + 18.0:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="700" fill="{txt_col}">{escape(txt)}</text>')

    p_m5_m1 = (px(ai_m5_m1), py(tf_m5_m1))
    p_m5_c1 = (px(ai_m5_c1), py(tf_m5_c1))
    p_m5_cd = (px(ai_m5_code), py(tf_m5_code))
    p_m5_pf = (px(ai_m5_pf), py(tf_m5_pf_128k))

    p_sp_m1 = (px(ai_sp_m1), py(tf_sp_m1))
    p_sp_c1 = (px(ai_sp_c1), py(tf_sp_c1))
    p_sp_cd = (px(ai_sp_code), py(tf_sp_code))
    p_sp_pf = (px(ai_sp_pf), py(tf_sp_pf_128k))

    # Dashed intra-platform Decode trajectories
    a(f'<polyline points="{p_m5_m1[0]:.1f},{p_m5_m1[1]:.1f} {p_m5_c1[0]:.1f},{p_m5_c1[1]:.1f} {p_m5_cd[0]:.1f},{p_m5_cd[1]:.1f}" fill="none" stroke="{C_M5}" stroke-width="1.7" stroke-dasharray="4,4" stroke-opacity="0.75"/>')
    a(f'<polyline points="{p_sp_m1[0]:.1f},{p_sp_m1[1]:.1f} {p_sp_c1[0]:.1f},{p_sp_c1[1]:.1f} {p_sp_cd[0]:.1f},{p_sp_cd[1]:.1f}" fill="none" stroke="{C_SP}" stroke-width="1.7" stroke-dasharray="4,4" stroke-opacity="0.75"/>')

    # Pill callouts positioned so ZERO pill rectangles touch or cover either physical roofline!
    # 1. M5 Decode pills (strictly above the blue 534 GB/s sloped line)
    draw_pill(
        p_m5_m1[0], p_m5_m1[1], 126, 384, 206,
        f"M5 M=1: 8.25ms (压榨 {u_m5_m1:.1f}%)" if zh else f"M5 M=1: 8.25ms ({u_m5_m1:.1f}% roof)",
        C_M5, "#eff6ff", "#1e40af", 0.30, 1.0,
    )
    draw_pill(
        p_m5_c1[0], p_m5_c1[1], 196, 330, 242,
        f"M5 单流 {e2e_m5_c1:.1f} tok/s (TTFT {ttft_m5_c1:.1f}ms)" if zh else f"M5 C=1 {e2e_m5_c1:.1f} tok/s (TTFT {ttft_m5_c1:.1f}ms)",
        C_M5, "#eff6ff", "#1e40af", 0.72, 1.0,
    )
    draw_pill(
        p_m5_cd[0], p_m5_cd[1], 314, 276, 218,
        f"M5 Code Rename {e2e_m5_code:.1f} tok/s" if zh else f"M5 Code Rename {e2e_m5_code:.1f} tok/s",
        C_M5, "#eff6ff", "#1e40af", 0.78, 1.0,
    )

    # 2. Spark Decode pills (strictly below the green 250 GB/s sloped line)
    draw_pill(
        p_sp_m1[0], p_sp_m1[1], 246, 514, 232,
        f"Spark M=1: 13.03ms (压榨 {u_sp_m1:.1f}%)" if zh else f"Spark M=1: 13.03ms ({u_sp_m1:.1f}% roof)",
        C_SP, "#ecfdf5", "#065f46", 0.0, 0.5,
    )
    draw_pill(
        p_sp_c1[0], p_sp_c1[1], 456, 470, 266,
        f"Spark 单流 {e2e_sp_c1:.1f} tok/s (TTFT {ttft_sp_c1:.1f}ms)" if zh else f"Spark C=1 {e2e_sp_c1:.1f} tok/s (TTFT {ttft_sp_c1:.1f}ms)",
        C_SP, "#ecfdf5", "#065f46", 0.25, 0.0,
    )
    draw_pill(
        p_sp_cd[0], p_sp_cd[1], 606, 418, 240,
        f"Spark Code Rename {e2e_sp_code:.1f} tok/s" if zh else f"Spark Code Rename {e2e_sp_code:.1f} tok/s",
        C_SP, "#ecfdf5", "#065f46", 0.0, 0.5,
    )

    # 3. 128K Cold Prefill pills (strictly below the 64.4T horizontal roof and right of green slope)
    draw_pill(
        p_m5_pf[0], p_m5_pf[1], 744, 348, 246,
        f"M5 128K 冷读 {tps_m5_128k:,.0f} tok/s ({ttft_m5_128k_s:.1f}s)" if zh else f"M5 128K Cold {tps_m5_128k:,.0f} tok/s ({ttft_m5_128k_s:.1f}s)",
        C_M5, "#eff6ff", "#1e40af", 0.84, 0.0,
    )
    draw_pill(
        p_sp_pf[0], p_sp_pf[1], 918, 272, 242,
        f"Spark 128K 冷读 {tps_sp_128k:,.0f} tok/s ({ttft_sp_128k_s:.1f}s)" if zh else f"Spark 128K Cold {tps_sp_128k:,.0f} tok/s ({ttft_sp_128k_s:.1f}s)",
        C_SP, "#ecfdf5", "#065f46", 0.38, 1.0,
    )

    # Draw bullseye markers on top
    for pt in (p_sp_m1, p_sp_c1, p_sp_cd, p_sp_pf):
        draw_bullseye(pt[0], pt[1], C_SP)
    for pt in (p_m5_m1, p_m5_c1, p_m5_cd, p_m5_pf):
        draw_bullseye(pt[0], pt[1], C_M5)

    a("</svg>\n")
    return "\n".join(out)


def main() -> None:
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "zh"):
        p = ASSETS_DIR / f"roofline-{lang}.svg"
        p.write_text(build_williams_roofline(lang, comp), encoding="utf-8")
        print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
