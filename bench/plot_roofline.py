#!/usr/bin/env python3
"""Generate clean, low-density bilingual Physical Roofline SVGs split by precision tier.

Reads `bench/results/m5_max_128g_final/comparison.json` and writes 3 spacious chart pairs:
  1. docs/assets/roofline-q8-vs-nvfp4-{en,zh}.svg
     Flagship Quantized Tier: Apple M5 Max MLX-8bit (Q8_G64) vs. RTX Spark GB10B NVFP4
  2. docs/assets/roofline-bf16-lossless-{en,zh}.svg
     0-Bit Lossless Master Tier: Apple M5 Max Full BF16 + LL12 vs. 534 GB/s Roof & oMLX
  3. docs/assets/roofline-squeeze-{en,zh}.svg
     Physical Limit Squeeze (% of Hardware Bandwidth / Matrix Compute Ceiling Achieved)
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


def poly(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)


def svg_header(W: int, H: int, title: str, subtitle: str) -> list[str]:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(title)}">',
        "<defs>",
        '  <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">',
        '    <stop offset="0%" stop-color="#ffffff"/>',
        '    <stop offset="100%" stop-color="#f8fafc"/>',
        "  </linearGradient>",
        "</defs>",
        f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'<text x="28" y="36" font-family="{FONT}" font-size="19" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="28" y="58" font-family="{FONT}" font-size="12.2" fill="#475569">{escape(subtitle)}</text>',
    ]
    return out


# =============================================================================
# CHART 1: MLX-8bit (M5 Max) vs NVFP4 (Blackwell GB10B)
# =============================================================================
def build_q8_vs_nvfp4(lang: str, comp: dict) -> str:
    zh = lang == "zh"
    rf_q8 = comp["roofline"]["m5_q8"]["verify_l128"]
    rf_bw = comp["roofline"]["blackwell_nvfp4"]["verify"]
    sys_q8 = comp["systems"]["m5_q8_dflash2"]
    sys_bw = comp["systems"]["blackwell_direct_nvfp4"]

    m_pts = [r["M"] for r in rf_q8]
    q8_floor = [r["verify_floor_534_ms"] for r in rf_q8]
    q8_meas = [r["verify_gpu_ms"] for r in rf_q8]
    bw_floor = [r["floor_250_ms"] for r in rf_bw]
    bw_meas = [r["measured_ms"] for r in rf_bw]

    c_vals = [1, 2, 4, 8, 16]
    e2e_q8 = [sys_q8[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    e2e_bw = [sys_bw[f"llm/C{c}"]["e2e_tps"] for c in c_vals]

    W, H = 1280, 540
    title = (
        "主力量化精度屋顶线：Apple M5 Max (MLX-8bit) vs RTX Spark GB10B (NVFP4)"
        if zh
        else "Flagship Quantized Roofline: Apple M5 Max (MLX-8bit) vs. RTX Spark GB10B (NVFP4)"
    )
    subtitle = (
        "M5 Max：534 GB/s 持续 UMA 带宽 · Q8_G64 (8.5 bit/w, 256 级)   |   Spark GB10B：250 GB/s 持续带宽 · NVFP4 (4.5 bit/w, 原生 FP4 Tensor Core)"
        if zh
        else "M5 Max: 534 GB/s Sustained UMA · Q8_G64 (8.5 bit/w, 256 levels)   |   Spark GB10B: 250 GB/s Sustained · NVFP4 (4.5 bit/w, Native FP4 Tensor Cores)"
    )
    out = svg_header(W, H, title, subtitle)
    a = out.append

    a('<rect x="20" y="74" width="606" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    a('<rect x="646" y="74" width="614" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

    # --- Panel A ---
    ax1_x0, ax1_x1 = 82, 600
    ax1_y0, ax1_y1 = 124, 444
    y1_min, y1_max = 4.0, 33.0

    def x1(m: float) -> float:
        return ax1_x0 + (m - 1.0) / 15.0 * (ax1_x1 - ax1_x0)

    def y1(ms: float) -> float:
        return ax1_y1 - (ms - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    p1_t = "A. 单步验证延迟 vs 各自带宽物理极限 (ms/步)" if zh else "A. Single-Step Latency vs. Bandwidth Limits (ms/step)"
    a(f'<text x="38" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p1_t)}</text>')

    for tick in (5, 10, 15, 20, 25, 30):
        yy = y1(tick)
        a(f'<line x1="{ax1_x0}" y1="{yy:.1f}" x2="{ax1_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax1_x0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11.5" fill="#475569">{tick}</text>')

    for mv in (1, 2, 4, 8, 12, 16):
        xx = x1(mv)
        a(f'<line x1="{xx:.1f}" y1="{ax1_y0}" x2="{xx:.1f}" y2="{ax1_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax1_y1}" x2="{xx:.1f}" y2="{ax1_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        lbl = f"M={mv}" if mv in (1, 4, 8, 12, 16) else "2"
        a(f'<text x="{xx:.1f}" y="{ax1_y1 + 20}" text-anchor="middle" font-family="{MONO}" font-size="11.2" font-weight="600" fill="#1e293b">{lbl}</text>')

    a(f'<line x1="{ax1_x0}" y1="{ax1_y0}" x2="{ax1_x0}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax1_x0}" y1="{ax1_y1}" x2="{ax1_x1}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y1_lbl = "单步耗时 (ms/步，越低越快)" if zh else "Step Latency (ms/step, lower is faster)"
    x1_lbl = "投机验证宽度 M (M≤8 M5 带宽占优；M≥10 Spark FP4 矩阵核反超)" if zh else "Verify Width M (M≤8 M5 BW leads; M≥10 Spark FP4 Tensor Core leads)"
    a(f'<text x="36" y="{(ax1_y0 + ax1_y1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 36 {(ax1_y0 + ax1_y1) / 2:.1f})">{escape(y1_lbl)}</text>')
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="496" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{escape(x1_lbl)}</text>')

    # Legend Box (drawn first in open upper-left)
    a(f'<rect x="{ax1_x0 + 10}" y="{ax1_y0 + 6}" width="268" height="86" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    leg1 = [
        ("#0284c7", "solid_c", "M5 Max · MLX-8bit 实测" if zh else "M5 Max · MLX-8bit Measured"),
        ("#059669", "dash", "M5 8-bit 物理极限 (534 GB/s)" if zh else "M5 8-bit Physical Limit (534 GB/s)"),
        ("#ea580c", "solid_t", "Spark GB10B · NVFP4 实测" if zh else "Spark GB10B · NVFP4 Measured"),
        ("#d97706", "dash", "Spark NVFP4 物理极限 (250 GB/s)" if zh else "Spark NVFP4 Limit (250 GB/s)"),
    ]
    for idx, (col, st, txt) in enumerate(leg1):
        ly = ax1_y0 + 22 + idx * 19
        lx = ax1_x0 + 20
        if st == "solid_c":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.6" fill="{col}"/>')
        elif st == "solid_t":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
            a(f'<polygon points="{lx + 11},{ly - 3.8} {lx + 14.6},{ly + 2.8} {lx + 7.4},{ly + 2.8}" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>')
        else:
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.2" stroke-dasharray="5,3"/>')
        a(f'<text x="{lx + 30}" y="{ly + 4}" font-family="{FONT}" font-size="11" font-weight="600" fill="#1e293b">{escape(txt)}</text>')

    pts_q8_f = [(x1(m), y1(v)) for m, v in zip(m_pts, q8_floor)]
    pts_q8_m = [(x1(m), y1(v)) for m, v in zip(m_pts, q8_meas)]
    pts_bw_f = [(x1(m), y1(v)) for m, v in zip(m_pts, bw_floor)]
    pts_bw_m = [(x1(m), y1(v)) for m, v in zip(m_pts, bw_meas)]

    a(f'<polygon points="{poly(pts_q8_m + list(reversed(pts_q8_f)))}" fill="#0284c7" fill-opacity="0.07"/>')
    a(f'<polyline points="{poly(pts_q8_f)}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="6,4"/>')
    a(f'<polyline points="{poly(pts_bw_f)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,4"/>')
    a(f'<polyline points="{poly(pts_bw_m)}" fill="none" stroke="#ea580c" stroke-width="2.8"/>')
    a(f'<polyline points="{poly(pts_q8_m)}" fill="none" stroke="#0284c7" stroke-width="3.2"/>')

    for px, py in pts_bw_m:
        a(f'<polygon points="{px:.1f},{py - 4.0:.1f} {px + 3.8:.1f},{py + 3.0:.1f} {px - 3.8:.1f},{py + 3.0:.1f}" fill="#ffffff" stroke="#ea580c" stroke-width="1.8"/>')
    for px, py in pts_q8_m:
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.1" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')

    # Clean, zero-overlap annotations on Panel A
    q8_u0 = rf_q8[0]["verify_util_534_pct"]
    q8_u4 = rf_q8[4]["verify_util_534_pct"]
    q8_u7 = rf_q8[-1]["verify_util_534_pct"]
    bw_u0 = rf_bw[0]["util_250_pct"]
    bw_u7 = rf_bw[-1]["util_250_pct"]

    a(f'<line x1="{x1(1):.1f}" y1="{y1(q8_meas[0]) + 5:.1f}" x2="{x1(1) + 14:.1f}" y2="{y1(5.4) - 9:.1f}" stroke="#0284c7" stroke-width="1.1" stroke-opacity="0.7"/>')
    a(f'<text x="{x1(1) + 16:.1f}" y="{y1(5.4):.1f}" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#0369a1">M=1: {q8_meas[0]:.2f}ms ({q8_u0:.1f}%)</text>')

    a(f'<line x1="{x1(1):.1f}" y1="{y1(bw_meas[0]) - 5:.1f}" x2="{x1(1) + 12:.1f}" y2="{y1(18.5) + 3:.1f}" stroke="#ea580c" stroke-width="1.1" stroke-opacity="0.7"/>')
    a(f'<text x="{x1(1) + 14:.1f}" y="{y1(18.5):.1f}" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#c2410c">M=1: {bw_meas[0]:.2f}ms ({bw_u0:.1f}%)</text>')

    a(f'<text x="{x1(8) + 8:.1f}" y="{y1(q8_meas[4]) + 15:.1f}" {HALO} font-family="{MONO}" font-size="10.6" font-weight="700" fill="#0369a1">M=8: {q8_meas[4]:.1f}ms ({q8_u4:.1f}%)</text>')
    a(f'<text x="{x1(16) - 8:.1f}" y="{y1(q8_meas[-1]) - 10:.1f}" text-anchor="end" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#0369a1">{q8_meas[-1]:.1f}ms ({q8_u7:.1f}%)</text>')
    a(f'<text x="{x1(16) - 8:.1f}" y="{y1(bw_meas[-1]) - 10:.1f}" text-anchor="end" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#c2410c">{bw_meas[-1]:.1f}ms ({bw_u7:.1f}%)</text>')
    a(f'<text x="{x1(16) - 4:.1f}" y="{y1(q8_floor[-1]) + 17:.1f}" text-anchor="end" {HALO} font-family="{FONT}" font-size="10.3" font-weight="700" fill="#047857">{"M5 534 GB/s 极限 (11.8ms)" if zh else "M5 534 GB/s Limit (11.8ms)"}</text>')
    a(f'<text x="{x1(16) - 4:.1f}" y="{y1(bw_floor[-1]) + 26:.1f}" text-anchor="end" {HALO} font-family="{FONT}" font-size="10.3" font-weight="700" fill="#b45309">{"Spark 250 GB/s 极限 (20.3ms)" if zh else "Spark 250 GB/s Limit (20.3ms)"}</text>')

    # --- Panel B ---
    ax2_x0, ax2_x1 = 710, 1234
    ax2_y0, ax2_y1 = 124, 444
    y2_max = 420.0

    def x2(c: float) -> float:
        return ax2_x0 + (math.log2(c) / 4.0) * (ax2_x1 - ax2_x0)

    def y2(tps: float) -> float:
        return ax2_y1 - (tps / y2_max) * (ax2_y1 - ax2_y0)

    p2_t = "B. 端到端吞吐扩展 C=1..16 (llm 标准多流, tok/s)" if zh else "B. E2E Throughput Scaling C=1..16 (Standard llm Suite, tok/s)"
    a(f'<text x="664" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p2_t)}</text>')

    for tick in range(0, 401, 100):
        yy = y2(tick)
        a(f'<line x1="{ax2_x0}" y1="{yy:.1f}" x2="{ax2_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax2_x0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11.5" fill="#475569">{tick}</text>')

    for cv in c_vals:
        xx = x2(cv)
        a(f'<line x1="{xx:.1f}" y1="{ax2_y0}" x2="{xx:.1f}" y2="{ax2_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax2_y1}" x2="{xx:.1f}" y2="{ax2_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 20}" text-anchor="middle" font-family="{MONO}" font-size="11.5" font-weight="600" fill="#1e293b">C={cv}</text>')

    a(f'<line x1="{ax2_x0}" y1="{ax2_y0}" x2="{ax2_x0}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax2_x0}" y1="{ax2_y1}" x2="{ax2_x1}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y2_lbl = "整批端到端出字速度 (tok/s，越高越快)" if zh else "Aggregate E2E Throughput (tok/s, higher is faster)"
    x2_lbl = "并发流数 C（Story 单流：M5 148.0 vs Spark 101.8 tok/s）" if zh else "Concurrent Streams C (Single-stream Story: M5 148.0 vs. Spark 101.8 tok/s)"
    a(f'<text x="662" y="{(ax2_y0 + ax2_y1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 662 {(ax2_y0 + ax2_y1) / 2:.1f})">{escape(y2_lbl)}</text>')
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="496" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{escape(x2_lbl)}</text>')

    badge = (
        "↑ Code Rename 峰值：M5 MLX-8bit 724.7 vs Spark NVFP4 839.7 tok/s"
        if zh
        else "↑ Code Rename Peak: M5 MLX-8bit 724.7 vs. Spark NVFP4 839.7 tok/s"
    )
    badge_w = 408 if zh else 434
    a(f'<rect x="{ax2_x0 + 10}" y="{ax2_y0 + 6}" width="{badge_w}" height="24" rx="5" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    a(f'<text x="{ax2_x0 + 18}" y="{ax2_y0 + 22}" font-family="{FONT}" font-size="10.8" font-weight="700" fill="#065f46">{escape(badge)}</text>')

    a(f'<rect x="{ax2_x0 + 10}" y="{ax2_y0 + 38}" width="256" height="50" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    for idx, (col, is_c, txt) in enumerate([
        ("#0284c7", True, "M5 Max · superfast MLX-8bit"),
        ("#ea580c", False, "Spark GB10B · Zero-CUDA NVFP4"),
    ]):
        ly = ax2_y0 + 54 + idx * 20
        lx = ax2_x0 + 20
        a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
        if is_c:
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.6" fill="{col}"/>')
        else:
            a(f'<polygon points="{lx + 11},{ly - 3.8} {lx + 14.6},{ly + 2.8} {lx + 7.4},{ly + 2.8}" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>')
        a(f'<text x="{lx + 30}" y="{ly + 4}" font-family="{FONT}" font-size="11" font-weight="600" fill="#1e293b">{escape(txt)}</text>')

    pts2_bw = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_bw)]
    pts2_q8 = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_q8)]
    a(f'<polyline points="{poly(pts2_bw)}" fill="none" stroke="#ea580c" stroke-width="2.8" stroke-dasharray="8,4"/>')
    a(f'<polyline points="{poly(pts2_q8)}" fill="none" stroke="#0284c7" stroke-width="3.3"/>')

    bw_off = {1: (8, 16, "start"), 2: (0, -11, "middle"), 4: (8, -9, "start"), 8: (0, 19, "middle"), 16: (4, 25, "end")}
    q8_off = {1: (8, -10, "start"), 2: (0, 18, "middle"), 4: (0, 18, "middle"), 8: (0, -11, "middle"), 16: (-4, -11, "end")}

    for c, (px, py), val in zip(c_vals, pts2_bw, e2e_bw):
        a(f'<polygon points="{px:.1f},{py - 4.2:.1f} {px + 4.0:.1f},{py + 3.2:.1f} {px - 4.0:.1f},{py + 3.2:.1f}" fill="#ffffff" stroke="#ea580c" stroke-width="1.8"/>')
        dx, dy, anc = bw_off[c]
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {HALO} font-family="{MONO}" font-size="11.2" font-weight="700" fill="#c2410c">{val:.1f}</text>')

    for c, (px, py), val in zip(c_vals, pts2_q8, e2e_q8):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.4" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anc = q8_off[c]
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {HALO} font-family="{MONO}" font-size="11.4" font-weight="700" fill="#0369a1">{val:.1f}</text>')

    a("</svg>\n")
    return "\n".join(out)


# =============================================================================
# CHART 2: Lossless 0-Bit Master Tier — M5 Max Full BF16 + LL12 vs oMLX
# =============================================================================
def build_bf16_lossless(lang: str, comp: dict) -> str:
    zh = lang == "zh"
    rf_bf = comp["roofline"]["m5_bf16"]["verify_l128"]
    sys_bf = comp["systems"]["m5_bf16_dflash2"]
    sys_mtp = comp["systems"]["m5_bf16_mtp"]
    sys_omlx = comp["systems"]["omlx_bf16_mtp"]

    m_pts = [r["M"] for r in rf_bf]
    bf_floor_546 = [r["verify_floor_546_ms"] for r in rf_bf]
    bf_floor_534 = [r["verify_floor_534_ms"] for r in rf_bf]
    bf_meas = [r["verify_gpu_ms"] for r in rf_bf]

    c_vals = [1, 2, 4, 8, 16]
    e2e_bf = [sys_bf[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    e2e_mtp = [sys_mtp[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    c_omlx = [1, 2, 4, 8]
    e2e_omlx = [sys_omlx[f"llm/C{c}"]["e2e_tps"] for c in c_omlx]

    W, H = 1280, 540
    title = (
        "满血零损精度屋顶线：Apple M5 Max Full BF16 + LL12 (0-bit 误差 vs 同机 oMLX)"
        if zh
        else "Lossless 0-Bit Master Roofline: Apple M5 Max Full BF16 + LL12 vs. Same-Host oMLX"
    )
    subtitle = (
        "32.2B 路由权重词 0-bit 逐位无损还原 (~12.14 bit/w) · 单步达 534 GB/s 持续带宽极限 79.7%–85.7% · 吞吐达同机 oMLX 4.48×–14.72×"
        if zh
        else "0-Bit Lossless Reconstruction Across 32.2B Words (~12.14 bit/w) · 79.7%–85.7% of 534 GB/s UMA Limit · 4.48×–14.72× Same-Host oMLX"
    )
    out = svg_header(W, H, title, subtitle)
    a = out.append

    a('<rect x="20" y="74" width="606" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    a('<rect x="646" y="74" width="614" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

    # --- Panel A ---
    ax1_x0, ax1_x1 = 82, 600
    ax1_y0, ax1_y1 = 124, 444
    y1_min, y1_max = 8.0, 36.0

    def x1(m: float) -> float:
        return ax1_x0 + (m - 1.0) / 15.0 * (ax1_x1 - ax1_x0)

    def y1(ms: float) -> float:
        return ax1_y1 - (ms - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    p1_t = "A. Full BF16+LL12 单步延迟 vs 534/546 GB/s 物理极限" if zh else "A. Full BF16+LL12 Step Latency vs. 534/546 GB/s Limits"
    a(f'<text x="38" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p1_t)}</text>')

    for tick in (10, 15, 20, 25, 30, 35):
        yy = y1(tick)
        a(f'<line x1="{ax1_x0}" y1="{yy:.1f}" x2="{ax1_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax1_x0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11.5" fill="#475569">{tick}</text>')

    for r in rf_bf:
        mv = r["M"]
        if mv not in (1, 2, 4, 8, 12, 16):
            continue
        xx = x1(mv)
        a(f'<line x1="{xx:.1f}" y1="{ax1_y0}" x2="{xx:.1f}" y2="{ax1_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax1_y1}" x2="{xx:.1f}" y2="{ax1_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        lbl = f"M={mv}" if mv in (1, 4, 8, 12, 16) else "2"
        a(f'<text x="{xx:.1f}" y="{ax1_y1 + 18}" text-anchor="middle" font-family="{MONO}" font-size="11.2" font-weight="600" fill="#1e293b">{lbl}</text>')
        if mv in (1, 4, 8, 12, 16):
            a(f'<text x="{xx:.1f}" y="{ax1_y1 + 34}" text-anchor="middle" font-family="{MONO}" font-size="10.0" fill="#6d28d9">{r["verify_GB"]:.1f}GB</text>')

    a(f'<line x1="{ax1_x0}" y1="{ax1_y0}" x2="{ax1_x0}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax1_x0}" y1="{ax1_y1}" x2="{ax1_x1}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y1_lbl = "单步耗时 (ms/步，越低越快)" if zh else "Step Latency (ms/step, lower is faster)"
    x1_lbl = "投机验证宽度 M（下方为每步必读 UMA 流量 GB/步）" if zh else "Speculative Verify Width M (with UMA traffic GB/step)"
    a(f'<text x="36" y="{(ax1_y0 + ax1_y1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 36 {(ax1_y0 + ax1_y1) / 2:.1f})">{escape(y1_lbl)}</text>')
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="502" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{escape(x1_lbl)}</text>')

    a(f'<rect x="{ax1_x0 + 10}" y="{ax1_y0 + 6}" width="276" height="68" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    for idx, (col, st, txt) in enumerate([
        ("#6d28d9", "solid", "superfast Full BF16+LL12 实测" if zh else "superfast Full BF16+LL12 Measured"),
        ("#059669", "dash", "534 GB/s 实测持续带宽物理极限" if zh else "534 GB/s Sustained UMA Limit"),
        ("#d97706", "dot", "546 GB/s 纸面理论峰值极限" if zh else "546 GB/s Theoretical Peak Limit"),
    ]):
        ly = ax1_y0 + 22 + idx * 19
        lx = ax1_x0 + 20
        if st == "solid":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
            a(f'<rect x="{lx + 7.5}" y="{ly - 3.5}" width="7" height="7" rx="1.2" fill="{col}"/>')
        elif st == "dash":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.2" stroke-dasharray="6,3"/>')
        else:
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="1.8" stroke-dasharray="3,3"/>')
        a(f'<text x="{lx + 30}" y="{ly + 4}" font-family="{FONT}" font-size="11" font-weight="600" fill="#1e293b">{escape(txt)}</text>')

    pts_546 = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_floor_546)]
    pts_534 = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_floor_534)]
    pts_m = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_meas)]

    a(f'<polygon points="{poly(pts_534 + list(reversed(pts_546)))}" fill="#10b981" fill-opacity="0.22"/>')
    a(f'<polygon points="{poly(pts_m + list(reversed(pts_534)))}" fill="#7c3aed" fill-opacity="0.08"/>')
    a(f'<polyline points="{poly(pts_546)}" fill="none" stroke="#d97706" stroke-width="1.7" stroke-dasharray="3,3"/>')
    a(f'<polyline points="{poly(pts_534)}" fill="none" stroke="#059669" stroke-width="2.3" stroke-dasharray="6,4"/>')
    a(f'<polyline points="{poly(pts_m)}" fill="none" stroke="#6d28d9" stroke-width="3.2"/>')

    for px, py in pts_m:
        a(f'<rect x="{px - 3.6:.1f}" y="{py - 3.6:.1f}" width="7.2" height="7.2" rx="1.3" fill="#6d28d9" stroke="#ffffff" stroke-width="1.4"/>')

    # Rising-curve-safe annotations (zero line intersections)
    r0, r2, r4, r7 = rf_bf[0], rf_bf[2], rf_bf[4], rf_bf[7]
    a(f'<line x1="{pts_m[0][0]:.1f}" y1="{pts_m[0][1] - 5:.1f}" x2="{pts_m[0][0] + 10:.1f}" y2="{y1(19.4) + 3:.1f}" stroke="#6d28d9" stroke-width="1.1" stroke-opacity="0.7"/>')
    a(f'<text x="{pts_m[0][0] + 12:.1f}" y="{y1(19.4):.1f}" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#5b21b6">M=1: {r0["verify_gpu_ms"]:.1f}ms ({r0["verify_util_534_pct"]:.1f}%)</text>')

    a(f'<line x1="{pts_m[2][0]:.1f}" y1="{pts_m[2][1] + 5:.1f}" x2="{pts_m[2][0] + 12:.1f}" y2="{y1(11.3) - 9:.1f}" stroke="#6d28d9" stroke-width="1.1" stroke-opacity="0.7"/>')
    a(f'<text x="{pts_m[2][0] + 14:.1f}" y="{y1(11.3):.1f}" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#5b21b6">M=4: {r2["verify_gpu_ms"]:.1f}ms ({r2["verify_util_534_pct"]:.1f}%)</text>')

    a(f'<text x="{pts_m[4][0] - 6:.1f}" y="{pts_m[4][1] - 11:.1f}" text-anchor="end" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#5b21b6">M=8: {r4["verify_gpu_ms"]:.1f}ms ({r4["verify_util_534_pct"]:.1f}%)</text>')
    a(f'<text x="{pts_m[7][0] - 8:.1f}" y="{pts_m[7][1] - 10:.1f}" text-anchor="end" {HALO} font-family="{MONO}" font-size="10.8" font-weight="700" fill="#5b21b6">{r7["verify_gpu_ms"]:.1f}ms ({r7["verify_util_534_pct"]:.1f}%)</text>')

    a(f'<text x="{x1(16) - 4:.1f}" y="{y1(bf_floor_534[-1]) - 9:.1f}" text-anchor="end" {HALO} font-family="{FONT}" font-size="10.5" font-weight="700" fill="#047857">{"534 GB/s 物理极限 (20.5ms)" if zh else "534 GB/s Physical Limit (20.5ms)"}</text>')

    # --- Panel B ---
    ax2_x0, ax2_x1 = 710, 1234
    ax2_y0, ax2_y1 = 124, 444
    y2_max = 340.0

    def x2(c: float) -> float:
        return ax2_x0 + (math.log2(c) / 4.0) * (ax2_x1 - ax2_x0)

    def y2(tps: float) -> float:
        return ax2_y1 - (tps / y2_max) * (ax2_y1 - ax2_y0)

    p2_t = "B. 同机满血无损吞吐扩展 C=1..16 (对比 oMLX 0.8.5)" if zh else "B. Lossless BF16 Throughput Scaling C=1..16 (vs. oMLX 0.8.5)"
    a(f'<text x="664" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p2_t)}</text>')

    for tick in range(0, 301, 50):
        yy = y2(tick)
        a(f'<line x1="{ax2_x0}" y1="{yy:.1f}" x2="{ax2_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax2_x0 - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11.5" fill="#475569">{tick}</text>')

    for cv in c_vals:
        xx = x2(cv)
        a(f'<line x1="{xx:.1f}" y1="{ax2_y0}" x2="{xx:.1f}" y2="{ax2_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax2_y1}" x2="{xx:.1f}" y2="{ax2_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 20}" text-anchor="middle" font-family="{MONO}" font-size="11.5" font-weight="600" fill="#1e293b">C={cv}</text>')

    a(f'<line x1="{ax2_x0}" y1="{ax2_y0}" x2="{ax2_x0}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax2_x0}" y1="{ax2_y1}" x2="{ax2_x1}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y2_lbl = "整批端到端出字速度 (tok/s，越高越快)" if zh else "Aggregate E2E Throughput (tok/s, higher is faster)"
    x2_lbl = "并发流数 C（127.5K 冷读：superfast 44.8s vs oMLX 62.2s）" if zh else "Concurrent Streams C (127.5K cold prefill: superfast 44.8s vs. oMLX 62.2s)"
    a(f'<text x="662" y="{(ax2_y0 + ax2_y1) / 2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 662 {(ax2_y0 + ax2_y1) / 2:.1f})">{escape(y2_lbl)}</text>')
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="502" text-anchor="middle" font-family="{FONT}" font-size="11.5" font-weight="600" fill="#334155">{escape(x2_lbl)}</text>')

    badge = (
        "↑ Code Rename 峰值：Full BF16+LL12 572.2 vs oMLX 56.3 tok/s (10.17×)"
        if zh
        else "↑ Code Rename Peak: Full BF16+LL12 572.2 vs. oMLX 56.3 tok/s (10.17×)"
    )
    badge2_w = 424 if zh else 442
    a(f'<rect x="{ax2_x0 + 10}" y="{ax2_y0 + 6}" width="{badge2_w}" height="24" rx="5" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1"/>')
    a(f'<text x="{ax2_x0 + 18}" y="{ax2_y0 + 22}" font-family="{FONT}" font-size="10.7" font-weight="700" fill="#5b21b6">{escape(badge)}</text>')

    a(f'<rect x="{ax2_x0 + 10}" y="{ax2_y0 + 38}" width="268" height="68" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    for idx, (col, st, txt) in enumerate([
        ("#6d28d9", "solid", "superfast Full BF16+LL12 (DFlash2)"),
        ("#0284c7", "dash_b", "superfast Full BF16+LL12 (MTP)"),
        ("#64748b", "dash_o", "oMLX 0.8.5 Full BF16 (MTP=1, C≤8)"),
    ]):
        ly = ax2_y0 + 54 + idx * 19
        lx = ax2_x0 + 20
        if st == "solid":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
            a(f'<rect x="{lx + 7.5}" y="{ly - 3.5}" width="7" height="7" rx="1.2" fill="{col}"/>')
        else:
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.3" stroke-dasharray="5,3"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.2" fill="#ffffff" stroke="{col}" stroke-width="1.8"/>')
        a(f'<text x="{lx + 30}" y="{ly + 4}" font-family="{FONT}" font-size="10.8" font-weight="600" fill="#1e293b">{escape(txt)}</text>')

    pts2_omlx = [(x2(c), y2(v)) for c, v in zip(c_omlx, e2e_omlx)]
    pts2_mtp = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_mtp)]
    pts2_bf = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_bf)]

    a(f'<polyline points="{poly(pts2_omlx)}" fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="4,3"/>')
    a(f'<polyline points="{poly(pts2_mtp)}" fill="none" stroke="#0284c7" stroke-width="2.4" stroke-dasharray="6,3"/>')
    a(f'<polyline points="{poly(pts2_bf)}" fill="none" stroke="#6d28d9" stroke-width="3.2"/>')

    for c, (px, py), val in zip(c_omlx, pts2_omlx, e2e_omlx):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.3" fill="#ffffff" stroke="#64748b" stroke-width="1.8"/>')
        a(f'<text x="{px + (6 if c == 1 else 0):.1f}" y="{py + 16:.1f}" text-anchor="{"start" if c == 1 else "middle"}" {HALO} font-family="{MONO}" font-size="10.6" font-weight="600" fill="#475569">{val:.1f}</text>')

    for c, (px, py), val in zip(c_vals, pts2_mtp, e2e_mtp):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>')

    bf_off = {1: (4, -12, "start"), 2: (0, -11, "middle"), 4: (0, 19, "middle"), 8: (6, 17, "start"), 16: (-4, -11, "end")}
    for c, (px, py), val in zip(c_vals, pts2_bf, e2e_bf):
        a(f'<rect x="{px - 3.8:.1f}" y="{py - 3.8:.1f}" width="7.6" height="7.6" rx="1.3" fill="#6d28d9" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anc = bf_off[c]
        lbl = f"{val:.1f} (4.85×)" if c == 16 else f"{val:.1f}"
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {HALO} font-family="{MONO}" font-size="11.3" font-weight="700" fill="#5b21b6">{lbl}</text>')

    a("</svg>\n")
    return "\n".join(out)


# =============================================================================
# CHART 3: Physical Limit Squeeze % & Precision Fidelity Comparison
# =============================================================================
def build_squeeze(lang: str, comp: dict) -> str:
    zh = lang == "zh"
    rf_q8 = {r["M"]: r for r in comp["roofline"]["m5_q8"]["verify_l128"]}
    rf_bf = {r["M"]: r for r in comp["roofline"]["m5_bf16"]["verify_l128"]}
    rf_bw = {r["M"]: r for r in comp["roofline"]["blackwell_nvfp4"]["verify"]}
    pf_q8 = comp["roofline"]["m5_q8"]["prefill_4096"][0]
    pf_bf = comp["roofline"]["m5_bf16"]["prefill_4096"][0]

    W, H = 1280, 540
    title = (
        "硬件物理极限压榨度总览（目前已压榨到各自芯片物理上限的多少 %）"
        if zh
        else "Hardware Physical Limit Squeeze Overview (% of Silicon Ceiling Achieved)"
    )
    subtitle = (
        "100% = 零空泡理想硬件物理上限（解码按实测持续内存带宽：M5 534 GB/s vs Spark 250 GB/s；大块预填充按稠密矩阵算力峰值：M5 64.4 TFLOPS）"
        if zh
        else "100% = Zero-Bubble Physical Silicon Ceiling (Decode vs. Sustained DRAM BW: M5 534 GB/s, Spark 250 GB/s; Prefill vs. 64.4 TFLOPS MPP)"
    )
    out = svg_header(W, H, title, subtitle)
    a = out.append

    a('<rect x="20" y="74" width="756" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    a('<rect x="792" y="74" width="468" height="446" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

    p1_t = "A. 各典型工况物理极限压榨率 (0% → 100% 硬件屋顶)" if zh else "A. Physical Limit Squeeze by Regime (0% → 100% Ceiling)"
    a(f'<text x="38" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p1_t)}</text>')

    colors = [("#0284c7", "M5 MLX-8bit"), ("#6d28d9", "M5 Full BF16+LL12"), ("#ea580c", "Spark NVFP4")]
    legend_xs = [232, 366, 536]
    for (col, lbl), lx in zip(colors, legend_xs):
        a(f'<rect x="{lx}" y="115" width="11" height="11" rx="2" fill="{col}"/>')
        a(f'<text x="{lx + 16}" y="125" font-family="{FONT}" font-size="11.0" font-weight="600" fill="#1e293b">{lbl}</text>')

    bx0, bx1 = 216, 720
    by0 = 154

    for pct in (0, 25, 50, 75, 100):
        xx = bx0 + pct / 100.0 * (bx1 - bx0)
        col = "#e11d48" if pct == 100 else "#e2e8f0"
        dash = ' stroke-dasharray="5,3"' if pct == 100 else ""
        a(f'<line x1="{xx:.1f}" y1="140" x2="{xx:.1f}" y2="474" stroke="{col}" stroke-width="{1.6 if pct == 100 else 1}"{dash}/>')
        a(f'<text x="{xx:.1f}" y="494" text-anchor="middle" font-family="{MONO}" font-size="11.2" font-weight="{700 if pct == 100 else 500}" fill="{"#be123c" if pct == 100 else "#475569"}">{pct}%</text>')

    regimes = [
        (
            "M=1 单词解码" if zh else "M=1 Single Token",
            rf_q8[1]["verify_util_534_pct"],
            rf_bf[1]["verify_util_534_pct"],
            rf_bw[1]["util_250_pct"],
        ),
        (
            "M=2..4 小树 (Story)" if zh else "M=2..4 Tree (Story)",
            rf_q8[2]["verify_util_534_pct"],
            rf_bf[4]["verify_util_534_pct"],
            rf_bw[4]["util_250_pct"],
        ),
        (
            "M=8 中树 (llm/C1)" if zh else "M=8 Tree (llm/C1)",
            rf_q8[8]["verify_util_534_pct"],
            rf_bf[8]["verify_util_534_pct"],
            rf_bw[8]["util_250_pct"],
        ),
        (
            "M=16 宽树验证" if zh else "M=16 Wide Tree",
            rf_q8[16]["verify_util_534_pct"],
            rf_bf[16]["verify_util_534_pct"],
            rf_bw[16]["util_250_pct"],
        ),
        (
            "M=4096 冷预填充" if zh else "M=4096 Cold Prefill",
            pf_q8["pct_MPP"],
            pf_bf["pct_MPP"],
            None,
        ),
    ]

    for r_idx, (r_lbl, v_q8, v_bf, v_bw) in enumerate(regimes):
        gy = by0 + r_idx * 65
        a(f'<text x="{bx0 - 14}" y="{gy + 23}" text-anchor="end" font-family="{FONT}" font-size="12.2" font-weight="700" fill="#1e293b">{escape(r_lbl)}</text>')
        vals = [(v_q8, "#0284c7"), (v_bf, "#6d28d9")]
        if v_bw is not None:
            vals.append((v_bw, "#ea580c"))
        for b_idx, (val, col) in enumerate(vals):
            by = gy + b_idx * 15
            bw_px = val / 100.0 * (bx1 - bx0)
            a(f'<rect x="{bx0}" y="{by}" width="{bx1 - bx0}" height="11.5" rx="3" fill="#f1f5f9"/>')
            a(f'<rect x="{bx0}" y="{by}" width="{bw_px:.1f}" height="11.5" rx="3" fill="{col}"/>')
            a(f'<text x="{bx0 + bw_px + 6:.1f}" y="{by + 10.0}" {HALO} font-family="{MONO}" font-size="10.4" font-weight="700" fill="{col}">{val:.1f}%</text>')

    # --- Panel B: Crisp Precision & Silicon Ceiling Card ---
    p2_t = "B. 三档精度本质与剩余物理差距拆解" if zh else "B. Precision Tiers & Remaining Gap Breakdown"
    a(f'<text x="810" y="101" font-family="{FONT}" font-size="14.2" font-weight="700" fill="#0f172a">{escape(p2_t)}</text>')

    cards = (
        [
            (
                "#0284c7",
                "#f0f9ff",
                "1. M5 Max · MLX-8bit (Q8_G64, 8.50 bit/w)",
                [
                    "Apple 官方/生态最优高吞吐档：每 64 权重 256 个量化级，",
                    "量化粒度比 4-bit (16 级) 细 16×，保留 BF16 KV 精度。",
                    "小步宽已压榨至 534 GB/s 极限 83.7%–85.1% (单流 181 tok/s)。",
                ],
            ),
            (
                "#ea580c",
                "#fff7ed",
                "2. Spark GB10B · NVFP4 (~4.50 bit/w)",
                [
                    "Blackwell 硬件原生最优低比特档：4-bit e2m1 + 每 16 权重",
                    "FP8 微缩放，由 sm_121a FP4 Tensor Core 硬件直乘（零解包）。",
                    "M=1..16 全程压榨至 250 GB/s 持续带宽极限的 90.3%–94.1%。",
                ],
            ),
            (
                "#6d28d9",
                "#f5f3ff",
                "3. M5 Max · Full BF16 + LL12 (~12.14 bit/w)",
                [
                    "100% 逐位无损母本档（32.2B 词 0-bit 误差）：单步压榨至",
                    "534 GB/s 极限 79.7%–85.7% (Story 102.8 tok/s 追平 4-bit)。",
                    "剩余 ~15% 来自 40 层串行同步；预填充受 30 层 GDN 串行递推限制。",
                ],
            ),
        ]
        if zh
        else [
            (
                "#0284c7",
                "#f0f9ff",
                "1. M5 Max · MLX-8bit (Q8_G64, 8.50 bit/w)",
                [
                    "Best Apple-native practical tier: 256 affine levels per 64",
                    "weights (16× finer than 4-bit) + full BF16 KV cache.",
                    "Squeezes 83.7%–85.1% of 534 GB/s UMA limit (181 tok/s C=1).",
                ],
            ),
            (
                "#ea580c",
                "#fff7ed",
                "2. Spark GB10B · NVFP4 (~4.50 bit/w)",
                [
                    "Blackwell flagship native low-bit tier: 4-bit e2m1 + FP8",
                    "micro-scale/16 weights on sm_121a FP4 Tensor Cores (0 unpack).",
                    "Sustains 90.3%–94.1% of 250 GB/s DRAM limit across M=1..16.",
                ],
            ),
            (
                "#6d28d9",
                "#f5f3ff",
                "3. M5 Max · Full BF16 + LL12 (~12.14 bit/w)",
                [
                    "100% 0-bit lossless BF16 master: squeezes 79.7%–85.7% of",
                    "534 GB/s limit (Story 102.8 tok/s matches 4-bit Spark).",
                    "~15% gap = 40-layer barriers; prefill = 30-layer GDN recurrence.",
                ],
            ),
        ]
    )

    cy = 120
    for col, bg, head, lines in cards:
        ch = 40 + len(lines) * 18
        a(f'<rect x="810" y="{cy}" width="432" height="{ch}" rx="8" fill="{bg}" stroke="{col}" stroke-opacity="0.35" stroke-width="1.2"/>')
        a(f'<text x="824" y="{cy + 22}" font-family="{FONT}" font-size="12.0" font-weight="700" fill="{col}">{escape(head)}</text>')
        for li, ln in enumerate(lines):
            a(f'<text x="824" y="{cy + 43 + li * 18}" font-family="{FONT}" font-size="10.8" fill="#334155">{escape(ln)}</text>')
        cy += ch + 16

    a("</svg>\n")
    return "\n".join(out)


def main() -> None:
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("roofline-q8-vs-nvfp4", build_q8_vs_nvfp4),
        ("roofline-bf16-lossless", build_bf16_lossless),
        ("roofline-squeeze", build_squeeze),
    ]
    for stem, fn in specs:
        for lang in ("en", "zh"):
            p = ASSETS_DIR / f"{stem}-{lang}.svg"
            p.write_text(fn(lang, comp), encoding="utf-8")
            print(f"Wrote {p.relative_to(ROOT)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
