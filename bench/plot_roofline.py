#!/usr/bin/env python3
"""Generate bilingual (English & Chinese) cross-architecture Physical Roofline SVGs.

Reads authoritative benchmark & hardware roofline JSONs from `bench/results/m5_max_128g_final/`
to render light-card vector charts compatible with GitHub Light & Dark modes:
  - docs/assets/roofline-en.svg
  - docs/assets/roofline-zh.svg

Panel A: Single-stream verify latency vs. speculative width M=1..16 (Apple M5 Max MLX-8bit &
         Full BF16+LL12 against 534/546 GB/s UMA floors vs. NVIDIA Blackwell GB10B Zero-CUDA
         Direct NVFP4 against 250/273 GB/s LPDDR5X floor, plus live HTTP workload points).
Panel B: End-to-end aggregate throughput scaling across C=1, 2, 4, 8, 16 concurrent streams
         (superfast Direct-M5 MLX-8bit, Full BF16+LL12, oMLX 0.8.5, and RTX Spark Zero-CUDA
         Direct NVFP4 reference, plus C=1 Code Rename peak callout).
"""
from __future__ import annotations

from html import escape
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMP_JSON = ROOT / "bench" / "results" / "m5_max_128g_final" / "comparison.json"
ASSETS_DIR = ROOT / "docs" / "assets"


def build_svg(lang: str, comp: dict) -> str:
    zh = lang == "zh"
    font = (
        "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', "
        "'Hiragino Sans GB', 'Noto Sans CJK SC', 'Microsoft YaHei', sans-serif"
    )
    mono = "'JetBrains Mono', 'SFMono-Regular', Consolas, 'Liberation Mono', monospace"
    halo = 'paint-order="stroke" stroke="#ffffff" stroke-width="3.8" stroke-linejoin="round"'

    rf_q8 = comp["roofline"]["m5_q8"]["verify_l128"]
    rf_bf = comp["roofline"]["m5_bf16"]["verify_l128"]
    rf_bw = comp["roofline"]["blackwell_nvfp4"]["verify"]

    sys_q8 = comp["systems"]["m5_q8_dflash2"]
    sys_bf = comp["systems"]["m5_bf16_dflash2"]
    sys_omlx = comp["systems"]["omlx_bf16_mtp"]
    sys_bw = comp["systems"]["blackwell_direct_nvfp4"]

    m_pts = [r["M"] for r in rf_q8]
    q8_gb = [r["verify_GB"] for r in rf_q8]
    bf_gb = [r["verify_GB"] for r in rf_bf]

    q8_floor_546 = [r["verify_floor_546_ms"] for r in rf_q8]
    q8_floor_534 = [r["verify_floor_534_ms"] for r in rf_q8]
    q8_gpu_ms = [r["verify_gpu_ms"] for r in rf_q8]

    bf_floor_546 = [r["verify_floor_546_ms"] for r in rf_bf]
    bf_floor_534 = [r["verify_floor_534_ms"] for r in rf_bf]
    bf_gpu_ms = [r["verify_gpu_ms"] for r in rf_bf]

    bw_floor_273 = [r["floor_273_ms"] for r in rf_bw]
    bw_floor_250 = [r["floor_250_ms"] for r in rf_bw]
    bw_meas_ms = [r["measured_ms"] for r in rf_bw]

    c_vals = [1, 2, 4, 8, 16]
    e2e_q8 = [sys_q8[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    e2e_bf = [sys_bf[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    e2e_bw = [sys_bw[f"llm/C{c}"]["e2e_tps"] for c in c_vals]
    c_omlx = [1, 2, 4, 8]
    e2e_omlx = [sys_omlx[f"llm/C{c}"]["e2e_tps"] for c in c_omlx]

    W, H = 1380, 636

    ax1_x0, ax1_x1 = 82, 656
    ax1_y0, ax1_y1 = 128, 488
    m_min, m_max = 1.0, 16.0
    y1_min, y1_max = 5.0, 35.0

    def x1(m: float) -> float:
        return ax1_x0 + (m - m_min) / (m_max - m_min) * (ax1_x1 - ax1_x0)

    def y1(ms: float) -> float:
        return ax1_y1 - (ms - y1_min) / (y1_max - y1_min) * (ax1_y1 - ax1_y0)

    ax2_x0, ax2_x1 = 758, 1336
    ax2_y0, ax2_y1 = 128, 488
    y2_min, y2_max = 0.0, 430.0

    def x2(c: float) -> float:
        return ax2_x0 + (math.log2(c) / 4.0) * (ax2_x1 - ax2_x0)

    def y2(tps: float) -> float:
        return ax2_y1 - (tps - y2_min) / (y2_max - y2_min) * (ax2_y1 - ax2_y0)

    def polyline(pts: list[tuple[float, float]]) -> str:
        return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)

    out: list[str] = []
    a = out.append

    title_main = (
        "Apple M5 Max vs Blackwell GB10B 物理屋顶线：单步带宽下界与多流端到端吞吐扩展"
        if zh
        else "Apple M5 Max vs. Blackwell GB10B Physical Roofline: Step-Latency Floors & E2E Scaling"
    )
    subtitle_main = (
        "Qwen4-35B-A3B + DFlash2 · 1M 上下文 · M5 Max (持续 534 / 峰值 546 GB/s UMA, 64.4 TFLOPS BF16 MPP; MLX-8bit & 无损 Full BF16+LL12) vs GB10B (持续 250 / 峰值 273 GB/s, NVFP4)"
        if zh
        else "Qwen4-35B-A3B + DFlash2 · 1M Context · M5 Max (534 Sustained / 546 Peak GB/s UMA, 64.4 TFLOPS BF16 MPP; MLX-8bit & Lossless BF16+LL12) vs. GB10B (250/273 GB/s, NVFP4)"
    )

    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{escape(title_main)}">')
    a("<defs>")
    a('  <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#ffffff"/>')
    a('    <stop offset="100%" stop-color="#f8fafc"/>')
    a("  </linearGradient>")
    a('  <linearGradient id="q8Gap" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#0284c7" stop-opacity="0.10"/>')
    a('    <stop offset="100%" stop-color="#10b981" stop-opacity="0.04"/>')
    a("  </linearGradient>")
    a('  <linearGradient id="bfGap" x1="0" y1="0" x2="0" y2="1">')
    a('    <stop offset="0%" stop-color="#7c3aed" stop-opacity="0.09"/>')
    a('    <stop offset="100%" stop-color="#7c3aed" stop-opacity="0.02"/>')
    a("  </linearGradient>")
    a("</defs>")

    # Outer card & header
    a(f'<rect x="2" y="2" width="{W - 4}" height="{H - 4}" rx="14" fill="url(#bgGrad)" stroke="#cbd5e1" stroke-width="1.5"/>')
    a(f'<text x="28" y="34" font-family="{font}" font-size="18.0" font-weight="700" fill="#0f172a">{escape(title_main)}</text>')
    a(f'<text x="28" y="55" font-family="{font}" font-size="11.0" fill="#475569">{escape(subtitle_main)}</text>')

    # Two inner white cards
    a('<rect x="18" y="70" width="664" height="548" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    a('<rect x="698" y="70" width="664" height="548" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')

    # =========================================================================
    # PANEL A: Single-Step Verify Latency vs Speculative Width M=1..16
    # =========================================================================
    p1_title = (
        "A. 单步验证延迟 vs 投机宽度 M（M5 达 534 GB/s 持续带宽屋顶 83.7%–85.7%）"
        if zh
        else "A. Verify Step Latency vs. Tree Width M (83.7%–85.7% of 534 GB/s M5 UMA Roof)"
    )
    a(f'<text x="34" y="96" font-family="{font}" font-size="13.8" font-weight="700" fill="#0f172a">{escape(p1_title)}</text>')

    for ms_tick in range(5, 36, 5):
        yy = y1(ms_tick)
        a(f'<line x1="{ax1_x0}" y1="{yy:.1f}" x2="{ax1_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax1_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{mono}" font-size="11" fill="#475569">{ms_tick}</text>')

    for m_val, g8, gbf in zip(m_pts, q8_gb, bf_gb):
        xx = x1(m_val)
        a(f'<line x1="{xx:.1f}" y1="{ax1_y0}" x2="{xx:.1f}" y2="{ax1_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax1_y1}" x2="{xx:.1f}" y2="{ax1_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        if m_val in (1, 2, 4, 6, 8, 10, 12, 16):
            lbl_m = f"M={m_val}" if m_val in (1, 4, 8, 12, 16) else f"{m_val}"
            a(f'<text x="{xx:.1f}" y="{ax1_y1 + 17}" text-anchor="middle" font-family="{mono}" font-size="10.5" font-weight="600" fill="#1e293b">{lbl_m}</text>')
        if m_val in (1, 4, 8, 12, 16):
            a(f'<text x="{xx:.1f}" y="{ax1_y1 + 31}" text-anchor="middle" font-family="{mono}" font-size="9.3" font-weight="600" fill="#0369a1">8b:{g8:.1f}G</text>')
            a(f'<text x="{xx:.1f}" y="{ax1_y1 + 43}" text-anchor="middle" font-family="{mono}" font-size="9.3" font-weight="600" fill="#6d28d9">BF:{gbf:.1f}G</text>')

    a(f'<line x1="{ax1_x0}" y1="{ax1_y0}" x2="{ax1_x0}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax1_x0}" y1="{ax1_y1}" x2="{ax1_x1}" y2="{ax1_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y1_axis_lbl = "单步验证耗时 (ms/步，越低越快)" if zh else "Verify Step Latency (ms/step, lower is faster)"
    x1_axis_lbl = (
        "投机验证宽度 M（副标签：8-bit / BF16 LL12 每步 UMA 冷读流量 GB/步）"
        if zh
        else "Speculative Verify Width M (sub-labels: 8-bit / BF16 LL12 UMA traffic GB/step)"
    )
    a(f'<text x="32" y="{(ax1_y0 + ax1_y1) / 2:.1f}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 32 {(ax1_y0 + ax1_y1) / 2:.1f})">{escape(y1_axis_lbl)}</text>')
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="556" text-anchor="middle" font-family="{font}" font-size="11.4" font-weight="600" fill="#334155">{escape(x1_axis_lbl)}</text>')

    pts_q8_546 = [(x1(m), y1(v)) for m, v in zip(m_pts, q8_floor_546)]
    pts_q8_534 = [(x1(m), y1(v)) for m, v in zip(m_pts, q8_floor_534)]
    pts_q8_gpu = [(x1(m), y1(v)) for m, v in zip(m_pts, q8_gpu_ms)]

    pts_bf_546 = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_floor_546)]
    pts_bf_534 = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_floor_534)]
    pts_bf_gpu = [(x1(m), y1(v)) for m, v in zip(m_pts, bf_gpu_ms)]

    pts_bw_273 = [(x1(m), y1(v)) for m, v in zip(m_pts, bw_floor_273)]
    pts_bw_250 = [(x1(m), y1(v)) for m, v in zip(m_pts, bw_floor_250)]
    pts_bw_meas = [(x1(m), y1(v)) for m, v in zip(m_pts, bw_meas_ms)]

    # Shaded roofline bands (M5 8-bit 534..546, M5 BF16 534..546, Spark NVFP4 250..273)
    a(f'<polygon points="{polyline(pts_q8_534 + list(reversed(pts_q8_546)))}" fill="#10b981" fill-opacity="0.22"/>')
    a(f'<polygon points="{polyline(pts_bf_534 + list(reversed(pts_bf_546)))}" fill="#8b5cf6" fill-opacity="0.18"/>')
    a(f'<polygon points="{polyline(pts_bw_250 + list(reversed(pts_bw_273)))}" fill="#f59e0b" fill-opacity="0.18"/>')
    a(f'<polygon points="{polyline(pts_q8_gpu + list(reversed(pts_q8_534)))}" fill="url(#q8Gap)"/>')

    # Floor lines (546/273 peak thin dotted, 534/250 sustained bold dashed)
    a(f'<polyline points="{polyline(pts_q8_546)}" fill="none" stroke="#10b981" stroke-width="1.2" stroke-dasharray="2,3"/>')
    a(f'<polyline points="{polyline(pts_q8_534)}" fill="none" stroke="#059669" stroke-width="2.2" stroke-dasharray="6,4"/>')
    a(f'<polyline points="{polyline(pts_bf_546)}" fill="none" stroke="#a78bfa" stroke-width="1.2" stroke-dasharray="2,3"/>')
    a(f'<polyline points="{polyline(pts_bf_534)}" fill="none" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="6,4"/>')
    a(f'<polyline points="{polyline(pts_bw_273)}" fill="none" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="2,3"/>')
    a(f'<polyline points="{polyline(pts_bw_250)}" fill="none" stroke="#d97706" stroke-width="2.0" stroke-dasharray="4,3"/>')

    # Measured curves
    a(f'<polyline points="{polyline(pts_bw_meas)}" fill="none" stroke="#ea580c" stroke-width="2.5" stroke-dasharray="8,4"/>')
    a(f'<polyline points="{polyline(pts_bf_gpu)}" fill="none" stroke="#6d28d9" stroke-width="2.9"/>')
    a(f'<polyline points="{polyline(pts_q8_gpu)}" fill="none" stroke="#0284c7" stroke-width="3.1"/>')

    for px, py in pts_bw_meas:
        a(f'<polygon points="{px:.1f},{py - 3.8:.1f} {px + 3.6:.1f},{py + 2.8:.1f} {px - 3.6:.1f},{py + 2.8:.1f}" fill="#ffffff" stroke="#ea580c" stroke-width="1.8"/>')
    for px, py in pts_bf_gpu:
        a(f'<rect x="{px - 3.3:.1f}" y="{py - 3.3:.1f}" width="6.6" height="6.6" rx="1.2" fill="#6d28d9" stroke="#ffffff" stroke-width="1.4"/>')
    for px, py in pts_q8_gpu:
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.9" fill="#0284c7" stroke="#ffffff" stroke-width="1.4"/>')

    # Floor right-edge labels (well separated vertically at M=16)
    lbl_q8_f = "M5 8-bit 534/546 GB/s 下界 (11.8ms)" if zh else "M5 8-bit 534/546 GB/s Floor (11.8ms)"
    lbl_bf_f = "M5 BF16 & Spark 下界 (20.5 / 20.3ms)" if zh else "M5 BF16 & Spark Floors (20.5 / 20.3ms)"
    lbl_bw_c = "Spark NVFP4 实测 21.6ms (94%)" if zh else "Spark NVFP4 21.6ms (94%)"
    a(f'<text x="{x1(15.85):.1f}" y="{y1(q8_floor_534[-1]) + 15:.1f}" text-anchor="end" {halo} font-family="{font}" font-size="9.6" font-weight="700" fill="#047857">{escape(lbl_q8_f)}</text>')
    a(f'<text x="{x1(15.85):.1f}" y="{y1(bf_floor_534[-1]) + 19:.1f}" text-anchor="end" {halo} font-family="{font}" font-size="9.5" font-weight="700" fill="#6d28d9">{escape(lbl_bf_f)}</text>')
    a(f'<text x="{x1(15.85):.1f}" y="{y1(bw_meas_ms[-1]) - 7:.1f}" text-anchor="end" {halo} font-family="{font}" font-size="9.7" font-weight="700" fill="#c2410c">{escape(lbl_bw_c)}</text>')

    # Endpoint annotations at M=16 for Q8 & BF16 (Q8 placed in open wedge below blue curve with leader line)
    q8_end_x, q8_end_y = x1(16.0), y1(q8_gpu_ms[-1])
    q8_lbl_y = y1(23.6)
    a(f'<line x1="{q8_end_x:.1f}" y1="{q8_end_y + 5:.1f}" x2="{q8_end_x - 8:.1f}" y2="{q8_lbl_y - 10:.1f}" stroke="#0284c7" stroke-width="1.2" stroke-dasharray="2,2"/>')
    a(f'<text x="{x1(15.9):.1f}" y="{q8_lbl_y:.1f}" text-anchor="end" {halo} font-family="{mono}" font-size="9.7" font-weight="700" fill="#0369a1">M=16: 29.9ms (39.4%)</text>')
    a(f'<text x="{x1(15.45):.1f}" y="{y1(bf_gpu_ms[-1]) - 7:.1f}" text-anchor="end" {halo} font-family="{mono}" font-size="9.7" font-weight="700" fill="#5b21b6">32.7ms (62.8%)</text>')

    # Live HTTP workload diamonds & callouts (non-overlapping positions; legend drawn first below)
    a(f'<rect x="{ax1_x0 + 8}" y="{ax1_y0 + 5}" width="294" height="126" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    leg1 = [
        ("#0284c7", "solid_c", "M5 superfast Direct · MLX-8bit (Q8_G64)" if not zh else "M5 superfast Direct · MLX-8bit 实测"),
        ("#6d28d9", "solid_s", "M5 superfast Direct · Full BF16 + LL12" if not zh else "M5 superfast Direct · Full BF16+LL12 实测"),
        ("#ea580c", "dash_t", "Spark GB10B Zero-CUDA Direct · NVFP4" if not zh else "Spark GB10B Zero-CUDA · NVFP4 实测"),
        ("#059669", "dash", "M5 8-bit 534/546 GB/s UMA Floor" if not zh else "M5 8-bit 534/546 GB/s 带宽物理下界"),
        ("#7c3aed", "dash", "M5 BF16+LL12 534/546 GB/s UMA Floor" if not zh else "M5 BF16+LL12 534/546 GB/s 带宽下界"),
        ("#d97706", "dash", "Spark NVFP4 250/273 GB/s DRAM Floor" if not zh else "Spark NVFP4 250/273 GB/s 带宽下界"),
        ("#be123c", "diamond", "M5 Live HTTP Workloads (Story / llm / sf)" if not zh else "M5 HTTP 实测工况点 (Story / llm / sf)"),
    ]
    for idx, (col, style, text_l) in enumerate(leg1):
        ly = ax1_y0 + 19 + idx * 16.3
        lx = ax1_x0 + 18
        if style == "solid_c":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
            a(f'<circle cx="{lx + 11}" cy="{ly}" r="3.3" fill="{col}"/>')
        elif style == "solid_s":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
            a(f'<rect x="{lx + 8.0}" y="{ly - 3.0}" width="6.0" height="6.0" rx="1" fill="{col}"/>')
        elif style == "dash_t":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.3" stroke-dasharray="6,3"/>')
            a(f'<polygon points="{lx + 11},{ly - 3.5} {lx + 14.3},{ly + 2.6} {lx + 7.7},{ly + 2.6}" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        elif style == "dash":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" stroke="{col}" stroke-width="2.1" stroke-dasharray="5,3"/>')
        else:
            a(f'<polygon points="{lx + 11},{ly - 4.6} {lx + 15.6},{ly} {lx + 11},{ly + 4.6} {lx + 6.4},{ly}" fill="{col}"/>')
        a(f'<text x="{lx + 29}" y="{ly + 3.7}" font-family="{font}" font-size="9.8" font-weight="600" fill="#1e293b">{escape(text_l)}</text>')

    q8_story_ms = sys_q8["sf/story/2"]["ms_per_step"]
    q8_llm_ms = sys_q8["llm/C1"]["ms_per_step"]
    q8_sf_ms = sys_q8["sf/C1"]["ms_per_step"]
    bf_story_ms = sys_bf["sf/story/2"]["ms_per_step"]
    bf_llm_ms = sys_bf["llm/C1"]["ms_per_step"]

    workloads = [
        (
            1.0,
            q8_gpu_ms[0],
            "#0369a1",
            "M=1 8b 8.25ms (83.7%)",
            6,
            15,
            "start",
        ),
        (
            1.0,
            bf_gpu_ms[0],
            "#5b21b6",
            "M=1 BF16 12.05ms (85.7%)",
            6,
            -9,
            "start",
        ),
        (
            4.3,
            q8_story_ms,
            "#be123c",
            f"Story 8b {q8_story_ms:.1f}ms (148 tok/s)",
            7,
            13,
            "start",
        ),
        (
            6.8,
            q8_llm_ms,
            "#be123c",
            f"llm/sf C1 8b {q8_llm_ms:.1f}–{q8_sf_ms:.1f}ms",
            7,
            11,
            "start",
        ),
        (
            5.0,
            bf_story_ms,
            "#9333ea",
            f"Story BF16 {bf_story_ms:.1f}ms (103 tok/s)",
            -95,
            -16,
            "start",
        ),
        (
            11.0,
            bf_llm_ms,
            "#9333ea",
            f"llm/C1 BF16 {bf_llm_ms:.1f}ms (72%)",
            -12,
            -14,
            "middle",
        ),
    ]
    for mw, m_ms, col, lbl, dx, dy, anc in workloads:
        wx, wy = x1(mw), y1(m_ms)
        a(
            f'<polygon points="{wx:.1f},{wy - 5.2:.1f} {wx + 5.2:.1f},{wy:.1f} '
            f'{wx:.1f},{wy + 5.2:.1f} {wx - 5.2:.1f},{wy:.1f}" '
            f'fill="{col}" stroke="#ffffff" stroke-width="1.3"/>'
        )
        a(
            f'<text x="{wx + dx:.1f}" y="{wy + dy:.1f}" text-anchor="{anc}" {halo} '
            f'font-family="{font}" font-size="9.8" font-weight="700" fill="{col}">{escape(lbl)}</text>'
        )

    note1 = (
        "M≤8 时 M5 534 GB/s (2.14× 带宽) 压过 8.5 vs 4.5 bit 权重体积比；M≥10 时 GB10B 原生 FP4 Tensor Core 反超 0-ULP 向量核"
        if zh
        else "At M≤8, M5 534 GB/s (2.14× BW) overcomes 8.5 vs 4.5 bit/w; at M≥10, GB10B native FP4 Tensor Cores overtake 0-ULP vector MoE"
    )
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="582" text-anchor="middle" font-family="{font}" font-size="9.4" fill="#475569">{escape(note1)}</text>')
    note1b = (
        "127.5K 冷预填充 (M=4096 转算力受限)：M5 8-bit 2,863 / BF16 2,844 tok/s (64.4 TFLOPS MPP) vs oMLX 2,051 / Spark 3,390 tok/s"
        if zh
        else "127.5K Cold Prefill (M=4096 compute-bound): M5 8-bit 2,863 / BF16 2,844 tok/s (64.4 TFLOPS MPP) vs. oMLX 2,051 / Spark 3,390"
    )
    a(f'<text x="{(ax1_x0 + ax1_x1) / 2:.1f}" y="599" text-anchor="middle" font-family="{font}" font-size="9.4" fill="#64748b">{escape(note1b)}</text>')

    # =========================================================================
    # PANEL B: E2E Throughput Scaling Across Concurrency C=1..16 (log2 scale)
    # =========================================================================
    p2_title = (
        "B. 端到端吞吐扩展曲线 C=1..16（llm 标准套件，对比 oMLX 与 RTX Spark）"
        if zh
        else "B. E2E Throughput Scaling C=1..16 (Standard llm Suite vs. oMLX & RTX Spark)"
    )
    a(f'<text x="714" y="96" font-family="{font}" font-size="13.8" font-weight="700" fill="#0f172a">{escape(p2_title)}</text>')

    for tps_tick in range(0, 401, 50):
        yy = y2(tps_tick)
        a(f'<line x1="{ax2_x0}" y1="{yy:.1f}" x2="{ax2_x1}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        a(f'<text x="{ax2_x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="{mono}" font-size="11" fill="#475569">{tps_tick}</text>')

    for cv in c_vals:
        xx = x2(cv)
        a(f'<line x1="{xx:.1f}" y1="{ax2_y0}" x2="{xx:.1f}" y2="{ax2_y1}" stroke="#f1f5f9" stroke-width="1"/>')
        a(f'<line x1="{xx:.1f}" y1="{ax2_y1}" x2="{xx:.1f}" y2="{ax2_y1 + 5}" stroke="#94a3b8" stroke-width="1"/>')
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 19}" text-anchor="middle" font-family="{mono}" font-size="11" font-weight="600" fill="#1e293b">C={cv}</text>')
        # Sub-label median TTFT for M5 8-bit & BF16
        t8 = sys_q8[f"llm/C{cv}"]["median_ttft_ms"]
        tbf = sys_bf[f"llm/C{cv}"]["median_ttft_ms"]
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 33}" text-anchor="middle" font-family="{mono}" font-size="9.2" fill="#0369a1">{t8:.0f}ms</text>')
        a(f'<text x="{xx:.1f}" y="{ax2_y1 + 45}" text-anchor="middle" font-family="{mono}" font-size="9.2" fill="#6d28d9">{tbf:.0f}ms</text>')

    a(f'<line x1="{ax2_x0}" y1="{ax2_y0}" x2="{ax2_x0}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')
    a(f'<line x1="{ax2_x0}" y1="{ax2_y1}" x2="{ax2_x1}" y2="{ax2_y1}" stroke="#64748b" stroke-width="1.3"/>')

    y2_axis_lbl = "整批端到端出字吞吐 E2E (tok/s，越高越快)" if zh else "Aggregate E2E Throughput (tok/s, higher is faster)"
    x2_axis_lbl = (
        "并发流数 C（log2 等距；副标签为 M5 8-bit / BF16 中位 TTFT ms）"
        if zh
        else "Concurrent Streams C (log2 scale; sub-labels show M5 8-bit / BF16 median TTFT)"
    )
    a(f'<text x="712" y="{(ax2_y0 + ax2_y1) / 2:.1f}" text-anchor="middle" font-family="{font}" font-size="11.5" font-weight="600" fill="#334155" transform="rotate(-90 712 {(ax2_y0 + ax2_y1) / 2:.1f})">{escape(y2_axis_lbl)}</text>')
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="556" text-anchor="middle" font-family="{font}" font-size="11.4" font-weight="600" fill="#334155">{escape(x2_axis_lbl)}</text>')

    # Top Code Rename Peak Badge inside Panel B (y=134..158 -> above 395 tok/s, clear of all points except C=16 at x=1336 where y(378.8)=170.9!)
    q8_cr1 = sys_q8["sf/code/1"]["e2e_tps"]
    q8_cr2 = sys_q8["sf/code/2"]["e2e_tps"]
    bf_cr1 = sys_bf["sf/code/1"]["e2e_tps"]
    bf_cr2 = sys_bf["sf/code/2"]["e2e_tps"]
    bw_cr2 = sys_bw["sf/code/2"]["e2e_tps"]
    cr_badge = (
        f"↑ C=1 Code Rename 峰值 (M>16)：M5 8-bit {q8_cr1:.0f}/{q8_cr2:.0f} · BF16 {bf_cr1:.0f}/{bf_cr2:.0f} · Spark {bw_cr2:.0f} tok/s"
        if zh
        else f"↑ C=1 Code Rename (M>16): M5 8-bit {q8_cr1:.0f}/{q8_cr2:.0f} · BF16 {bf_cr1:.0f}/{bf_cr2:.0f} · Spark {bw_cr2:.0f} tok/s"
    )
    a(f'<rect x="{ax2_x0 + 8}" y="{ax2_y0 + 5}" width="466" height="23" rx="5" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>')
    a(f'<text x="{ax2_x0 + 16}" y="{ax2_y0 + 20.5}" font-family="{font}" font-size="9.7" font-weight="700" fill="#065f46">{escape(cr_badge)}</text>')

    # Legend Box Panel B drawn BEFORE curves/labels so no label is ever masked
    a(f'<rect x="{ax2_x0 + 8}" y="{ax2_y0 + 35}" width="254" height="78" rx="7" fill="#ffffff" fill-opacity="0.96" stroke="#cbd5e1" stroke-width="1"/>')
    leg2 = [
        ("#0284c7", "solid_c", "M5 superfast Direct (MLX-8bit)"),
        ("#6d28d9", "solid_s", "M5 superfast Direct (Full BF16 + LL12)"),
        ("#ea580c", "dash_t", "RTX Spark Zero-CUDA Direct (NVFP4)"),
        ("#64748b", "dash_o", "M5 oMLX 0.8.5 (Full BF16 MTP=1, C≤8)"),
    ]
    for idx, (col, style, text_l) in enumerate(leg2):
        ly = ax2_y0 + 50 + idx * 16.5
        lx = ax2_x0 + 16
        if style == "solid_c":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="3.0"/>')
            a(f'<circle cx="{lx + 10}" cy="{ly}" r="3.4" fill="{col}"/>')
        elif style == "solid_s":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="2.8"/>')
            a(f'<rect x="{lx + 7.0}" y="{ly - 3.0}" width="6.0" height="6.0" rx="1" fill="{col}"/>')
        elif style == "dash_t":
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="2.3" stroke-dasharray="6,3"/>')
            a(f'<polygon points="{lx + 10},{ly - 3.5} {lx + 13.3},{ly + 2.6} {lx + 6.7},{ly + 2.6}" fill="#ffffff" stroke="{col}" stroke-width="1.6"/>')
        else:
            a(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="2.1" stroke-dasharray="4,3"/>')
            a(f'<circle cx="{lx + 10}" cy="{ly}" r="3.0" fill="#ffffff" stroke="{col}" stroke-width="1.7"/>')
        a(f'<text x="{lx + 26}" y="{ly + 3.6}" font-family="{font}" font-size="9.7" font-weight="600" fill="#1e293b">{escape(text_l)}</text>')

    pts2_omlx = [(x2(c), y2(v)) for c, v in zip(c_omlx, e2e_omlx)]
    pts2_bf = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_bf)]
    pts2_bw = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_bw)]
    pts2_q8 = [(x2(c), y2(v)) for c, v in zip(c_vals, e2e_q8)]

    a(f'<polyline points="{polyline(pts2_omlx)}" fill="none" stroke="#64748b" stroke-width="2.2" stroke-dasharray="4,3"/>')
    a(f'<polyline points="{polyline(pts2_bw)}" fill="none" stroke="#ea580c" stroke-width="2.5" stroke-dasharray="8,4"/>')
    a(f'<polyline points="{polyline(pts2_bf)}" fill="none" stroke="#6d28d9" stroke-width="2.9"/>')
    a(f'<polyline points="{polyline(pts2_q8)}" fill="none" stroke="#0284c7" stroke-width="3.2"/>')

    # Markers + staggered value labels (zero overlap!)
    for c, (px, py), val in zip(c_omlx, pts2_omlx, e2e_omlx):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.2" fill="#ffffff" stroke="#64748b" stroke-width="1.8"/>')
        anc = "start" if c == 1 else "middle"
        dx = 6 if c == 1 else 0
        a(f'<text x="{px + dx:.1f}" y="{py + 15:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="9.8" font-weight="600" fill="#475569">{val:.1f}</text>')

    for c, (px, py), val in zip(c_vals, pts2_bf, e2e_bf):
        a(f'<rect x="{px - 3.4:.1f}" y="{py - 3.4:.1f}" width="6.8" height="6.8" rx="1.2" fill="#6d28d9" stroke="#ffffff" stroke-width="1.4"/>')
        anc = "start" if c == 1 else ("end" if c == 16 else "middle")
        dx = 7 if c == 1 else (-7 if c == 16 else 0)
        dy = 15 if c in (2, 4, 8) else (4 if c == 1 else -9)
        lbl = f"{val:.1f} (4.85×)" if c == 16 else f"{val:.1f}"
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.1" font-weight="700" fill="#5b21b6">{lbl}</text>')

    bw_offsets = {
        1: (7, 5, "start"),
        2: (0, -10, "middle"),
        4: (8, -7, "start"),
        8: (4, 16, "middle"),
        16: (-4, 19, "end"),
    }
    for c, (px, py), val in zip(c_vals, pts2_bw, e2e_bw):
        a(f'<polygon points="{px:.1f},{py - 4.0:.1f} {px + 3.8:.1f},{py + 3.0:.1f} {px - 3.8:.1f},{py + 3.0:.1f}" fill="#ffffff" stroke="#ea580c" stroke-width="1.8"/>')
        dx, dy, anc = bw_offsets[c]
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.0" font-weight="700" fill="#c2410c">{val:.1f}</text>')

    q8_offsets = {
        1: (7, -8, "start"),
        2: (0, 15, "middle"),
        4: (4, 14, "middle"),
        8: (-4, -10, "middle"),
        16: (-8, -8, "end"),
    }
    for c, (px, py), val in zip(c_vals, pts2_q8, e2e_q8):
        a(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="#0284c7" stroke="#ffffff" stroke-width="1.5"/>')
        dx, dy, anc = q8_offsets[c]
        lbl = f"{val:.1f} (6.27×)" if c == 16 else f"{val:.1f}"
        a(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anc}" {halo} font-family="{mono}" font-size="10.3" font-weight="700" fill="#0369a1">{lbl}</text>')

    note2 = (
        "打包短预填充 + 合并 GDN/QSA 访存：M5 8-bit 在 C=1/8/16 超 Spark NVFP4；无损 BF16+LL12 达 oMLX C=8 峰值 4.85×"
        if zh
        else "Packed short prefill + coalesced GDN/QSA: M5 8-bit tops Spark NVFP4 at C=1/8/16; lossless BF16+LL12 hits 4.85× oMLX C=8"
    )
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="582" text-anchor="middle" font-family="{font}" font-size="9.9" fill="#475569">{escape(note2)}</text>')
    note2b = (
        "sf 多流套件同样领先：M5 8-bit C=1/2/4/8/16 达 133.9 / 156.3 / 217.6 / 257.4 / 323.8 tok/s（BF16 达 96.8 → 251.7 tok/s）"
        if zh
        else "Mixed CN/EN sf suite: M5 8-bit C=1/2/4/8/16 hits 133.9 / 156.3 / 217.6 / 257.4 / 323.8 tok/s (BF16: 96.8 → 251.7 tok/s)"
    )
    a(f'<text x="{(ax2_x0 + ax2_x1) / 2:.1f}" y="599" text-anchor="middle" font-family="{font}" font-size="9.8" fill="#64748b">{escape(note2b)}</text>')

    a("</svg>\n")
    return "\n".join(out)


def main() -> None:
    comp = json.loads(COMP_JSON.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "zh"):
        out_p = ASSETS_DIR / f"roofline-{lang}.svg"
        out_p.write_text(build_svg(lang, comp), encoding="utf-8")
        print(f"Wrote {out_p.relative_to(ROOT)} ({out_p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
