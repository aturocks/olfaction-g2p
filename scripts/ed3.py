"""Extended Data Figure 3: Chondrichthyes phylogenetic shift sensitivity, amniote vs teleost BM variance inversion, teleost bootstraps, and dogfish histology."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: E402
    BLUE,
    DIM,
    GOLD,
    GRID,
    INK,
    MUTED,
    PALE_TEAL,
    PEACH,
    PURPLE,
    ROOT,
    RUST,
    STRIPE,
    TEAL,
    RESULTS_DIR,
    DATA_DIR,
    WHITE,
    audit_and_save,
    hrule,
    init_style,
    mm_ax,
    new_figure,
    panel_head,
    style_ax,
    tint,
)

W_MM = 180.0
H_MM = 236.0


def tx(
    canvas: plt.Axes,
    x: float,
    y: float,
    s: str,
    sz: float = 6.75,
    c: str = INK,
    ha: str = "left",
    va: str = "center",
    bold: bool = False,
    italic: bool = False,
    rot: float = 0.0,
    z: int = 15,
):
    return canvas.text(
        x,
        y,
        str(s),
        fontsize=sz,
        color=c,
        ha=ha,
        va=va,
        fontweight="bold" if bold else "normal",
        style="italic" if italic else "normal",
        rotation=rot,
        zorder=z,
    )


def ln(
    canvas: plt.Axes,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    c: str = GRID,
    lw: float = 0.45,
    ls: str = "-",
    z: int = 2,
) -> None:
    canvas.plot(
        [x0, x1], [y0, y1], color=c, lw=lw, ls=ls, zorder=z, solid_capstyle="round"
    )


def rect(
    canvas: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    c: str,
    z: int = 1,
    ec: str = "none",
    lw: float = 0.0,
) -> None:
    canvas.add_patch(Rectangle((x, y), w, h, fc=c, ec=ec, lw=lw, zorder=z))


def dot(
    canvas: plt.Axes,
    x,
    y,
    c: str,
    s: float = 12.0,
    m: str = "o",
    ec: str = WHITE,
    lw: float = 0.4,
    z: int = 7,
    alpha: float = 1.0,
) -> None:
    canvas.scatter(
        x,
        y,
        marker=m,
        s=s,
        facecolors=c,
        edgecolors=ec,
        linewidths=lw,
        zorder=z,
        alpha=alpha,
    )


def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "—"
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10.0**exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return f"{mant:.1f}×10$^{{{exp}}}$"
    if p < 0.01:
        return f"{p:.4f}" if p < 0.00995 else "0.010"
    if p < 0.10:
        return f"{p:.3f}"
    return f"{p:.2f}"


# Panel a: Stem-shift P-values across phylogenetic models
def draw_panel_a(canvas: plt.Axes, shift_df: pd.DataFrame, report: dict) -> dict:
    panel_head(
        canvas,
        2.0,
        2.5,
        "a",
        "Cartilaginous fish receptor shifts hold across models",
        "Stem-shift P-values: aquatic BM, pan-vertebrate ML-λ, OU + nugget, BUSCO ≥ 90%",
    )

    endpoints = [
        ("log1p_OR", "Intact OR count", "down"),
        ("clr_OLR_OR", "Log-ratio OR share", "down"),
        ("logit_OR_share", "Logit OR share", "down"),
        ("log_OR_V2R", "Log OR / V2R ratio", "down"),
        ("log1p_V2R", "Intact V2R count (null)", "null"),
        ("v2r_of_or_v2r", "V2R / (OR + V2R)", "up"),
    ]
    col_specs = [
        ("Aquatic BM", "n = 422", 47.0),
        ("Pan-vert. ML-λ", "n = 1,317", 65.5),
        ("OU + nugget", "n = 1,317", 84.5),
        ("BUSCO ≥ 90%", "n = 1,092", 103.5),
    ]

    # Column headers
    tx(canvas, 2.6, 15.8, "Receptor endpoint", sz=6.65, c=DIM, bold=True)
    for title_top, sub_n, cx in col_specs:
        tx(canvas, cx, 14.8, title_top, sz=6.55, c=INK, ha="center", bold=True)
        tx(canvas, cx, 18.2, f"({sub_n})", sz=6.25, c=DIM, ha="center")
    ln(canvas, 2.0, 20.6, 112.5, 20.6, DIM, lw=0.65, z=3)

    ou_nug = report["ou_plus_nugget_diagnostic_busco85"]

    y0 = 25.0
    step = 7.4
    p_checks = {}

    for i, (ep_key, ep_label, kind) in enumerate(endpoints):
        y = y0 + i * step

        # Row tint bands
        if kind == "null":
            rect(canvas, 2.0, y - 3.5, 110.5, 7.0, STRIPE, z=0)
            ln(canvas, 2.0, y - 3.55, 112.5, y - 3.55, GRID, lw=0.75, z=3)
            ln(canvas, 2.0, y + 3.55, 112.5, y + 3.55, GRID, lw=0.75, z=3)
        elif kind == "up":
            rect(canvas, 2.0, y - 3.5, 110.5, 7.0, PALE_TEAL, z=0)
        elif i == 0:
            rect(canvas, 2.0, y - 3.5, 110.5, 7.0, PEACH, z=0)
        elif i % 2 == 1:
            rect(canvas, 2.0, y - 3.5, 110.5, 7.0, "#FAFBFC", z=0)

        tx(
            canvas,
            2.6,
            y,
            ep_label,
            sz=6.75,
            c=RUST if i == 0 else (TEAL if kind == "up" else (DIM if kind == "null" else INK)),
            bold=(i == 0 or kind == "up"),
        )

        r_aq = shift_df[(shift_df["subset"] == "RayFins_BUSCO85") & (shift_df["endpoint"] == ep_key)].iloc[0]
        r_b85 = shift_df[(shift_df["subset"] == "BUSCO85") & (shift_df["endpoint"] == ep_key)].iloc[0]
        r_b90 = shift_df[(shift_df["subset"] == "BUSCO90") & (shift_df["endpoint"] == ep_key)].iloc[0]

        p_aq = float(r_aq["p_lrt_bm_shift"])
        p_ml85 = float(r_b85["p_lrt_ml_lam_shift"])
        is_ou_fallback = ep_key not in ou_nug
        p_ou = float(ou_nug[ep_key]["p_lrt"]) if not is_ou_fallback else float(r_b85["p_lrt_ou_shift"])
        p_ml90 = float(r_b90["p_lrt_ml_lam_shift"])
        p_checks[ep_key] = [round(p_aq, 6), round(p_ml85, 6), round(p_ou, 8), round(p_ml90, 6)]

        for j, (pv, (_, _, cx)) in enumerate(zip([p_aq, p_ml85, p_ou, p_ml90], col_specs)):
            sig = pv < 0.05
            # Draw symbol slightly left of cell center, exact P-value right-aligned cleanly inside cell
            sym_x = cx - 6.6
            txt_x = cx - 4.4
            if kind == "null":
                dot(canvas, sym_x, y, WHITE, s=16, m="o", ec=MUTED, lw=0.85, z=6)
                tcol = DIM
            elif kind == "up":
                dot(canvas, sym_x, y, TEAL if sig else WHITE, s=22, m="^", ec=TEAL, lw=0.8, z=6)
                tcol = INK if sig else DIM
            else:
                if sig:
                    dot(canvas, sym_x, y, RUST, s=22, m="v", ec=WHITE, lw=0.4, z=6)
                    tcol = INK
                else:
                    dot(canvas, sym_x, y, WHITE, s=16, m="o", ec=RUST if pv < 0.10 else MUTED, lw=0.85, z=6)
                    tcol = DIM

            ptxt = fmt_p(pv) + ("†" if (j == 2 and is_ou_fallback) else "")
            tx(canvas, txt_x, y, ptxt, sz=6.45, c=tcol, ha="left", bold=sig)

    # Bottom rule & legend footer
    ln(canvas, 2.0, 66.2, 112.5, 66.2, GRID, lw=0.65, z=3)
    dot(canvas, 3.2, 70.0, RUST, s=18, m="v", ec=WHITE, lw=0.4)
    tx(canvas, 5.2, 70.0, "Lower in sharks (P < 0.05)", sz=6.35, c=DIM)
    dot(canvas, 39.2, 70.0, TEAL, s=18, m="^", ec=WHITE, lw=0.4)
    tx(canvas, 41.2, 70.0, "Higher (P < 0.05)", sz=6.35, c=DIM)
    dot(canvas, 66.8, 70.0, WHITE, s=15, m="o", ec=MUTED, lw=0.85)
    tx(canvas, 68.8, 70.0, "P ≥ 0.05", sz=6.35, c=DIM)
    tx(canvas, 84.5, 70.0, "† OU2 model (null)", sz=6.35, c=DIM)

    return {"panel_a_p_values": p_checks}


# Panel b: Amniotes invert Brownian variance by 45.6x
def draw_panel_b(fig: plt.Figure, canvas: plt.Axes, report: dict) -> dict:
    panel_head(
        canvas,
        118.0,
        2.5,
        "b",
        "Amniotes invert BM rate by 45.6×",
        "Evolutionary rate σ² (BUSCO ≥ 85%)",
    )

    var_audit = report["bm_variance_heteroskedasticity_audit_busco85"]
    am_b = float(var_audit["Amniota_BUSCO85"]["v2r_of_or_v2r"]["bm_sigma2_reml"])
    ac_b = float(var_audit["Actinopterygii_BUSCO85"]["v2r_of_or_v2r"]["bm_sigma2_reml"])
    am_u = float(var_audit["Amniota_BUSCO85"]["log_OR_V2R"]["bm_sigma2_reml"])
    ac_u = float(var_audit["Actinopterygii_BUSCO85"]["log_OR_V2R"]["bm_sigma2_reml"])
    inv_tot = float(var_audit["variance_inversion_summary"]["total_variance_ratio_inversion"])

    # Legend strip
    rect(canvas, 119.5, 13.0, 3.0, 2.2, GOLD, z=5)
    tx(canvas, 123.4, 14.1, "Amniotes (877)", sz=6.4, c=DIM)
    rect(canvas, 147.8, 13.0, 3.0, 2.2, BLUE, z=5)
    tx(canvas, 151.7, 14.1, "Teleosts (413)", sz=6.4, c=DIM)

    ax = mm_ax(fig, 129.0, 19.2, 48.2, 39.0, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax, grid_axis="y")

    xg = np.array([0.0, 1.25])
    bw = 0.38
    ax.bar(xg - bw / 2, [am_b, am_u], width=bw, color=GOLD, edgecolor=WHITE, lw=0.6, zorder=3)
    ax.bar(xg + bw / 2, [ac_b, ac_u], width=bw, color=BLUE, edgecolor=WHITE, lw=0.6, zorder=3)

    ax.set_yscale("log")
    ax.set_ylim(0.005, 560.0)
    ax.set_yticks([0.01, 0.1, 1.0, 10.0, 100.0])
    ax.set_yticklabels(["0.01", "0.1", "1", "10", "100"], fontsize=6.5)
    ax.set_xlim(-0.55, 1.80)
    ax.set_xticks(xg)
    ax.set_xticklabels(["Bounded\nV2R share", "Unbounded\nOR / V2R ratio"], fontsize=6.6, color=INK)
    ax.set_ylabel("Brownian rate σ² (REML)", fontsize=6.9, labelpad=2.0)

    # Direct values above each bar
    ax.text(xg[0] - bw / 2, am_b * 1.22, f"{am_b:.3f}", fontsize=6.25, color=DIM, ha="center", va="bottom")
    ax.text(xg[0] + bw / 2, ac_b * 1.22, f"{ac_b:.3f}", fontsize=6.25, color=BLUE, ha="center", va="bottom", fontweight="bold")
    ax.text(xg[1] - bw / 2, am_u * 1.20, f"{am_u:.1f}", fontsize=6.25, color=RUST, ha="center", va="bottom", fontweight="bold")
    ax.text(xg[1] + bw / 2, ac_u * 1.22, f"{ac_u:.2f}", fontsize=6.25, color=BLUE, ha="center", va="bottom")

    # Ratio callout brackets
    ax.plot([xg[0] - bw / 2, xg[0] + bw / 2], [0.42, 0.42], color=DIM, lw=0.75)
    ax.text(xg[0], 0.56, "4.9× lower\nin amniotes", fontsize=6.35, fontweight="bold", color=INK, ha="center", va="bottom", linespacing=1.08)

    ax.plot([xg[1] - bw / 2, xg[1] + bw / 2], [92.0, 92.0], color=RUST, lw=0.75)
    ax.text(xg[1], 118.0, "9.3× higher\nin amniotes", fontsize=6.35, fontweight="bold", color=RUST, ha="center", va="bottom", linespacing=1.08)

    tx(canvas, 118.4, 70.0, "4.9× × 9.3× = 45.6× rate flip → aquatic BM is unbiased.", sz=6.3, c=DIM)

    return {"panel_b_variance_inversion": round(inv_tot, 2)}


# Panel c: Prediction accuracy within ray-finned fishes (n = 84)
def draw_panel_c(canvas: plt.Axes, report: dict) -> dict:
    panel_head(
        canvas,
        2.0,
        79.2,
        "c",
        "Prediction accuracy within ray-finned fishes (n = 84)",
        "Leave-one-out error reduction and 95% order-bootstrap CI (30 orders)",
    )

    boot = report["ray_fin_order_bootstrap"]["ray_busco85_intree_n84"]
    rows = [
        ("Tree+OR", "+ OR", BLUE, True),
        ("Tree+OLR", "+ Total olfactory", "#4C87A6", False),
        ("Tree+4Fam", "+ All 4 families", DIM, False),
        ("Tree+V2R", "+ V2R", TEAL, True),
    ]

    # Column headers
    tx(canvas, 2.5, 92.2, "Model added to tree", sz=6.55, c=DIM, bold=True)
    tx(canvas, 43.0, 92.2, "Error reduction (%)", sz=6.55, c=DIM, ha="center", bold=True)
    tx(canvas, 80.5, 92.2, "Estimate [95% CI]", sz=6.55, c=DIM, ha="right", bold=True)
    tx(canvas, 91.8, 92.2, "Orders", sz=6.55, c=DIM, ha="right", bold=True)

    x_lo, x_hi = 28.0, 58.0
    v_min, v_max = -12.0, 42.0

    def xc(pct: float) -> float:
        return x_lo + (x_hi - x_lo) * (pct - v_min) / (v_max - v_min)

    y_gtop, y_gbot = 95.0, 138.0
    for tv in (-10, 0, 10, 20, 30, 40):
        xx = xc(tv)
        is_zero = tv == 0
        ln(canvas, xx, y_gtop, xx, y_gbot, DIM if is_zero else GRID, lw=0.75 if is_zero else 0.45, ls="--" if is_zero else "-", z=2)
        lab = f"+{tv}" if tv > 0 else ("0" if tv == 0 else f"−{abs(tv)}")
        tx(canvas, xx, 141.0, lab, sz=6.4, c=INK if is_zero else DIM, ha="center", bold=is_zero)

    y0 = 100.5
    step = 10.6
    out_summary = {}
    for i, (mkey, mlabel, col, emph) in enumerate(rows):
        y = y0 + i * step
        b = boot[mkey]
        pt = float(b["mse_reduction"]) * 100.0
        lo = float(b["ci95"][0]) * 100.0
        hi = float(b["ci95"][1]) * 100.0
        imp = int(b["orders_improved"])
        out_summary[mkey] = round(pt, 1)

        if i == 0:
            rect(canvas, 1.8, y - 4.6, 90.4, 9.2, PALE_TEAL, z=0)
        elif i % 2 == 1:
            rect(canvas, 1.8, y - 4.6, 90.4, 9.2, STRIPE, z=0)

        tx(canvas, 2.5, y, mlabel, sz=6.75, c=col if emph else INK, bold=emph)

        # CI line with subtle end caps + bold marker
        ln(canvas, xc(lo), y, xc(hi), y, col, lw=1.7, z=4)
        for end_v in (lo, hi):
            ln(canvas, xc(end_v), y - 1.4, xc(end_v), y + 1.4, col, lw=0.85, z=4)
        dot(canvas, xc(pt), y, col, s=30 if emph else 24, m="o", ec=WHITE, lw=0.65, z=7)

        lo_str = f"+{lo:.1f}" if lo >= 0 else f"−{abs(lo):.1f}"
        hi_str = f"+{hi:.1f}" if hi >= 0 else f"−{abs(hi):.1f}"
        tx(canvas, 80.5, y, f"+{pt:.1f}% [{lo_str}, {hi_str}]", sz=6.45, c=col if emph else INK, ha="right", bold=emph)
        tx(canvas, 91.8, y, f"{imp}/30", sz=6.45, c=DIM, ha="right")

    tx(canvas, 43.0, 146.2, "MSE reduction vs. phylogeny alone (%)", sz=6.8, c=INK, ha="center")
    tx(canvas, 2.5, 150.5, "Baseline phylogeny-only LOO MSE = 1.26 (R² = 0.28).", sz=6.3, c=DIM)

    return {"panel_c_mse_reduction_pct": out_summary}


# Panel d: All six high-BUSCO shark-teleost matched pairs (log dumbbell)
def draw_panel_d(canvas: plt.Axes, pairs_df: pd.DataFrame) -> dict:
    panel_head(
        canvas,
        98.0,
        79.2,
        "d",
        "All six high-BUSCO shark–teleost matched pairs",
        "Fold ratios from 5.1× to 105× at BUSCO ≥ 89.7%",
    )

    # Legend strip
    dot(canvas, 99.6, 89.6, BLUE, s=16, m="o", ec=WHITE, lw=0.45)
    tx(canvas, 101.8, 89.6, "Ray-finned fish", sz=6.4, c=DIM)
    dot(canvas, 126.2, 89.6, RUST, s=18, m="D", ec=WHITE, lw=0.45)
    tx(canvas, 128.4, 89.6, "Shark", sz=6.4, c=DIM)
    tx(canvas, 177.8, 89.6, "Fold ratio", sz=6.45, c=RUST, ha="right", bold=True)

    p_sorted = pairs_df.sort_values("ratio_lamellae_shark_over_teleost", ascending=False).reset_index(drop=True)
    assert len(p_sorted) == 6

    pair_short = {
        "Pair_2A_NearExact_Extreme": ("S. fasciatum (53)", "C. lyra (56)"),
        "Pair_2C_Apex_Pelagic_HighestBUSCO": ("C. carcharias (27)", "M. mola (35)"),
        "Pair_1_Exact_OLR50": ("H. ocellatum (50)", "L. piscatorius (50)"),
        "Pair_2B_Multilamellar_Conservative": ("S. fasciatum (53)", "B. diacanthus (61)"),
        "Pair_2D_SecondaryFold_Mechanistic": ("S. canicula (49)", "L. piscatorius (50)"),
        "Pair_2E_BothChromosome_ML": ("S. fasciatum (53)", "P. olivaceus (88)"),
    }

    x_lo, x_hi = 132.5, 166.5
    max_v = 135.0

    def xd(v: float) -> float:
        return x_lo + (x_hi - x_lo) * (np.log1p(v) - np.log1p(0.6)) / (np.log1p(max_v) - np.log1p(0.6))

    y_gtop, y_gbot = 93.2, 141.0
    for tv in (1, 4, 10, 30, 105):
        xx = xd(tv)
        ln(canvas, xx, y_gtop, xx, y_gbot, GRID, lw=0.45, z=2)
        tx(canvas, xx, 143.8, str(tv), sz=6.4, c=DIM, ha="center")

    y0 = 96.8
    step = 7.9
    for i, r in p_sorted.iterrows():
        y = y0 + i * step
        pid = str(r["pair_id"])
        sh_lbl, tel_lbl = pair_short[pid]
        is_exact = pid == "Pair_1_Exact_OLR50"

        if is_exact:
            rect(canvas, 98.0, y - 3.65, 80.2, 7.30, PEACH, z=0)
        elif i % 2 == 1:
            rect(canvas, 98.0, y - 3.65, 80.2, 7.30, STRIPE, z=0)

        tx(canvas, 98.6, y - 1.5, sh_lbl, sz=6.35, c=RUST, italic=True, bold=is_exact)
        tx(canvas, 98.6, y + 1.6, f"vs. {tel_lbl}", sz=6.25, c=DIM, italic=True)

        tl = float(r["teleost_lamellae"])
        sl = float(r["shark_lamellae"])
        ratio = float(r["ratio_lamellae_shark_over_teleost"])
        xt, xs = xd(tl), xd(sl)

        # Horizontal connector bar and endpoints
        ln(canvas, xt + 1.0, y, xs - 1.2, y, "#879AA3", lw=1.1, z=4)
        dot(canvas, xt, y, BLUE, s=22, m="o", ec=WHITE, lw=0.5, z=6)
        dot(canvas, xs, y, RUST, s=25, m="D", ec=WHITE, lw=0.5, z=7)

        r_txt = f"{ratio:.0f}×" if ratio >= 15.0 else f"{ratio:.1f}×"
        tx(canvas, 177.8, y, r_txt, sz=7.1, c=RUST, ha="right", bold=True)

    tx(canvas, 0.5 * (x_lo + x_hi), 148.4, "Primary folds per rosette (log scale)", sz=6.75, c=INK, ha="center")
    tx(canvas, 98.6, 151.6, "Parentheses: total intact olfactory genes.", sz=6.25, c=DIM)

    return {"panel_d_n_pairs": int(len(p_sorted))}


# Panel e: Epithelial zoning of receptor probes in Scyliorhinus canicula
def draw_panel_e(canvas: plt.Axes, tissue_df: pd.DataFrame) -> dict:
    # Split title cleanly so species name is bold italic with exact single-space kerning
    canvas.text(2.0, 158.0, "e", fontsize=10.4, fontweight="bold", color=INK, ha="left", va="top", zorder=20)
    canvas.text(
        6.8,
        158.35,
        "Epithelial zoning of receptor probes in",
        fontsize=8.25,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        zorder=20,
    )
    canvas.text(
        60.7,
        158.35,
        "S. canicula",
        fontsize=8.25,
        fontweight="bold",
        fontstyle="italic",
        color=INK,
        ha="left",
        va="top",
        zorder=20,
    )
    canvas.text(
        6.8,
        162.35,
        "Primary vs. secondary fold share and neuron density per mm",
        fontsize=6.6,
        color=DIM,
        ha="left",
        va="top",
        zorder=20,
    )

    # Key strip
    rect(canvas, 2.5, 169.0, 3.2, 2.2, TEAL, z=5)
    tx(canvas, 6.7, 170.1, "Primary fold", sz=6.45, c=DIM)
    rect(canvas, 28.5, 169.0, 3.2, 2.2, tint(TEAL, 0.28), z=5, ec=TEAL, lw=0.4)
    tx(canvas, 32.7, 170.1, "Secondary fold", sz=6.45, c=DIM)
    tx(canvas, 87.6, 170.1, "Neurons / mm", sz=6.55, c=DIM, ha="right", bold=True)

    x0, w_bar = 20.5, 46.0

    def xe(pct: float) -> float:
        return x0 + w_bar * (pct / 100.0)

    # Subtle vertical gridlines for 0..100%
    y_gtop, y_gbot = 175.0, 215.5
    for tv in (0, 25, 50, 75, 100):
        xx = xe(tv)
        ln(canvas, xx, y_gtop, xx, y_gbot, GRID, lw=0.45, z=2)
        tx(canvas, xx, 218.5, f"{tv}%", sz=6.4, c=DIM, ha="center")

    probes = [
        ("v2r1", "V2R", TEAL),
        ("ora2", "V1R", PURPLE),
        ("taar1a", "TAAR", GOLD),
    ]

    y_rows = [181.5, 195.2, 208.9]
    bar_h = 6.8

    for y, (probe, fam_lbl, col) in zip(y_rows, probes):
        r = tissue_df[tissue_df["probe"] == probe].iloc[0]
        p_pct = float(r["primary_pct"])
        s_pct = float(r["secondary_pct"])
        dens = float(r["density_per_mm"])
        sem = float(r["sem"])

        tx(canvas, 2.5, y - 1.3, probe, sz=7.1, c=INK, bold=True, italic=True)
        tx(canvas, 2.5, y + 2.0, fam_lbl, sz=6.35, c=col, bold=True)

        w_p = w_bar * (p_pct / 100.0)
        w_s = w_bar * (s_pct / 100.0)
        rect(canvas, x0, y - bar_h / 2.0, w_p, bar_h, col, z=4, ec=WHITE, lw=0.6)
        rect(canvas, x0 + w_p, y - bar_h / 2.0, w_s, bar_h, tint(col, 0.25), z=4, ec=WHITE, lw=0.6)

        # Clean inside-bar percentage callouts (exact Tissue.csv percentages)
        if p_pct >= 70:
            tx(canvas, x0 + 0.5 * w_p, y, f"{p_pct:.0f}% primary", sz=6.6, c=WHITE, ha="center", bold=True)
            tx(canvas, x0 + w_p + 0.5 * w_s, y, f"{s_pct:.0f}%", sz=6.3, c=INK, ha="center")
        elif s_pct >= 70:
            tx(canvas, x0 + 0.5 * w_p, y, f"{p_pct:.1f}%", sz=6.35, c=INK, ha="center", bold=True)
            tx(canvas, x0 + w_p + 0.5 * w_s, y, f"{s_pct:.1f}% secondary", sz=6.5, c=INK, ha="center", bold=True)
        else:
            tx(canvas, x0 + 0.5 * w_p, y, f"{p_pct:.1f}%", sz=6.45, c=WHITE, ha="center", bold=True)
            tx(canvas, x0 + w_p + 0.5 * w_s, y, f"{s_pct:.1f}%", sz=6.45, c=INK, ha="center", bold=True)

        tx(canvas, 87.6, y, f"{dens:.2f} ± {sem:.2f}", sz=6.7, c=INK if probe == "v2r1" else DIM, ha="right", bold=(probe == "v2r1"))

    tx(canvas, x0 + 0.5 * w_bar, 224.0, "Share of labelled sensory neurons (%)", sz=6.8, c=INK, ha="center")
    tx(canvas, 2.5, 229.8, "In situ hybridization counts in small-spotted catshark (Syed et al. 2023).", sz=6.25, c=DIM)

    return {"panel_e_n_probes": 3}


# Panel f: Secondary folds multiply shark surface area by 3.5-4.5x (ED4f DNA)
def draw_panel_f(canvas: plt.Axes, report: dict) -> dict:
    panel_head(
        canvas,
        94.0,
        158.0,
        "f",
        "Secondary folds expand surface area 3.5–4.5×",
        "Gross primary surface vs. total with secondary folds (Ferrando et al. 2019)",
    )

    sf = report["anatomical_compensation"]["scyliorhinus_canicula_secondary_folds"]

    # Legend matching original ED4f
    rect(canvas, 94.8, 169.0, 3.2, 2.2, BLUE, z=5)
    tx(canvas, 99.0, 170.1, "Primary folds only", sz=6.45, c=DIM)
    rect(canvas, 130.5, 169.0, 3.2, 2.2, TEAL, z=5)
    tx(canvas, 134.7, 170.1, "Including secondary folds", sz=6.45, c=DIM)

    x0 = 110.5
    scale = 0.0138  # 3,249 mm2 -> 44.8 mm -> ends at 155.3 mm, leaving 156.5..177.8 for labels & multipliers

    # Vertical gridlines at 0, 1000, 2000, 3000 mm2
    y_gtop, y_gbot = 175.0, 215.5
    for val in (0, 1000, 2000, 3000):
        xx = x0 + val * scale
        ln(canvas, xx, y_gtop, xx, y_gbot, GRID, lw=0.45, z=2)
        tx(canvas, xx, 218.5, f"{val:,}", sz=6.4, c=DIM, ha="center")

    specimens = [
        ("Sc7", "21 cm F", float(sf["Sc7_gross_mm2"]), float(sf["Sc7_with_SF_mm2"]), float(sf["Sc7_multiplier"])),
        ("Sc8", "35.5 cm M", float(sf["Sc8_gross_mm2"]), float(sf["Sc8_with_SF_mm2"]), float(sf["Sc8_multiplier"])),
    ]

    for idx, (sid, desc, gross, folded, mult) in enumerate(specimens):
        y = 186.2 + idx * 18.2
        tx(canvas, 94.6, y - 1.8, sid, sz=7.2, c=INK, bold=True)
        tx(canvas, 94.6, y + 2.0, desc, sz=6.35, c=DIM)

        # Paired bars (primary vs primary+secondary)
        bar_h = 4.2
        w_g = gross * scale
        w_f = folded * scale
        rect(canvas, x0, y - 2.6 - bar_h / 2.0, w_g, bar_h, BLUE, z=4)
        rect(canvas, x0, y + 2.6 - bar_h / 2.0, w_f, bar_h, TEAL, z=4)

        tx(canvas, x0 + w_g + 1.6, y - 2.6, f"{int(round(gross)):,}", sz=6.6, c=BLUE, bold=True)
        tx(canvas, x0 + w_f + 1.6, y + 2.6, f"{int(round(folded)):,}", sz=6.6, c=TEAL, bold=True)

        # Clean multiplier callout on right
        tx(canvas, 177.8, y, f"{mult:.2f}×", sz=8.8, c=TEAL, ha="right", bold=True)

    tx(canvas, x0 + 1500 * scale, 224.0, "Estimated olfactory surface area (mm²)", sz=6.8, c=INK, ha="center")
    tx(
        canvas,
        94.6,
        229.8,
        "Both specimens have 34 primary folds; across 14 chondrichthyans, gain is 1.70–5.95×.",
        sz=6.25,
        c=DIM,
    )

    return {"panel_f_multipliers": [round(sf["Sc7_multiplier"], 2), round(sf["Sc8_multiplier"], 2)]}


def main() -> None:
    init_style(hashsalt="ed3")
    tb = RESULTS_DIR / "aquatic"
    report = json.loads((tb / "report.json").read_text())
    shift_df = pd.read_csv(tb / "chondrichthyes_shift_tests.csv")
    pairs_df = pd.read_csv(tb / "high_busco_fish_pairs.csv")
    tissue_df = pd.read_csv(ROOT / "data" / "inputs" / "receptor_tissue.csv")

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    for y_div in (75.5, 154.5):
        hrule(canvas, y_div, x0=2.0, x1=178.0, color=GRID, lw=0.72)

    checks = {}
    checks.update(draw_panel_a(canvas, shift_df, report))
    checks.update(draw_panel_b(fig, canvas, report))
    checks.update(draw_panel_c(canvas, report))
    checks.update(draw_panel_d(canvas, pairs_df))
    checks.update(draw_panel_e(canvas, tissue_df))
    checks.update(draw_panel_f(canvas, report))

    audit_and_save(fig, "ED3", checks=checks, min_pt=6.2, strict=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
