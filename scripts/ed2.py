#!/usr/bin/env python3
"""Extended Data Figure 2: Organ-scaling sensitivity controls, fish Cook's distance, influential-species drops, hurdle prediction bounds, and 53 held-out genera."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from style import (
    AIR_OR,
    BLUE,
    DIM,
    GRID,
    INK,
    MUTED,
    PALE_TEAL,
    PEACH,
    PROB_CMAP,
    PURPLE,
    RUST,
    STRIPE,
    TEAL,
    WHITE,
    audit_and_save,
    hrule,
    init_style,
    mm_ax,
    new_figure,
    panel_head,
    panel_note,
    style_ax,
    tint,
)

W_MM = 180.0
H_MM = 236.0
PLUM = "#A2467F"


def p_stars(p: float) -> str:
    if p < 1e-4:
        return "****"
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "NS"


def main() -> None:
    init_style("ed2")

    ta_dir = ROOT / "results" / "scaling"
    ta = json.loads((ta_dir / "report.json").read_text())
    ps = pd.read_csv(ta_dir / "pareto_summary.csv")
    lev = pd.read_csv(ta_dir / "leverage_and_residuals.csv")
    fhp = pd.read_csv(ta_dir / "fish_hurdle_predictions.csv")

    gb53 = lev[
        (lev["split"] == "locked_holdout")
        & (lev["endpoint"].isin(["fish_folds", "bird_bulb", "mammal_bulb", "mammal_endocast"]))
    ].copy()
    assert len(gb53) == 53 and gb53["in_tree"].all()

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    # ROW 1 (y = 3..66): Panel a (heat-table) + Panel b (fish Cook's D vs BUSCO)
    panel_head(
        canvas, 2.0, 2.8, "a",
        "OR scaling holds across quality and feature controls",
        r"Phylogenetic slope $\beta_{\mathrm{OR}}$ across six sensitivity controls (all in-tree species)",
    )

    eps_a = [
        ("mammal_turbinals_bm", "Mammal turbinals (54)"),
        ("mammal_bulb", "Mammal soft bulb (25)"),
        ("mammal_endocast", "Mammal endocast (48)"),
        ("fish_folds", "Fish lamellae (98)"),
        ("bird_bulb", "Avian bulb, null (38)"),
    ]
    ctrls_a = [
        ("OR_in_tree", "Primary"),
        ("OR_busco85_in_tree", "BUSCO\n≥ 85%"),
        ("OR_busco90_in_tree", "BUSCO\n≥ 90%"),
        ("OR_plus_gsize_busco", "+ Genome\n& BUSCO"),
        ("OR_strict7tm", "Strict\n7TM"),
        ("OR_plus_pseudo_frac_gsize", "+ Pseudo.\nshare"),
    ]
    g4 = ta["confound_sensitivity"]

    # Heat-table drawn in mm coordinates
    x_lbl_end = 28.8
    x_grid_start = 30.0
    col_w = 11.15
    col_gap = 0.45
    y_col_hdr = 16.5
    y_row_start = 24.4
    row_step = 7.1
    cell_h = 6.4

    for j, (_, clbl) in enumerate(ctrls_a):
        cx = x_grid_start + j * (col_w + col_gap) + col_w / 2.0
        canvas.text(
            cx, y_col_hdr, clbl,
            fontsize=6.35, fontweight="bold", color=INK,
            ha="center", va="center", linespacing=1.08, zorder=12,
        )
    canvas.plot([2.0, x_grid_start + 6 * (col_w + col_gap) - col_gap], [20.3, 20.3], color=GRID, lw=0.75, zorder=5)

    for i, (ep, elbl) in enumerate(eps_a):
        yc = y_row_start + i * row_step
        canvas.text(
            x_lbl_end, yc, elbl,
            fontsize=6.5, fontweight="bold" if ep != "bird_bulb" else "normal",
            color=INK if ep != "bird_bulb" else DIM,
            ha="right", va="center", zorder=12,
        )
        for j, (ck, _) in enumerate(ctrls_a):
            bv = float(g4[ep][ck]["beta_bio"])
            pv = float(g4[ep][ck]["p_bio"])
            st = p_stars(pv)
            v_norm = max(0.0, min(1.0, bv / 1.05))
            x0 = x_grid_start + j * (col_w + col_gap)
            canvas.add_patch(
                Rectangle((x0, yc - cell_h / 2.0), col_w, cell_h, fc=PROB_CMAP(v_norm), ec=WHITE, lw=0.55, zorder=4)
            )
            c_txt = WHITE if v_norm > 0.56 else INK
            canvas.text(
                x0 + col_w / 2.0, yc, f"+{bv:.2f}\n{st}",
                fontsize=6.35, fontweight="bold" if st != "NS" else "normal",
                color=c_txt, ha="center", va="center", linespacing=1.08, zorder=12,
            )

    # Color ramp and significance legend at y = 60.8
    y_bar = 60.8
    canvas.text(2.0, y_bar, "Slope β:", fontsize=6.3, fontweight="bold", color=INK, ha="left", va="center")
    canvas.text(12.2, y_bar, "0", fontsize=6.25, color=DIM, ha="right", va="center")
    n_sw = 20
    sw_x0, sw_w = 13.0, 20.0
    for k in range(n_sw):
        canvas.add_patch(
            Rectangle((sw_x0 + k * (sw_w / n_sw), y_bar - 1.3), sw_w / n_sw + 0.05, 2.6,
                      fc=PROB_CMAP(k / (n_sw - 1)), ec="none", zorder=4)
        )
    canvas.add_patch(Rectangle((sw_x0, y_bar - 1.3), sw_w, 2.6, fc="none", ec=GRID, lw=0.5, zorder=5))
    canvas.text(sw_x0 + sw_w + 1.0, y_bar, "1.0", fontsize=6.25, color=DIM, ha="left", va="center")
    canvas.text(
        40.5, y_bar,
        r"*P < 0.05   **P < 0.01   ***P < $10^{-3}$   ****P < $10^{-4}$   NS",
        fontsize=6.25, color=DIM, ha="left", va="center",
    )

    # PANEL b: Low-BUSCO outlier in ray-finned fishes (Cook's D vs BUSCO)
    panel_head(
        canvas, 103.5, 2.8, "b",
        "Low-BUSCO outlier in ray-finned fishes",
        "Phylogenetic Cook's distance vs. genome completeness (n = 98)",
    )

    ff_lev = lev[lev["endpoint"] == "fish_folds"].copy()
    assert len(ff_lev) == 98 and ff_lev["in_tree"].all()
    is_b85 = ff_lev["busco_quality"] >= 0.85
    chio = ff_lev[ff_lev["species"] == "Chionodraco_hamatus"].iloc[0]

    # Inline legend above plot
    y_bleg = 14.5
    canvas.scatter(109.5, y_bleg, s=22, marker="o", color=BLUE, edgecolor=WHITE, lw=0.4, zorder=10)
    canvas.text(111.7, y_bleg, f"BUSCO ≥ 85% ({int(is_b85.sum())})", fontsize=6.35, color=INK, ha="left", va="center")
    canvas.scatter(142.0, y_bleg, s=24, marker="D", color=RUST, edgecolor=WHITE, lw=0.4, zorder=10)
    canvas.text(144.2, y_bleg, f"BUSCO < 85% ({int((~is_b85).sum())})", fontsize=6.35, color=RUST, fontweight="bold", ha="left", va="center")

    ax_b = mm_ax(fig, 114.0, 18.8, 63.5, 38.2, W_MM, H_MM)
    style_ax(ax_b, grid_axis="y")
    ax_b.axvspan(32.0, 85.0, color=PEACH, alpha=0.80, zorder=0)
    ax_b.axvline(85.0, color=TEAL, ls="--", lw=1.0, zorder=2)

    ax_b.scatter(
        ff_lev.loc[is_b85, "busco_quality"] * 100.0,
        ff_lev.loc[is_b85, "cooks_d_phylo"],
        s=22, marker="o", color=BLUE, alpha=0.78, edgecolor=WHITE, lw=0.4, zorder=3,
    )
    ax_b.scatter(
        ff_lev.loc[~is_b85, "busco_quality"] * 100.0,
        ff_lev.loc[~is_b85, "cooks_d_phylo"],
        s=30, marker="D", color=RUST, edgecolor=WHITE, lw=0.45, zorder=4,
    )

    ax_b.annotate(
        "Chionodraco hamatus\n55% BUSCO, D = 2.50\n(25 ORs, 43 folds)",
        xy=(chio["busco_quality"] * 100.0, chio["cooks_d_phylo"]),
        xytext=(58.0, 1.98),
        ha="left", va="center", fontsize=6.3, style="italic", fontweight="bold", color=RUST,
        linespacing=1.15,
        arrowprops=dict(arrowstyle="-", lw=0.65, color=RUST, shrinkA=1.5, shrinkB=3.0),
        zorder=6,
    )

    # Clear callout explaining slope jump when low-BUSCO genomes are removed
    ax_b.text(
        82.5, 0.96,
        r"Drop BUSCO < 85%:" + "\n" + r"$\beta$ = +0.21 → +0.60" + "\n" + r"(P = 3.2×$10^{-4}$)",
        ha="right", va="center", fontsize=6.3, fontweight="bold", color=TEAL,
        linespacing=1.18, zorder=6,
    )

    ax_b.set_xlim(32.0, 102.0)
    ax_b.set_ylim(-0.15, 2.75)
    ax_b.set_xticks([40, 60, 85, 100])
    ax_b.set_xticklabels(["40%", "60%", "85%", "100%"], fontsize=6.55)
    ax_b.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax_b.set_xlabel("Genome completeness (BUSCO %)", fontsize=6.85, labelpad=2.0)
    ax_b.set_ylabel("Phylogenetic Cook's D", fontsize=6.85, labelpad=2.0)

    hrule(canvas, 69.2)

    # ROW 2 (y = 73..137): Panel c (leave-out stability) + Panel d (hurdle bounds)
    panel_head(
        canvas, 2.0, 72.5, "c",
        "Leave-out stability for endocasts and turbinals",
        "Held-out order error reduction vs. phylogeny + size (Gaussian PGLS OR)",
    )

    ols = g4["outlier_leverage_sensitivity"]
    lev_rows = [
        ("Endocast: full (n = 48)", ols["mammal_endocast"]["Full"], PURPLE, False),
        ("Drop Phoca (n = 47)", ols["mammal_endocast"]["Drop_Phoca_vitulina"], PURPLE, False),
        ("Drop Phoca & Loxodonta (46)", ols["mammal_endocast"]["Drop_Phoca_and_Loxodonta"], PURPLE, True),
        ("Turbinals: full (n = 54)", ols["mammal_turbinals_bm"]["Full"], TEAL, False),
        ("Drop Loxodonta (n = 53)", ols["mammal_turbinals_bm"]["Drop_Loxodonta_africana"], TEAL, False),
        ("Drop 9 toothed whales (45)", ols["mammal_turbinals_bm"]["Drop_Odontoceti_zeros"], TEAL, True),
    ]

    ax_c = mm_ax(fig, 38.5, 84.5, 49.5, 43.0, W_MM, H_MM, zorder=5)
    ax_c.patch.set_alpha(0.0)
    style_ax(ax_c, grid_axis="x")
    ax_c.spines["left"].set_visible(False)

    y_pos_c = [0.0, 1.0, 2.0, 3.35, 4.35, 5.35]
    y_min_c, y_max_c = -0.58, 5.95

    def data_y_to_mm_c(yv: float) -> float:
        return 84.5 + (yv - y_min_c) / (y_max_c - y_min_c) * 43.0

    # Highlight bands behind rows
    for idx_l, ((lbl_l, d_rec, col_l, is_emp), yp) in enumerate(zip(lev_rows, y_pos_c)):
        yt = data_y_to_mm_c(yp - 0.44)
        yb = data_y_to_mm_c(yp + 0.44)
        if is_emp:
            fc = PEACH if col_l == PURPLE else PALE_TEAL
            canvas.add_patch(Rectangle((2.0, yt), 86.2, yb - yt, fc=fc, ec="none", zorder=2))
        elif idx_l % 2 == 1:
            canvas.add_patch(Rectangle((2.0, yt), 86.2, yb - yt, fc=STRIPE, ec="none", zorder=2))

        v_red = float(d_rec["LOOO_MSE_red_pct"])
        v_beta = float(d_rec["beta_OR"])
        ax_c.barh(
            yp, v_red, height=0.58,
            color=col_l if not is_emp else tint(col_l, 0.78),
            edgecolor=INK if is_emp else "none",
            lw=0.75 if is_emp else 0.0, zorder=4,
        )
        ax_c.text(
            v_red + 2.5, yp, f"+{v_red:.0f}%  (β = +{v_beta:.2f})",
            ha="left", va="center", fontsize=6.45,
            fontweight="bold" if is_emp else "normal",
            color=col_l if is_emp else INK, zorder=6,
        )
        canvas.text(
            37.2, data_y_to_mm_c(yp), lbl_l,
            ha="right", va="center", fontsize=6.45,
            fontweight="bold" if is_emp else "normal",
            color=INK, zorder=10,
        )

    y_cdiv = data_y_to_mm_c(2.67)
    canvas.plot([2.0, 88.2], [y_cdiv, y_cdiv], color=GRID, lw=0.75, zorder=3)

    ax_c.set_xlim(0.0, 126.0)
    ax_c.set_ylim(y_max_c, y_min_c)
    ax_c.set_yticks([])
    ax_c.set_xticks([0, 25, 50, 75])
    ax_c.set_xticklabels(["0%", "25%", "50%", "75%"], fontsize=6.55)
    ax_c.set_xlabel("Held-out order error reduction (%)", fontsize=6.85, labelpad=2.0)

    # PANEL d: Two-part hurdle prevents impossible negative bounds (6 fishes)
    panel_head(
        canvas, 93.0, 72.5, "d",
        "Two-part hurdle prevents negative bounds",
        "90% prediction intervals for six smooth 0-fold fishes (Gaussian vs. Hurdle)",
    )

    # Inline legend
    y_dleg = 84.5
    canvas.plot([94.0, 99.0], [y_dleg, y_dleg], color=RUST, lw=1.4, zorder=8)
    canvas.scatter(96.5, y_dleg, s=20, marker="o", facecolors=WHITE, edgecolors=RUST, lw=0.95, zorder=10)
    canvas.text(100.5, y_dleg, "Gaussian 90% (rust if < 0)", fontsize=6.3, color=INK, ha="left", va="center")
    canvas.plot([140.0, 145.0], [y_dleg, y_dleg], color=BLUE, lw=1.5, zorder=8)
    canvas.scatter(142.5, y_dleg, s=22, marker="D", color=BLUE, edgecolor=WHITE, lw=0.4, zorder=10)
    canvas.text(146.5, y_dleg, "Hurdle 90% (≥ 0)", fontsize=6.3, color=BLUE, fontweight="bold", ha="left", va="center")

    sub_ffz = fhp[
        (fhp["endpoint"] == "fish_folds")
        & (fhp["eval_regime"] == "LOGO")
        & (fhp["model"] == "L1_Hurdle_PGLS_OR")
        & (fhp["is_positive"] == 0)
    ].copy()
    show_sp = [
        ("Scartelaos_histophorus", "S. histophorus"),
        ("Poecilia_reticulata", "P. reticulata"),
        ("Gambusia_affinis", "G. affinis"),
        ("Periophthalmus_magnuspinnatus", "P. magnuspinnatus"),
        ("Syngnathus_acus", "S. acus"),
        ("Monopterus_albus", "M. albus"),
    ]

    ax_d = mm_ax(fig, 121.0, 88.2, 56.5, 34.2, W_MM, H_MM, zorder=5)
    ax_d.patch.set_alpha(0.0)
    style_ax(ax_d, grid_axis="x")
    ax_d.spines["left"].set_visible(False)

    y_min_d, y_max_d = -0.60, 5.65

    def data_y_to_mm_d(yv: float) -> float:
        return 88.2 + (yv - y_min_d) / (y_max_d - y_min_d) * 34.2

    # Subtle zebra bands across full width
    for i_s in range(len(show_sp)):
        if i_s % 2 == 0:
            yt = data_y_to_mm_d(i_s - 0.45)
            yb = data_y_to_mm_d(i_s + 0.45)
            canvas.add_patch(Rectangle((93.2, yt), 84.5, yb - yt, fc=STRIPE, ec="none", zorder=2))

    # Peach shading on impossible < 0 region
    ax_d.axvspan(-1.35, 0.0, color=PEACH, alpha=0.88, zorder=1)
    ax_d.axvline(0.0, color=RUST, ls="--", lw=0.95, zorder=3)

    for i_s, (sp_k, sp_disp) in enumerate(show_sp):
        r = sub_ffz[sub_ffz["species"] == sp_k].iloc[0]
        g_lo, g_mu, g_hi = float(r["lo90_log1p_gauss"]), float(r["mu_log1p_gauss"]), float(r["hi90_log1p_gauss"])
        h_lo, h_mu, h_hi = float(r["lo90_log1p_hurdle"]), float(r["mu_log1p_hurdle"]), float(r["hi90_log1p_hurdle"])
        c_g = RUST if g_lo < 0.0 else DIM

        ax_d.plot([g_lo, g_hi], [i_s - 0.16, i_s - 0.16], color=c_g, lw=1.45, solid_capstyle="round", zorder=4)
        ax_d.scatter(g_mu, i_s - 0.16, s=18, marker="o", facecolors=WHITE, edgecolors=c_g, lw=0.9, zorder=5)
        ax_d.plot([h_lo, h_hi], [i_s + 0.18, i_s + 0.18], color=BLUE, lw=1.6, solid_capstyle="round", zorder=4)
        ax_d.scatter(h_mu, i_s + 0.18, s=20, marker="D", color=BLUE, edgecolor=WHITE, lw=0.4, zorder=5)

        canvas.text(
            119.8, data_y_to_mm_d(i_s), sp_disp,
            ha="right", va="center", fontsize=6.4, style="italic", color=INK, zorder=10,
        )

    ax_d.text(
        -0.68, 4.55, "< 0\nimpossible",
        ha="center", va="center", fontsize=6.3, fontweight="bold", color=RUST, linespacing=1.10, zorder=6,
    )
    ax_d.set_xlim(-1.35, 4.70)
    ax_d.set_ylim(y_max_d, y_min_d)
    ax_d.set_yticks([])
    ax_d.set_xticks([-1, 0, 1, 2, 3, 4])
    ax_d.set_xticklabels(["−1", "0", "1", "2", "3", "4"], fontsize=6.55)
    ax_d.set_xlabel("Predicted fold count, log(1 + folds)", fontsize=6.8, labelpad=1.8)

    # Concise footer summarizing turbinal & fish hurdle gains
    rg_t = ps[(ps["endpoint"] == "mammal_turbinals_bm") & (ps["model_id"] == "L1_PGLS_OR")].iloc[0]
    rh_t = ps[(ps["endpoint"] == "mammal_turbinals_bm") & (ps["model_id"] == "L1_Hurdle_PGLS_OR")].iloc[0]
    rg_f = ps[(ps["endpoint"] == "fish_folds") & (ps["model_id"] == "L1_PGLS_OR")].iloc[0]
    rh_f = ps[(ps["endpoint"] == "fish_folds") & (ps["model_id"] == "L1_Hurdle_PGLS_OR")].iloc[0]
    panel_note(
        canvas, 93.2, 130.6,
        f"Turbinals: negative bounds {rg_t['neg_lo90_frac']:.0%} → {rh_t['neg_lo90_frac']:.0%} "
        f"(100% zero detection, AUROC {rh_t['part1_AUROC']:.2f}).\n"
        f"Fish folds: negative bounds {rg_f['neg_lo90_frac']:.0%} → {rh_f['neg_lo90_frac']:.0%} "
        f"(100% zero coverage, AUROC {rh_f['part1_AUROC']:.2f}).",
        color=DIM, fontsize=6.25,
    )

    hrule(canvas, 140.2)

    # Row 3 (y = 143..232): Panel e (53 held-out genera)
    panel_head(
        canvas, 2.0, 143.2, "e",
        "Measured vs. predicted organ size across 53 held-out genera",
        "Circles: BUSCO ≥ 85% (45/53); open rust diamonds: BUSCO < 85% (8/53)",
    )

    # Inline legend directly below subtitle
    y_eleg = 155.2
    canvas.scatter(4.2, y_eleg, s=24, marker="o", color=INK, edgecolor=WHITE, lw=0.4, zorder=10)
    canvas.text(6.6, y_eleg, "BUSCO ≥ 85% (45/53)", fontsize=6.45, color=INK, ha="left", va="center")
    canvas.scatter(41.5, y_eleg, s=26, marker="D", facecolors=PEACH, edgecolors=RUST, lw=1.0, zorder=10)
    canvas.text(43.9, y_eleg, "BUSCO < 85% (8/53)", fontsize=6.45, color=RUST, fontweight="bold", ha="left", va="center")
    canvas.plot([78.0, 83.5], [y_eleg, y_eleg], color=DIM, lw=0.95, ls="--")
    canvas.text(85.0, y_eleg, "1:1 equality line", fontsize=6.45, color=DIM, ha="left", va="center")

    facets_e = [
        (
            "fish_folds", "Fish lamellae (n = 25)", BLUE,
            12.0, (-0.28, 4.18),
            [np.log1p(0), np.log1p(3), np.log1p(10), np.log1p(40)],
            ["0", "3", "10", "40"],
            "Measured folds", "Predicted folds",
        ),
        (
            "bird_bulb", "Avian bulb (n = 10)", AIR_OR,
            55.5, (-1.45, 2.65),
            [-1.0, 0.0, 1.0, 2.0],
            ["0.1", "1", "10", "100"],
            "Measured vol. (mm³)", "Predicted (mm³)",
        ),
        (
            "mammal_bulb", "Mammal soft bulb (n = 6)", PLUM,
            99.0, (0.85, 3.05),
            [1.0, 1.5, 2.0, 2.5, 3.0],
            ["1.0", "1.5", "2.0", "2.5", "3.0"],
            "Measured (log vol.)", "Predicted (log)",
        ),
        (
            "mammal_endocast", "Mammal endocast (n = 12)", PURPLE,
            142.5, (1.20, 4.25),
            [np.log10(30), np.log10(300), np.log10(3000), 4.0],
            ["30", "300", "3k", "10k"],
            "Measured vol. (mm³)", "Predicted (mm³)",
        ),
    ]

    for ep, ttl_e, col_e, x_f, lims, tks, tklbls, xl, yl in facets_e:
        ax_f = mm_ax(fig, x_f, 166.0, 34.8, 45.5, W_MM, H_MM)
        style_ax(ax_f, grid_axis=None)
        ax_f.grid(True, ls="-", lw=0.42, color=GRID, alpha=0.75, zorder=0)
        ax_f.set_axisbelow(True)

        sub = gb53[gb53["endpoint"] == ep].copy()
        hi_b = sub["busco_quality"] >= 0.85

        ax_f.plot(lims, lims, color=DIM, ls="--", lw=0.9, alpha=0.75, zorder=1)
        ax_f.scatter(
            sub.loc[hi_b, "y_obs"], sub.loc[hi_b, "y_hat_logo_pgls_OR"],
            s=26, marker="o", color=col_e, alpha=0.86, edgecolor=WHITE, lw=0.45, zorder=3,
        )
        ax_f.scatter(
            sub.loc[~hi_b, "y_obs"], sub.loc[~hi_b, "y_hat_logo_pgls_OR"],
            s=32, marker="D", facecolors=PEACH, edgecolors=RUST, lw=1.0, zorder=4,
        )

        r2_lock = float(ps[(ps["endpoint"] == ep) & (ps["model_id"] == "L1_PGLS_OR")]["locked_R2"].iloc[0])
        ax_f.text(
            0.05, 0.94, f"R² = {r2_lock:.2f}",
            transform=ax_f.transAxes, ha="left", va="top",
            fontsize=7.1, fontweight="bold", color=col_e, zorder=6,
        )
        ax_f.text(
            0.96, 0.06, f"{int(hi_b.sum())}/{len(sub)} ≥ 85%",
            transform=ax_f.transAxes, ha="right", va="bottom",
            fontsize=6.25, color=DIM, zorder=6,
        )

        ax_f.set_title(ttl_e, fontsize=7.0, fontweight="bold", color=INK, pad=4.0)
        ax_f.set_xlim(lims)
        ax_f.set_ylim(lims)
        ax_f.set_xticks(tks)
        ax_f.set_xticklabels(tklbls, fontsize=6.45)
        ax_f.set_yticks(tks)
        ax_f.set_yticklabels(tklbls, fontsize=6.45)
        ax_f.set_xlabel(xl, fontsize=6.7, labelpad=2.2)
        ax_f.set_ylabel(yl, fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 2.2, 224.2,
        "All 53 held-out genera come from in-tree species withheld during fitting (phylogeny + size + intact OR count); locked test R² shown in each panel.",
        color=DIM, fontsize=6.3,
    )

    audit_and_save(
        fig,
        "ED2",
        checks={
            "n_heldout_genera": int(len(gb53)),
            "n_low_busco_heldout": int((gb53["busco_quality"] < 0.85).sum()),
            "chionodraco_cooks_d": round(float(chio["cooks_d_phylo"]), 3),
            "fish_beta_all": round(float(g4["fish_folds"]["OR_in_tree"]["beta_bio"]), 4),
            "fish_beta_b85": round(float(g4["fish_folds"]["OR_busco85_in_tree"]["beta_bio"]), 4),
        },
        min_pt=6.2,
        strict=True,
    )


if __name__ == "__main__":
    main()
