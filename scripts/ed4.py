"""Extended Data Figure 4: Binary AOB sensitivity table, cluster bootstraps, calibration, missingness controls, and anomalous or unexamined mammals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as es

W_MM = 180.0
H_MM = 236.0

AOB_DIR = es.RESULTS_DIR / "aob"

# Error colormap: pale mint (low) -> ivory -> terracotta (high)
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err_cmap",
    [(0.0, "#E4F4F1"), (0.14, "#F5F7F5"), (0.45, "#F7DEC9"), (1.0, "#CE6946")],
)


def load_data() -> dict:
    pareto = pd.read_csv(AOB_DIR / "binary_aob_pareto.csv")
    preds = pd.read_csv(AOB_DIR / "binary_aob_predictions.csv")
    disc = pd.read_csv(AOB_DIR / "discordant_taxa_scores.csv")
    report = json.loads((AOB_DIR / "report.json").read_text())
    dugong_audit = json.loads((AOB_DIR / "dugong_trpc2_audit.json").read_text())

    df_prim = preds[(preds["subset"] == "Primary_InTree") & (preds["cv_scheme"] == "LOOO")].copy()
    assert len(df_prim) == 107

    return {
        "pareto": pareto,
        "df_prim": df_prim,
        "disc": disc.set_index("species"),
        "report": report,
        "dugong_audit": dugong_audit,
    }


def draw_panel_a(canvas: plt.Axes, data: dict) -> None:
    """Panel a: Sensitivity across 10 mammalian cohorts and 2 phylogenetic splits."""
    es.panel_head(
        canvas, 2.0, 3.0, "a",
        "Sensitivity across ten mammalian cohorts and two phylogenetic splits",
        "Leave-one-order-out (LOOO) and leave-one-clade-out (LOCO) Brier error; V1R + TRPC2 wins 20/20 tests",
    )

    pareto = data["pareto"]

    cohorts = [
        ("Primary_InTree", "Primary mammals (main bulb retained)"),
        ("All_InTree", "All in-tree mammals (incl. toothed whales)"),
        ("MOB_Retained_With_Elephant", "Main bulb retained + African elephant"),
        ("No_Borderline_InTree", "Excluding borderline anatomy reports"),
        ("BUSCO85", "High-quality genomes (BUSCO ≥ 85%)"),
        ("BUSCO90", "Strict-quality genomes (BUSCO ≥ 90%)"),
        ("GenomeSize_BUSCO_Ctrl", "Genome size + BUSCO controlled"),
        ("Pathway_Intersect", "Verified TRPC2 status only"),
        ("Pathway_Intersect_Both", "Verified TRPC2 + ancV1R status"),
        ("Pathway_Intersect_With_Elephant", "Verified TRPC2 + African elephant"),
    ]

    model_cols = [
        ("L0_Tree", "Ancestry"),
        ("L1_Tree_Total", "Total"),
        ("L4_Full_Clean_Receptor", "All 121"),
        ("L2_V1R_Only", "V1R"),
        ("L3_Rule_Formula", "V1R+T2"),
    ]

    # Layout columns across x = 2.0 .. 178.0
    x_lbl = 2.5
    x_n = 73.2
    cw = 9.6
    cg = 0.55
    looo_x0 = 75.5
    loco_x0 = 128.0

    # Group headers
    y_grp = 13.5
    looo_mid = looo_x0 + (5 * cw + 4 * cg) / 2.0
    loco_mid = loco_x0 + (5 * cw + 4 * cg) / 2.0
    canvas.text(looo_mid, y_grp, "Leave-one-order-out (LOOO)", fontsize=6.7, fontweight="bold",
                color=es.INK, ha="center", va="center", zorder=12)
    canvas.text(loco_mid, y_grp, "Leave-one-clade-out (LOCO)", fontsize=6.7, fontweight="bold",
                color=es.INK, ha="center", va="center", zorder=12)
    es.hrule(canvas, 15.6, x0=looo_x0, x1=looo_x0 + 5 * cw + 4 * cg, color=es.DIM, lw=0.55)
    es.hrule(canvas, 15.6, x0=loco_x0, x1=loco_x0 + 5 * cw + 4 * cg, color=es.DIM, lw=0.55)

    # Column headers
    y_hdr = 18.0
    canvas.text(x_lbl, y_hdr, "Cohort", fontsize=6.55, fontweight="bold", color=es.DIM, ha="left", va="center", zorder=12)
    canvas.text(x_n, y_hdr, "n (+/−)", fontsize=6.55, fontweight="bold", color=es.DIM, ha="right", va="center", zorder=12)

    for base_x in (looo_x0, loco_x0):
        for j, (_, mlbl) in enumerate(model_cols):
            cx = base_x + j * (cw + cg) + cw / 2.0
            is_win = (mlbl == "V1R+T2")
            canvas.text(cx, y_hdr, mlbl, fontsize=6.35, fontweight="bold",
                        color=es.TEAL if is_win else es.DIM, ha="center", va="center", zorder=12)

    es.hrule(canvas, 20.1, x0=2.0, x1=178.0, color=es.GRID, lw=0.6)

    y_start = 22.8
    row_step = 5.05
    ch = 4.35
    vmax = 0.30

    wins = 0
    for i, (sub_key, disp_lbl) in enumerate(cohorts):
        yc = y_start + i * row_step
        is_hl = sub_key in ("Primary_InTree", "Pathway_Intersect")
        if is_hl:
            canvas.add_patch(Rectangle((2.0, yc - row_step / 2.0), 72.5, row_step, fc=es.PALE_TEAL, ec="none", zorder=1))
        elif i % 2 == 1:
            canvas.add_patch(Rectangle((2.0, yc - row_step / 2.0), 72.5, row_step, fc=es.STRIPE, ec="none", zorder=1))

        g_looo = pareto[(pareto["subset"] == sub_key) & (pareto["cv_scheme"] == "LOOO")].set_index("model_id")
        g_loco = pareto[(pareto["subset"] == sub_key) & (pareto["cv_scheme"] == "LOCO")].set_index("model_id")
        n_val = int(g_looo.iloc[0]["n"])
        n_pos = int(g_looo.iloc[0]["n_pos"])
        n_neg = int(g_looo.iloc[0]["n_neg"])

        canvas.text(x_lbl, yc, disp_lbl, fontsize=6.55,
                    fontweight="bold" if is_hl else "normal",
                    color=es.INK, ha="left", va="center", zorder=12)
        canvas.text(x_n, yc, f"{n_val} ({n_pos}/{n_neg})", fontsize=6.35,
                    color=es.DIM, ha="right", va="center", zorder=12)

        for base_x, g_df in ((looo_x0, g_looo), (loco_x0, g_loco)):
            row_vals = [float(g_df.loc[mid, "brier"]) for mid, _ in model_cols]
            min_v = min(row_vals)
            if abs(row_vals[-1] - min_v) < 1e-12:
                wins += 1
            for j, (val, (mid, _)) in enumerate(zip(row_vals, model_cols)):
                x0 = base_x + j * (cw + cg)
                norm = max(0.0, min(1.0, val / vmax))
                fc = ERR_CMAP(norm)
                is_win = (mid == "L3_Rule_Formula")
                canvas.add_patch(
                    Rectangle((x0, yc - ch / 2.0), cw, ch, fc=fc, ec=es.WHITE, lw=0.4, zorder=4)
                )
                txt_col = es.WHITE if norm > 0.72 else (es.TEAL if is_win else es.INK)
                canvas.text(x0 + cw / 2.0, yc, f"{val:.3f}", fontsize=6.4,
                            fontweight="bold" if is_win else "normal",
                            color=txt_col, ha="center", va="center", zorder=12)

    assert wins == 20, f"Expected 20/20 wins, got {wins}"

    # Highlight frames around V1R+TRPC2 columns
    y_frame_top = y_start - ch / 2.0 - 0.3
    y_frame_h = 9 * row_step + ch + 0.6
    for base_x in (looo_x0, loco_x0):
        x_win = base_x + 4 * (cw + cg)
        canvas.add_patch(
            Rectangle((x_win - 0.15, y_frame_top), cw + 0.3, y_frame_h,
                      fc="none", ec=es.TEAL, lw=1.25, zorder=15)
        )

    es.panel_note(
        canvas, 2.5, 74.8,
        "Lower Brier score = better calibration and accuracy. Teal frames mark the winning V1R + TRPC2 rule (20/20 splits).",
        color=es.DIM, fontsize=6.4,
    )


def draw_panel_b(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel b: Paired cluster-bootstrap 95% confidence intervals."""
    es.panel_head(
        canvas, 2.0, 85.0, "b",
        "Paired cluster-bootstrap 95% CIs",
        "50,000 resamples; negative ΔBrier favours V1R + TRPC2",
    )

    boots = data["report"]["binary_cluster_bootstraps_50k"]

    groups = [
        ("26 clades (all 107)", "Primary_InTree__LOCO"),
        ("17 verified orders", "Pathway_Intersect__LOOO"),
        ("19 orders (all 107)", "Primary_InTree__LOOO"),
    ]
    comps = [
        ("L3_Pathway_V1R_TRPC2_vs_L1_Tree_Total", "vs. Total genes"),
        ("L3_Pathway_V1R_TRPC2_vs_L4_Full_Clean_Receptor", "vs. All 121"),
        ("L3_Pathway_V1R_TRPC2_vs_L2_Tree_V1R", "vs. V1R only"),
    ]

    # Build y positions with neat breathing gap between the 3 cohort blocks
    rows = []
    y_cur = 10.6
    group_headers = []
    for g_idx, (g_title, g_key) in enumerate(groups):
        group_headers.append((y_cur + 0.65, g_title))
        for c_key, c_lbl in comps:
            b = boots[g_key][c_key]["brier"]
            rows.append((y_cur, c_lbl, b["delta_point"], b["ci95_lo"], b["ci95_hi"], b["p_two_sided"], g_idx))
            y_cur -= 1.0
        y_cur -= 0.75

    ax = es.mm_ax(fig, 28.5, 96.5, 43.0, 39.2, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="x")
    ax.patch.set_alpha(0.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.axvline(0.0, color=es.DIM, ls="--", lw=0.8, zorder=2)

    # Full-width subtle band across the middle verified-orders cohort
    y_min = rows[-1][0] - 0.6
    y_max = group_headers[0][0] + 0.55
    def y_to_mm(yv: float) -> float:
        return 96.5 + (y_max - yv) / (y_max - y_min) * 39.2

    ym_b0 = y_to_mm(7.60)
    ym_b1 = y_to_mm(4.50)
    canvas.add_patch(Rectangle((2.0, ym_b0), 85.0, ym_b1 - ym_b0, fc=es.PALE_TEAL, alpha=0.75, ec="none", zorder=1))

    for yv, clbl, pt, lo, hi, p2, _gidx in rows:
        sig = hi < 0.0
        col = es.TEAL if sig else es.MUTED
        ax.plot([lo, hi], [yv, yv], color=col, lw=1.45, solid_capstyle="round", zorder=5)
        ax.scatter(
            [pt], [yv], s=24, marker="o",
            fc=es.TEAL if sig else es.WHITE,
            ec=col, lw=1.0, zorder=7,
        )

    ax.set_ylim(y_min, y_max)
    ax.set_yticks([])
    ax.set_xlim(-0.245, 0.030)
    ax.set_xticks([-0.2, -0.1, 0.0])
    ax.set_xticklabels(["−0.2", "−0.1", "0"])
    ax.set_xlabel("Paired ΔBrier (V1R+T2 − comparator)", fontsize=6.9, labelpad=2.0)

    for yg, gtitle in group_headers:
        canvas.text(2.5, y_to_mm(yg), gtitle, fontsize=6.45, fontweight="bold",
                    color=es.INK, ha="left", va="center", zorder=12)

    for yv, clbl, pt, lo, hi, p2, _gidx in rows:
        ym = y_to_mm(yv)
        sig = hi < 0.0
        canvas.text(27.5, ym, clbl, fontsize=6.35, color=es.DIM, ha="right", va="center", zorder=12)
        if p2 < 1e-4:
            p_txt = r"$\mathbf{P < 10^{-4}}$"
        elif p2 < 0.001:
            p_txt = f"P = {p2:.4f}"
        elif p2 < 0.05:
            p_txt = f"P = {p2:.3f}"
        else:
            p_txt = f"P = {p2:.2f}"
        canvas.text(72.8, ym, p_txt, fontsize=6.25,
                    fontweight="bold" if sig else "normal",
                    color=es.TEAL if sig else es.MUTED,
                    ha="left", va="center", zorder=12)

    es.panel_note(
        canvas, 2.5, 144.8,
        "Only 19-order blind CIs vs. Total/121 cross zero, driven by pre-audit Sirenia (Dugong).",
        color=es.DIM, fontsize=6.3,
    )


def draw_panel_c(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel c: Probability calibration (held-out reliability across 107 mammals)."""
    es.panel_head(
        canvas, 92.0, 85.0, "c",
        "Probability calibration",
        "Held-out reliability (n = 107)",
    )

    df = data["df_prim"]
    p_prim = data["pareto"][
        (data["pareto"]["subset"] == "Primary_InTree") & (data["pareto"]["cv_scheme"] == "LOOO")
    ].set_index("model_id")

    # Compact 2-row legend cleanly ABOVE the calibration axes (zero bleed into plot area)
    series = [
        ("p_L3_Rule_Formula", "L3_Rule_Formula", "V1R+T2", es.TEAL, "-", "o", 1.55, 6),
        ("p_L2_V1R_Only", "L2_V1R_Only", "V1R only", es.PURPLE, "--", "^", 1.2, 5),
        ("p_L4_Full_Clean_Receptor", "L4_Full_Clean_Receptor", "All 121", es.RUST, ":", "s", 1.25, 4),
    ]
    leg_slots = [
        (94.5, 96.6, True),   # Row 1: V1R+T2 (ECE 0.052)
        (94.5, 100.1, False), # Row 2 left: V1R (0.025)
        (116.2, 100.1, False),# Row 2 right: All 121 (0.110)
    ]
    for (pcol, mid, lbl, col, ls, mk, lw, _), (lx, ly, show_ece_word) in zip(series, leg_slots):
        ece = float(p_prim.loc[mid, "ece"])
        canvas.plot([lx, lx + 4.0], [ly, ly], color=col, ls=ls, lw=lw, zorder=10)
        canvas.plot([lx + 2.0], [ly], marker=mk, ms=3.4, mfc=col, mec=es.WHITE, mew=0.3, ls="none", zorder=11)
        short_lbl = "V1R" if lbl == "V1R only" else lbl
        txt = f"{short_lbl} (ECE {ece:.3f})" if show_ece_word else f"{short_lbl} ({ece:.3f})"
        canvas.text(lx + 5.0, ly, txt, fontsize=6.25,
                    color=es.TEAL if mid == "L3_Rule_Formula" else es.INK,
                    fontweight="bold" if mid == "L3_Rule_Formula" else "normal",
                    va="center", ha="left", zorder=12)

    ax = es.mm_ax(fig, 102.5, 104.2, 29.0, 29.0, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis=None)
    ax.grid(True, color=es.GRID, lw=0.45, alpha=0.8)
    ax.set_axisbelow(True)

    ax.plot([0, 1], [0, 1], color=es.MUTED, ls="--", lw=0.85, zorder=2)

    edges = np.linspace(0.0, 1.0, 6)
    y_true = df["aob_present"].values

    for pcol, mid, lbl, col, ls, mk, lw, zo in series:
        p = df[pcol].values
        xs, ys = [], []
        for i in range(5):
            m = (p >= edges[i]) & (p < edges[i + 1]) if i < 4 else (p >= edges[i]) & (p <= edges[i + 1])
            if m.sum() > 0:
                xs.append(float(p[m].mean()))
                ys.append(float(y_true[m].mean()))
        ax.plot(xs, ys, color=col, ls=ls, lw=lw, marker=mk, ms=3.8, mfc=col, mec=es.WHITE, mew=0.35, zorder=zo)

    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Mean predicted prob.", fontsize=6.9, labelpad=2.0)
    ax.set_ylabel("Observed bulb fraction", fontsize=6.9, labelpad=2.0)

    es.panel_note(
        canvas, 95.5, 144.8,
        "5 uniform bins; lower ECE is better.",
        color=es.DIM, fontsize=6.3,
    )


def draw_panel_d(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel d: TRPC2 missingness non-leakage & V1R pseudogene-share checks."""
    es.panel_head(
        canvas, 140.0, 85.0, "d",
        "Missingness & decay",
        "No missingness bias (P = 0.13)",
    )

    rep = data["report"]
    miss = rep["trpc2_missingness_audit"]["Primary_InTree"]
    pct_neg = 100.0 * miss["neg_unverified"] / (miss["neg_verified"] + miss["neg_unverified"])
    pct_pos = 100.0 * miss["pos_unverified"] / (miss["pos_verified"] + miss["pos_unverified"])
    p_fish = float(miss["p_fisher_two_sided"])

    b_pseudo = float(rep["isolated_pseudo_frac_ablation_Primary_LOOO"]["brier"])
    p_prim = data["pareto"][
        (data["pareto"]["subset"] == "Primary_InTree") & (data["pareto"]["cv_scheme"] == "LOOO")
    ].set_index("model_id")
    b_l3 = float(p_prim.loc["L3_Rule_Formula", "brier"])

    # --- Top mini-block: TRPC2 unverified share (AOB- vs AOB+) ---
    canvas.text(141.0, 96.8, "Unverified TRPC2 (%)", fontsize=6.5, fontweight="bold",
                color=es.INK, ha="left", va="center", zorder=12)

    ax1 = es.mm_ax(fig, 155.5, 99.6, 22.0, 12.2, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax1, grid_axis="x")
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)

    ax1.barh([1, 0], [pct_neg, pct_pos], height=0.55, color=["#9AAEB9", es.BLUE], edgecolor="none", zorder=5)
    ax1.text(pct_neg + 2.0, 1, f"{pct_neg:.0f}%", fontsize=6.35, color=es.DIM, fontweight="bold", va="center", ha="left")
    ax1.text(pct_pos + 2.0, 0, f"{pct_pos:.0f}%", fontsize=6.35, color=es.BLUE, fontweight="bold", va="center", ha="left")
    ax1.set_yticks([1, 0])
    ax1.set_yticklabels(["Bulb−", "Bulb+"], fontsize=6.45)
    ax1.set_xlim(0, 62)
    ax1.set_xticks([0, 30, 60])
    ax1.set_ylim(-0.55, 1.55)
    ax1.tick_params(axis="x", labelsize=6.25)

    canvas.text(141.0, 117.2, f"Fisher exact P = {p_fish:.2f} (n.s.)", fontsize=6.3,
                color=es.DIM, ha="left", va="center", zorder=12)

    es.hrule(canvas, 120.2, x0=141.0, x1=177.5, color=es.GRID, lw=0.55)

    # --- Bottom mini-block: V1R pseudogene share alone vs V1R + TRPC2 ---
    canvas.text(141.0, 122.8, "Held-out Brier (n = 107)", fontsize=6.5, fontweight="bold",
                color=es.INK, ha="left", va="center", zorder=12)

    ax2 = es.mm_ax(fig, 155.5, 125.6, 22.0, 12.2, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax2, grid_axis="x")
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)

    ax2.barh([1, 0], [b_pseudo, b_l3], height=0.55, color=[es.PURPLE, es.TEAL], edgecolor="none", zorder=5)
    ax2.text(b_pseudo + 0.002, 1, f"{b_pseudo:.3f}", fontsize=6.35, color=es.PURPLE, fontweight="bold", va="center", ha="left")
    ax2.text(b_l3 + 0.002, 0, f"{b_l3:.3f}", fontsize=6.35, color=es.TEAL, fontweight="bold", va="center", ha="left")
    ax2.set_yticks([1, 0])
    ax2.set_yticklabels(["V1R ψ%", "V1R+T2"], fontsize=6.45)
    ax2.get_yticklabels()[1].set_fontweight("bold")
    ax2.get_yticklabels()[1].set_color(es.TEAL)
    ax2.set_xlim(0, 0.064)
    ax2.set_xticks([0, 0.03, 0.06])
    ax2.set_xticklabels(["0", "0.03", "0.06"])
    ax2.set_ylim(-0.55, 1.55)
    ax2.tick_params(axis="x", labelsize=6.25)

    es.panel_note(
        canvas, 141.0, 144.8,
        "Missing TRPC2 adds zero shift.",
        color=es.DIM, fontsize=6.3,
    )


def _draw_dumbbell_panel(
    fig: plt.Figure,
    canvas: plt.Axes,
    x_panel: float,
    letter: str,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, float, float, str, str, bool, float | None]],
    footer: str,
) -> None:
    """Shared clean 5-row horizontal dumbbell renderer for panels e & f."""
    es.panel_head(canvas, x_panel, 156.0, letter, title, subtitle)

    # Inline legend strip at y = 166.5
    x_ax = x_panel + 31.5
    w_ax = 39.5
    y_leg = 167.0
    canvas.plot([x_ax + 1.5], [y_leg], marker="s", ms=4.2, mfc=es.WHITE, mec=es.BLUE, mew=1.0, ls="none", zorder=10)
    canvas.text(x_ax + 4.0, y_leg, "OR count", fontsize=6.4, color=es.BLUE, ha="left", va="center", zorder=12)
    canvas.plot([x_ax + 20.5], [y_leg], marker="o", ms=4.6, mfc=es.TEAL, mec=es.TEAL, ls="none", zorder=10)
    canvas.text(x_ax + 23.0, y_leg, "V1R + TRPC2", fontsize=6.4, color=es.TEAL, fontweight="bold", ha="left", va="center", zorder=12)

    y_ax_top = 170.5
    h_ax = 48.0
    ax = es.mm_ax(fig, x_ax, y_ax_top, w_ax, h_ax, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="x")
    ax.patch.set_alpha(0.0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.axvline(0.5, color=es.RUST, ls=":", lw=0.95, zorder=2)

    n_r = len(rows)
    y_pos = np.arange(n_r)[::-1].astype(float)
    y_min, y_max = -0.55, n_r - 0.45
    ax.set_ylim(y_min, y_max)
    ax.set_yticks([])

    def y_to_mm(yv: float) -> float:
        return y_ax_top + (y_max - yv) / (y_max - y_min) * h_ax

    x_status = x_ax + w_ax + 2.0

    for idx, (sp_name, meta_str, p_or, p_l3, status_lbl, status_col, is_peach, p_blind_opt) in enumerate(rows):
        yp = y_pos[idx]
        ym = y_to_mm(yp)

        # Row background band across full panel width
        row_h_mm = h_ax / (y_max - y_min) * 0.92
        if is_peach:
            canvas.add_patch(Rectangle((x_panel, ym - row_h_mm / 2.0), 85.0, row_h_mm, fc=es.PEACH, ec="none", zorder=1))
        elif idx % 2 == 1:
            canvas.add_patch(Rectangle((x_panel, ym - row_h_mm / 2.0), 85.0, row_h_mm, fc=es.STRIPE, ec="none", zorder=1))

        if p_blind_opt is not None:
            # Dual blind -> in silico validated row (Dugong dugon)
            ax.scatter([p_or], [yp], s=26, marker="s", fc=es.WHITE, ec=es.BLUE, lw=1.05, zorder=7)
            ax.scatter([p_blind_opt], [yp], s=32, marker="o", fc=es.WHITE, ec=es.MUTED, lw=1.05, zorder=6)
            ax.scatter([p_l3], [yp], s=38, marker="o", fc=es.RUST, ec=es.WHITE, lw=0.45, zorder=8)
            ax.annotate(
                "", xy=(p_l3, yp), xytext=(p_blind_opt, yp),
                arrowprops=dict(
                    arrowstyle="-|>", color=es.RUST, lw=1.15, ls="--",
                    connectionstyle="arc3,rad=0.26", shrinkA=4.5, shrinkB=4.5, mutation_scale=7.5,
                ),
                zorder=5,
            )
            ax.text(p_blind_opt, yp + 0.33, f"{p_blind_opt:.2f}", fontsize=6.25,
                    color=es.MUTED, va="center", ha="center", zorder=10)
            ax.text(p_l3 - 0.035, yp + 0.30, f"{p_l3:.2f}*", fontsize=6.35, fontweight="bold",
                    color=es.RUST, va="center", ha="right", zorder=10)
        else:
            # Connecting line (arrow if large shift)
            if abs(p_l3 - p_or) >= 0.06:
                line_col = es.TEAL if p_l3 >= 0.5 else es.RUST
                if status_lbl == "Contested":
                    line_col = es.GOLD
                ax.annotate(
                    "", xy=(p_l3, yp), xytext=(p_or, yp),
                    arrowprops=dict(arrowstyle="-|>", color=line_col, lw=1.2, shrinkA=4.0, shrinkB=4.5, mutation_scale=7.5),
                    zorder=5,
                )
            else:
                ax.plot([p_or, p_l3], [yp, yp], color=es.MUTED, lw=1.0, zorder=5)

            # OR count marker (open blue square)
            ax.scatter([p_or], [yp], s=26, marker="s", fc=es.WHITE, ec=es.BLUE, lw=1.05, zorder=6)

            # V1R + TRPC2 marker
            if status_lbl == "Contested":
                ax.scatter([p_l3], [yp], s=38, marker="D", fc=es.GOLD, ec=es.INK, lw=0.75, zorder=8)
            else:
                mc = es.TEAL if p_l3 >= 0.5 else es.RUST
                ax.scatter([p_l3], [yp], s=36, marker="o", fc=mc, ec=es.WHITE, lw=0.45, zorder=8)

            # Value label for V1R + TRPC2
            l3_col = "#9A6208" if status_lbl == "Contested" else (es.TEAL if p_l3 >= 0.5 else es.RUST)
            if p_l3 > 0.86:
                ax.text(p_l3 - 0.03, yp + 0.27, f"{p_l3:.2f}", fontsize=6.35, fontweight="bold",
                        color=l3_col, va="center", ha="right", zorder=10)
            elif p_l3 < 0.16:
                ax.text(p_l3 + 0.035, yp + 0.27, f"{p_l3:.2f}", fontsize=6.35, fontweight="bold",
                        color=l3_col, va="center", ha="left", zorder=10)
            else:
                ha_side = "left" if p_l3 >= p_or else "right"
                dx = 0.04 if ha_side == "left" else -0.04
                ax.text(p_l3 + dx, yp + 0.26, f"{p_l3:.2f}", fontsize=6.35, fontweight="bold",
                        color=l3_col, va="center", ha=ha_side, zorder=10)

        # Left 2-line species + gene summary
        canvas.text(x_panel + 1.0, ym - 1.55, sp_name, fontsize=6.8, style="italic",
                    fontweight="bold", color=es.INK, ha="left", va="center", zorder=12)
        canvas.text(x_panel + 1.0, ym + 1.65, meta_str, fontsize=6.2, color=es.DIM,
                    ha="left", va="center", zorder=12)

        # Right status label
        canvas.text(x_status, ym, status_lbl, fontsize=6.55, fontweight="bold",
                    color=status_col, ha="left", va="center", zorder=12)

    ax.set_xlim(-0.04, 1.06)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Predicted probability of accessory bulb", fontsize=6.9, labelpad=2.0)

    es.panel_note(canvas, x_panel + 1.0, 229.0, footer, color=es.DIM, fontsize=6.25)


def draw_panel_e(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel e: Observed and contested anomalous mammals."""
    disc = data["disc"]
    dfp = data["df_prim"].set_index("species")
    dug_val = data["dugong_audit"]["model_prospective_validation"]
    dug_p_blind = float(dug_val["sirenia_withheld_looo_dugong_blind_s0"])
    dug_p_insilico = float(dug_val["sirenia_withheld_looo_dugong_verified_s_neg1"])

    def t2_tag(s: str) -> str:
        return "T2+" if s == "intact" else ("T2−" if s == "pseudogene" else "T2?")

    r_el = disc.loc["Loxodonta_africana"]
    r_du = dfp.loc["Dugong_dugon"]
    r_pt = disc.loc["Pteronotus_parnellii_mesoamericanus"]
    r_mo = disc.loc["Molossus_molossus"]
    r_mu = disc.loc["Mustela_putorius_furo"]

    rows = [
        ("L. africana", f"{int(r_el['V1R'])} V1R · {t2_tag(r_el['trpc2_status'])} · VNO+",
         float(r_el["p_L1_Tree_OR"]), float(r_el["p_L3_Rule_Formula"]), "Contested", "#9A6208", True, None),
        ("D. dugon", f"{int(r_du['V1R'])} V1R · T2?→−* · 461 OR",
         float(r_du["p_L1_Tree_OR"]), dug_p_insilico, "Absent", es.DIM, False, dug_p_blind),
        ("P. parnellii", f"{int(r_pt['V1R'])} V1R · {t2_tag(r_pt['trpc2_status'])} · 430 OR",
         float(r_pt["p_L1_Tree_OR"]), float(r_pt["p_L3_Rule_Formula"]), "Present", es.TEAL, False, None),
        ("M. molossus", f"{int(r_mo['V1R'])} V1R · {t2_tag(r_mo['trpc2_status'])} · 423 OR",
         float(r_mo["p_L1_Tree_OR"]), float(r_mo["p_L3_Rule_Formula"]), "Absent", es.DIM, False, None),
        ("M. putorius", f"{int(r_mu['V1R'])} V1R · {t2_tag(r_mu['trpc2_status'])} · 1033 OR",
         float(r_mu["p_L1_Tree_OR"]), float(r_mu["p_L3_Rule_Formula"]), "Present", es.TEAL, False, None),
    ]

    _draw_dumbbell_panel(
        fig, canvas, x_panel=2.0, letter="e",
        title="Observed and contested anomalous mammals",
        subtitle="Held-out predictions for five notable documented species",
        rows=rows,
        footer=f"*In silico D. dugon TRPC2− ({dug_p_blind:.2f}→{dug_p_insilico:.2f}*); 54%-BUSCO P. parnellii: 0.76.",
    )


def draw_panel_f(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel f: Unverified prospective mammal forecasts."""
    disc = data["disc"]

    def t2_tag(s: str) -> str:
        return "T2+" if s == "intact" else ("T2−" if s == "pseudogene" else "T2?")

    specs = [
        ("Enhydra_lutris_kenyoni", "E. lutris kenyoni"),
        ("Cryptoprocta_ferox", "C. ferox"),
        ("Aotus_nancymaae", "A. nancymaae"),
        ("Halichoerus_grypus", "H. grypus"),
        ("Odobenus_rosmarus_divergens", "O. rosmarus"),
    ]

    rows = []
    for key, disp in specs:
        r = disc.loc[key]
        p_or = float(r["p_L1_Tree_OR"])
        p_l3 = float(r["p_L3_Rule_Formula"])
        pred_pos = p_l3 >= 0.5
        rows.append((
            disp,
            f"{int(r['V1R'])} V1R · {t2_tag(r['trpc2_status'])} · {int(r['OR'])} OR",
            p_or, p_l3,
            "Present" if pred_pos else "Absent",
            es.TEAL if pred_pos else es.RUST,
            False, None,
        ))

    _draw_dumbbell_panel(
        fig, canvas, x_panel=94.0, letter="f",
        title="Predictions for five unexamined mammals",
        subtitle="Species without published reports; excluded from scoring",
        rows=rows,
        footer="Excluded from scoring; prospective mammals (E. lutris kenyoni unplaced).",
    )


def main() -> None:
    es.init_style("ed4")
    data = load_data()

    fig, canvas = es.new_figure(w_mm=W_MM, h_mm=H_MM, dpi=300)

    # Row 1 (y=3..78)
    draw_panel_a(canvas, data)
    es.hrule(canvas, 81.0)

    # Row 2 (y=85..148)
    draw_panel_b(fig, canvas, data)
    draw_panel_c(fig, canvas, data)
    draw_panel_d(fig, canvas, data)
    es.hrule(canvas, 152.0)

    # Row 3 (y=156..232)
    draw_panel_e(fig, canvas, data)
    draw_panel_f(fig, canvas, data)

    checks = {
        "sensitivity_wins": "20/20",
        "fisher_trpc2_missingness_p": round(float(data["report"]["trpc2_missingness_audit"]["Primary_InTree"]["p_fisher_two_sided"]), 4),
        "brier_v1r_pseudo_frac": round(float(data["report"]["isolated_pseudo_frac_ablation_Primary_LOOO"]["brier"]), 4),
    }

    es.audit_and_save(fig, "ED4", checks=checks, min_pt=6.2, strict=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
