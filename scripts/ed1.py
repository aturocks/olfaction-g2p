#!/usr/bin/env python3
"""Extended Data Figure 1: BUSCO completeness, genome size, intact receptor totals, and eight-trait ecological benchmark."""

from __future__ import annotations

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
FIG_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(FIG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from style import (  # noqa: E402
    BLUE,
    DIM,
    GOLD,
    GRID,
    INK,
    MUTED,
    PALE_TEAL,
    PEACH,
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
from src.features import load_clean_panel  # noqa: E402

W_MM = 180.0
H_MM = 229.0

# Evolutionary order of all 11 vertebrate classes (plain English labels matching original Fig 4a)
CLASS_ORDER: list[tuple[str, str]] = [
    ("Agnatha", "Jawless fishes"),
    ("Chondrichthyes", "Cartilaginous fishes"),
    ("Actinopterygii", "Ray-finned fishes"),
    ("Coelacanth", "Coelacanth"),
    ("Dipnoi", "Lungfishes"),
    ("Amphibia", "Amphibians"),
    ("Lepidosauria", "Lepidosaurs"),
    ("Turtle", "Turtles"),
    ("Crocodilia", "Crocodilians"),
    ("Aves", "Birds"),
    ("Mammalia", "Mammals"),
]


def draw_dot_strip_row(
    ax: plt.Axes,
    row_i: int,
    vals: np.ndarray,
    rng: np.random.Generator,
    *,
    dot_color: str = BLUE,
    median_color: str = INK,
    iqr_color: str | None = None,
    xmin: float | None = None,
    xmax: float | None = None,
) -> tuple[float, float, float] | None:
    """Draw original Fig 4a style horizontal 1-dot-per-genome strip + IQR bar + vertical median tick."""
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    q25, q50, q75 = np.percentile(v, [25, 50, 75])

    v_plot = v
    if xmin is not None:
        v_plot = v_plot[v_plot >= xmin]
    if xmax is not None:
        v_plot = v_plot[v_plot <= xmax]

    n_plot = len(v_plot)
    if n_plot > 0:
        if n_plot > 25:
            jit = rng.normal(0.0, 0.145, size=n_plot)
            jit = np.clip(jit, -0.32, 0.32)
            ax.scatter(
                v_plot, row_i + jit,
                s=4.5, color=dot_color, alpha=0.26,
                edgecolors="none", rasterized=True, zorder=3,
            )
        elif n_plot > 3:
            jit = rng.uniform(-0.18, 0.18, size=n_plot)
            ax.scatter(
                v_plot, row_i + jit,
                s=10.5, color=dot_color, alpha=0.72,
                edgecolors=WHITE, lw=0.30, zorder=3.5,
            )
        else:
            jit = np.linspace(-0.08, 0.08, n_plot) if n_plot > 1 else np.zeros(1)
            ax.scatter(
                v_plot, row_i + jit,
                s=16.0, color=dot_color, alpha=0.92,
                edgecolors=INK, lw=0.45, zorder=4,
            )

    bar_col = iqr_color or tint(dot_color, 0.45)
    if len(v) >= 3:
        ax.plot([q25, q75], [row_i, row_i], color=bar_col, lw=3.2, solid_capstyle="butt", zorder=4.2)
    elif len(v) == 2:
        ax.plot([v.min(), v.max()], [row_i, row_i], color=bar_col, lw=1.4, solid_capstyle="butt", zorder=4.2)
    ax.plot([q50, q50], [row_i - 0.34, row_i + 0.34], color=median_color, lw=1.35, zorder=5)
    return (float(q25), float(q50), float(q75))


def main() -> None:
    init_style("ed1")
    rng = np.random.default_rng(42)

    # Load verified datasets
    panel = load_clean_panel(ROOT, include_sequence=False, verify_checksums=True)
    df = pd.read_csv(ROOT / "data" / "inputs" / "vertebrate_panel.csv")
    eco = pd.read_csv(ROOT / "results" / "scaling" / "ecology_clean_audit.csv")
    assert len(df) == 2209

    busco = panel.get_confound_column("busco_quality")
    log10_gs = panel.get_confound_column("log10_genome_size")
    extra = pd.DataFrame({"busco": busco, "busco_pct": busco * 100.0, "log10_gs": log10_gs}, index=df.index)
    df = pd.concat([df, extra], axis=1)

    n_b85 = int((df["busco"] >= 0.85).sum())
    n_b90 = int((df["busco"] >= 0.90).sum())
    assert n_b85 == 1412 and n_b90 == 1175

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    # PANEL a: Genome assembly completeness across all 11 vertebrate classes
    panel_head(
        canvas, 2.0, 2.5, "a",
        "Genome assembly completeness across all 11 vertebrate classes",
        f"BUSCO completeness for 2,209 genomes; dashed lines mark 85% (n = {n_b85:,}) and 90% (n = {n_b90:,}) tiers",
    )

    # Compact inline key (exact original Fig 4a style)
    canvas.scatter([6.8], [12.3], s=14, color=BLUE, edgecolor="none", zorder=10)
    canvas.text(8.8, 12.3, "One genome", fontsize=6.4, color=DIM, ha="left", va="center", zorder=10)
    canvas.plot([28.0, 32.0], [12.3, 12.3], color=tint(BLUE, 0.45), lw=3.0, solid_capstyle="butt", zorder=10)
    canvas.text(33.6, 12.3, "IQR", fontsize=6.4, color=DIM, ha="left", va="center", zorder=10)
    canvas.plot([43.5, 43.5], [11.2, 13.4], color=INK, lw=1.35, zorder=10)
    canvas.text(45.5, 12.3, "Median", fontsize=6.4, color=DIM, ha="left", va="center", zorder=10)

    # Column headers above panel a strip table
    y_hdr_a = 17.2
    canvas.text(6.0, y_hdr_a, "Vertebrate class", fontsize=6.6, fontweight="bold", color=INK, ha="left", va="bottom", zorder=10)
    canvas.text(44.5, y_hdr_a, "n", fontsize=6.6, fontweight="bold", color=INK, ha="right", va="bottom", zorder=10)
    canvas.text(55.5, y_hdr_a, "≥85%", fontsize=6.6, fontweight="bold", color=TEAL, ha="right", va="bottom", zorder=10)
    canvas.text(177.2, y_hdr_a, "Median", fontsize=6.6, fontweight="bold", color=INK, ha="right", va="bottom", zorder=10)

    ax_a_x, ax_a_y, ax_a_w, ax_a_h = 60.0, 18.2, 102.0, 40.5
    ax_a = mm_ax(fig, ax_a_x, ax_a_y, ax_a_w, ax_a_h, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_a, grid_axis="x")
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="y", length=0)
    ax_a.set_yticks([])

    n_cls = len(CLASS_ORDER)
    row_h_a = ax_a_h / n_cls

    # Subtle zebra stripes across full width of panel a
    for i, (cls_key, cls_lbl) in enumerate(CLASS_ORDER):
        y_row_top = ax_a_y + i * row_h_a
        y_row_mid = y_row_top + row_h_a / 2.0
        if i % 2 == 1:
            canvas.add_patch(
                Rectangle((5.0, y_row_top), 173.0, row_h_a, fc=STRIPE, ec="none", zorder=1.5)
            )
            ax_a.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)

        sub = df[df["class"] == cls_key]
        vals_b = sub["busco_pct"].to_numpy(float)
        n_c = len(sub)
        n_c85 = int((sub["busco"] >= 0.85).sum())
        stats = draw_dot_strip_row(
            ax_a, i, vals_b, rng,
            dot_color=RUST if cls_key == "Agnatha" else BLUE,
            median_color=INK,
            xmin=0.0, xmax=100.0,
        )
        med_b = stats[1] if stats else np.nan

        canvas.text(6.0, y_row_mid, cls_lbl, fontsize=6.6, color=INK, ha="left", va="center", zorder=10)
        canvas.text(44.5, y_row_mid, f"{n_c:,}", fontsize=6.5, color=DIM, ha="right", va="center", zorder=10)
        canvas.text(
            55.5, y_row_mid, f"{n_c85:,}",
            fontsize=6.5, color=TEAL if n_c85 > 0 else MUTED,
            fontweight="bold" if n_c85 > 0 else "normal",
            ha="right", va="center", zorder=10,
        )
        canvas.text(
            177.2, y_row_mid, f"{med_b:.1f}%",
            fontsize=6.5, color=INK, fontweight="bold" if med_b >= 90.0 else "normal",
            ha="right", va="center", zorder=10,
        )

    ax_a.axvline(85.0, color=TEAL, ls="--", lw=0.85, zorder=6)
    ax_a.axvline(90.0, color=INK, ls=":", lw=0.85, zorder=6)
    # Tier markers aligned exactly to x=85 and x=90 inside xlim=(0, 101)
    x_85_mm = ax_a_x + (85.0 / 101.0) * ax_a_w
    x_90_mm = ax_a_x + (90.0 / 101.0) * ax_a_w
    canvas.text(x_85_mm - 0.8, y_hdr_a, "85%", fontsize=6.3, fontweight="bold", color=TEAL, ha="right", va="bottom", zorder=10)
    canvas.text(x_90_mm + 0.8, y_hdr_a, "90%", fontsize=6.3, fontweight="bold", color=INK, ha="left", va="bottom", zorder=10)

    ax_a.set_xlim(0.0, 101.0)
    ax_a.set_ylim(n_cls - 0.5, -0.5)
    ax_a.set_xticks([0, 25, 50, 75, 100])
    ax_a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_a.set_xlabel("BUSCO completeness (%)", fontsize=7.0, labelpad=2.0)

    # HORIZONTAL RULE 1
    hrule(canvas, 68.5, x0=2.0, x1=178.0, color=GRID, lw=0.65)

    # PANEL b: Genome size across all 11 vertebrate classes
    panel_head(
        canvas, 2.0, 71.0, "b",
        "Genome size across all 11 vertebrate classes",
        "Log₁₀ genome size in base pairs; lungfishes reach ~37 Gb",
    )

    ax_b_x, ax_b_y, ax_b_w, ax_b_h = 33.5, 83.0, 42.0, 42.5
    ax_b = mm_ax(fig, ax_b_x, ax_b_y, ax_b_w, ax_b_h, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_b, grid_axis="x")
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0, pad=2.2)

    canvas.text(88.5, 81.8, "Median", fontsize=6.5, fontweight="bold", color=INK, ha="right", va="bottom", zorder=10)
    row_h_bc = ax_b_h / n_cls
    n_low_gs = int((df["log10_gs"] < 8.3).sum())

    for i, (cls_key, cls_lbl) in enumerate(CLASS_ORDER):
        y_row_top = ax_b_y + i * row_h_bc
        y_row_mid = y_row_top + row_h_bc / 2.0
        is_lung = cls_key == "Dipnoi"
        if is_lung:
            ax_b.axhspan(i - 0.5, i + 0.5, color=PEACH, zorder=0)
            canvas.add_patch(Rectangle((6.0, y_row_top), 83.2, row_h_bc, fc=PEACH, ec="none", zorder=1.5))
        elif i % 2 == 1:
            ax_b.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)
            canvas.add_patch(Rectangle((6.0, y_row_top), 83.2, row_h_bc, fc=STRIPE, ec="none", zorder=1.5))

        vals_gs = df.loc[df["class"] == cls_key, "log10_gs"].to_numpy(float)
        stats = draw_dot_strip_row(
            ax_b, i, vals_gs, rng,
            dot_color=RUST if is_lung else BLUE,
            median_color=RUST if is_lung else INK,
            xmin=8.3, xmax=10.75,
        )
        med_gb = (10.0 ** stats[1]) / 1e9 if stats else np.nan
        lbl_gb = f"{med_gb:.1f} Gb" if med_gb >= 10.0 else f"{med_gb:.2f} Gb"
        canvas.text(
            88.5, y_row_mid, lbl_gb,
            fontsize=6.4, color=RUST if is_lung else DIM,
            fontweight="bold" if is_lung else "normal",
            ha="right", va="center", zorder=10,
        )

    ax_b.set_yticks(np.arange(n_cls))
    ax_b.set_yticklabels([lbl for _, lbl in CLASS_ORDER], fontsize=6.45, color=INK)
    ax_b.get_yticklabels()[4].set_fontweight("bold")
    ax_b.get_yticklabels()[4].set_color(RUST)
    ax_b.set_ylim(n_cls - 0.5, -0.5)
    ax_b.set_xlim(8.3, 10.75)
    ax_b.set_xticks([8.5, 9.0, 9.5, 10.0, 10.5])
    ax_b.set_xlabel("Log₁₀ genome size (bp)", fontsize=6.9, labelpad=1.8)
    panel_note(
        canvas, 2.0, 134.8,
        f"Excludes {n_low_gs} ultra-fragmented assemblies (< 0.1 Gb, BUSCO < 55%).",
        color=MUTED, fontsize=6.25,
    )

    # PANEL c: Intact olfactory gene totals across classes (BUSCO >= 85%)
    panel_head(
        canvas, 94.0, 71.0, "c",
        "Intact olfactory genes across classes (BUSCO ≥ 85%)",
        f"Median and interquartile range for {n_b85:,} high-completeness genomes",
    )

    ax_c_x, ax_c_y, ax_c_w, ax_c_h = 125.0, 83.0, 41.5, 42.5
    ax_c = mm_ax(fig, ax_c_x, ax_c_y, ax_c_w, ax_c_h, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_c, grid_axis="x")
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0, pad=2.2)

    canvas.text(177.5, 81.8, "Median", fontsize=6.5, fontweight="bold", color=INK, ha="right", va="bottom", zorder=10)
    b85 = df[df["busco"] >= 0.85]

    for i, (cls_key, cls_lbl) in enumerate(CLASS_ORDER):
        y_row_top = ax_c_y + i * row_h_bc
        y_row_mid = y_row_top + row_h_bc / 2.0
        if i % 2 == 1:
            ax_c.axhspan(i - 0.5, i + 0.5, color=STRIPE, zorder=0)
            canvas.add_patch(Rectangle((97.5, y_row_top), 80.5, row_h_bc, fc=STRIPE, ec="none", zorder=1.5))

        sub85 = b85[b85["class"] == cls_key]
        if len(sub85) == 0:
            ax_c.text(
                2.05, i, "no genomes ≥ 85%",
                ha="center", va="center", fontsize=6.25, style="italic", color=MUTED, zorder=4,
            )
            canvas.text(177.5, y_row_mid, "—", fontsize=6.4, color=MUTED, ha="right", va="center", zorder=10)
            continue

        vals_olr = np.log10(sub85["OLR"].to_numpy(float) + 1.0)
        stats = draw_dot_strip_row(
            ax_c, i, vals_olr, rng,
            dot_color=TEAL if cls_key == "Chondrichthyes" else BLUE,
            median_color=INK,
            xmin=0.5, xmax=3.6,
        )
        med_cnt = int(round(np.median(sub85["OLR"].to_numpy(float))))
        canvas.text(
            177.5, y_row_mid, f"{med_cnt:,}",
            fontsize=6.4, color=INK, ha="right", va="center", zorder=10,
        )

    ax_c.set_yticks(np.arange(n_cls))
    ax_c.set_yticklabels([lbl for _, lbl in CLASS_ORDER], fontsize=6.45, color=INK)
    ax_c.set_ylim(n_cls - 0.5, -0.5)
    ax_c.set_xlim(0.55, 3.60)
    ax_c.set_xticks([1.0, 2.0, 3.0])
    ax_c.set_xticklabels(["10", "100", "1,000"])
    ax_c.set_xlabel("Intact olfactory genes + 1 (log scale)", fontsize=6.9, labelpad=1.8)
    panel_note(
        canvas, 94.0, 134.8,
        "Vertical bars show medians; shaded bands show interquartile ranges.",
        color=MUTED, fontsize=6.25,
    )

    # HORIZONTAL RULE 2
    hrule(canvas, 140.0, x0=2.0, x1=178.0, color=GRID, lw=0.65)

    # PANEL d: Records available across eight ecological & life-history traits
    in_tree = df[df["in_tree"] == True]  # noqa: E712
    trait_meta = [
        ("T1_diet", "Diet", False),
        ("T2_habitat_medium", "Habitat", False),
        ("T3_mammal_foraging", "Foraging", False),
        ("T4_mammal_activity", "Activity", False),
        ("T5_fish_salinity", "Fish salinity", False),
        ("T6_fish_depth", "Fish depth", True),
        ("T7_body_mass", "Body mass", True),
        ("T8_longevity", "Longevity", True),
    ]
    dev_counts, test_counts, t_labels = [], [], []
    test_orders: set[str] = set()
    for tcol, tlbl, is_cont in trait_meta:
        ok = in_tree[tcol].notna() if is_cont else (in_tree[tcol] >= 0)
        d_n = int((ok & (in_tree["split"] == "dev")).sum())
        t_n = int((ok & (in_tree["split"] == "locked_holdout")).sum())
        test_orders.update(in_tree.loc[ok & (in_tree["split"] == "locked_holdout"), "order_group"].astype(str))
        dev_counts.append(d_n)
        test_counts.append(t_n)
        t_labels.append(tlbl)

    tot_dev = sum(dev_counts)
    tot_test = sum(test_counts)
    n_orders = len(test_orders)
    assert tot_dev == 5538 and tot_test == 1829 and n_orders == 86

    panel_head(
        canvas, 2.0, 142.5, "d",
        "Records available across eight ecological traits",
        f"{tot_dev:,} training and {tot_test:,} withheld-genus test records across {n_orders} orders",
    )

    ax_d_x, ax_d_y, ax_d_w, ax_d_h = 25.0, 156.5, 40.5, 55.0
    ax_d = mm_ax(fig, ax_d_x, ax_d_y, ax_d_w, ax_d_h, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_d, grid_axis="x")
    ax_d.spines["left"].set_visible(False)
    ax_d.tick_params(axis="y", length=0, pad=2.5)

    yd = np.arange(len(t_labels))
    TEST_TEAL = "#52B7A6"  # brighter teal for color + grayscale contrast against deep BLUE
    ax_d.barh(yd, dev_counts, height=0.58, color="#265A7B", edgecolor="none", zorder=3)
    ax_d.barh(yd, test_counts, left=dev_counts, height=0.58, color=TEST_TEAL, edgecolor=WHITE, lw=0.65, zorder=3)

    canvas.text(76.2, 154.8, "Train", fontsize=6.6, fontweight="bold", color="#265A7B", ha="right", va="bottom", zorder=10)
    canvas.text(87.5, 154.8, "Test", fontsize=6.6, fontweight="bold", color=TEAL, ha="right", va="bottom", zorder=10)

    for i, (dc, tc) in enumerate(zip(dev_counts, test_counts)):
        y_mm_row = ax_d_y + (i + 0.5) * (ax_d_h / len(t_labels))
        canvas.text(76.2, y_mm_row, f"{dc:,}", fontsize=6.5, color="#265A7B", ha="right", va="center", zorder=10)
        canvas.text(87.5, y_mm_row, f"{tc:,}", fontsize=6.5, color=TEAL, ha="right", va="center", zorder=10)

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(t_labels, fontsize=6.7, color=INK)
    ax_d.set_ylim(len(t_labels) - 0.5, -0.5)
    ax_d.set_xlim(0, 1950)
    ax_d.set_xticks([0, 600, 1200, 1800])
    ax_d.set_xlabel("Species per trait", fontsize=7.0, labelpad=2.0)

    panel_note(
        canvas, 2.0, 222.8,
        "Training (1,497 genomes) and held-out genera (490 genomes) on the tree.",
        color=MUTED, fontsize=6.3,
    )

    # PANEL e: Chemoreceptor genomes add minimal signal to general ecology
    def get_eco(mid: str, filt: str) -> pd.Series:
        return eco[(eco["model"] == mid) & (eco["busco_filter"] == filt)].iloc[0]

    base_all = get_eco("KernelBank_Tree_Only", "All_in_tree")
    gs_all = get_eco("KernelBank_Tree_plus_GenomeSize_BUSCO", "All_in_tree")
    cl_all = get_eco("KernelBank_Tree_plus_v2_Clean_Tabular", "All_in_tree")
    gs_85 = get_eco("KernelBank_Tree_plus_GenomeSize_BUSCO", "BUSCO>=0.85_in_tree")
    cl_85 = get_eco("KernelBank_Tree_plus_v2_Clean_Tabular", "BUSCO>=0.85_in_tree")

    assert abs(float(cl_all["gain_vs_tree_pct"]) - 1.128) < 0.02
    assert abs(float(cl_85["gain_vs_tree_pct"]) - 0.290) < 0.02

    panel_head(
        canvas, 94.0, 142.5, "e",
        "Chemoreceptors add minimal signal to general ecology",
        "Error reduction vs. phylogeny alone (1,829 withheld records)",
    )

    # Inline legend above Panel e plot
    y_leg_e = 153.2
    canvas.plot([99.0, 103.5], [y_leg_e, y_leg_e], color=TEAL, lw=1.4, zorder=10)
    canvas.scatter([101.25], [y_leg_e], s=18, color=TEAL, edgecolor=WHITE, lw=0.45, zorder=11)
    canvas.text(105.0, y_leg_e, "Intact receptors", fontsize=6.4, color=INK, ha="left", va="center", zorder=10)

    canvas.plot([130.5, 135.0], [y_leg_e, y_leg_e], color=GOLD, lw=1.2, zorder=10)
    canvas.scatter([132.75], [y_leg_e], s=16, marker="D", facecolor=WHITE, edgecolor=GOLD, lw=0.95, zorder=11)
    canvas.text(136.5, y_leg_e, "Genome size + BUSCO", fontsize=6.4, color=INK, ha="left", va="center", zorder=10)
    canvas.text(177.8, y_leg_e, "Receptors", fontsize=6.35, fontweight="bold", color=TEAL, ha="right", va="center", zorder=10)

    ax_e_x, ax_e_y, ax_e_w, ax_e_h = 119.5, 156.5, 38.5, 55.0
    ax_e = mm_ax(fig, ax_e_x, ax_e_y, ax_e_w, ax_e_h, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_e, grid_axis="x")
    ax_e.spines["left"].set_visible(False)
    ax_e.tick_params(axis="y", length=0, pad=2.5)

    ax_e.axvline(0.0, color=INK, ls="--", lw=0.75, zorder=1)
    ax_e.axhspan(-0.55, 1.55, color=PALE_TEAL, zorder=0)
    ax_e.axhline(1.55, color=GRID, lw=0.75, zorder=1)

    # Top 2 summary rows (overall & BUSCO >= 85%) with 95% genus-bootstrap CIs
    macro_rows = [
        (0.0, "All records\n(1,829)", cl_all, gs_all, "+1.1%, P = 0.24"),
        (1.0, "BUSCO ≥ 85%\n(1,243)", cl_85, gs_85, "+0.3%, P = 0.45"),
    ]
    # Individual 8 ecological traits sorted by receptor gain
    indiv_rows = []
    for tcol, tlbl, _ in trait_meta:
        d_cl = (float(base_all[tcol]) - float(cl_all[tcol])) / float(base_all[tcol]) * 100.0
        d_gs = (float(base_all[tcol]) - float(gs_all[tcol])) / float(base_all[tcol]) * 100.0
        indiv_rows.append((tcol, tlbl, d_cl, d_gs))
    indiv_rows.sort(key=lambda r: r[2], reverse=True)

    y_traits = 2.20 + np.arange(len(indiv_rows)) * 0.85
    y_top_lim = -0.60
    y_bot_lim = float(y_traits[-1]) + 0.55

    def y_data_to_mm(y_val: float) -> float:
        return ax_e_y + ((y_val - y_top_lim) / (y_bot_lim - y_top_lim)) * ax_e_h

    for yi, _, r_cl, r_gs, tag in macro_rows:
        g_cl = float(r_cl["gain_vs_tree_pct"])
        lo_cl, hi_cl = float(r_cl["genus_ci95_lo"]), float(r_cl["genus_ci95_hi"])
        ax_e.plot([lo_cl, hi_cl], [yi - 0.16, yi - 0.16], color=TEAL, lw=1.65, solid_capstyle="round", zorder=3)
        ax_e.scatter([g_cl], [yi - 0.16], s=24, color=TEAL, edgecolor=WHITE, lw=0.55, zorder=4)

        g_gs = float(r_gs["gain_vs_tree_pct"])
        lo_gs, hi_gs = float(r_gs["genus_ci95_lo"]), float(r_gs["genus_ci95_hi"])
        ax_e.plot([lo_gs, hi_gs], [yi + 0.17, yi + 0.17], color=GOLD, lw=1.25, solid_capstyle="round", zorder=2.5)
        ax_e.scatter([g_gs], [yi + 0.17], s=19, marker="D", facecolor=WHITE, edgecolor=GOLD, lw=0.95, zorder=3.5)

        canvas.text(
            177.8, y_data_to_mm(yi), tag,
            fontsize=6.3, fontweight="bold", color=TEAL, ha="right", va="center", zorder=10,
        )

    for idx_t, (_, tlbl, d_cl, d_gs) in enumerate(indiv_rows):
        yi = float(y_traits[idx_t])
        ax_e.plot([d_gs, d_cl], [yi, yi], color=GRID, lw=0.95, zorder=2)
        ax_e.scatter([d_gs], [yi], s=16, marker="D", facecolor=WHITE, edgecolor=GOLD, lw=0.85, zorder=3)
        ax_e.scatter([d_cl], [yi], s=20, color=TEAL, edgecolor=WHITE, lw=0.45, zorder=4)
        sign_txt = f"+{d_cl:.1f}%" if d_cl >= 0 else f"−{abs(d_cl):.1f}%"
        canvas.text(
            177.8, y_data_to_mm(yi), sign_txt,
            fontsize=6.3, color=DIM, ha="right", va="center", zorder=10,
        )

    yticks_e = [0.0, 1.0] + [float(y) for y in y_traits]
    ylabels_e = ["All (1,829)", "BUSCO ≥ 85%"] + [r[1] for r in indiv_rows]
    ax_e.set_yticks(yticks_e)
    ax_e.set_yticklabels(ylabels_e, fontsize=6.45, color=INK)
    for k in (0, 1):
        ax_e.get_yticklabels()[k].set_fontweight("bold")
    ax_e.set_ylim(y_bot_lim, y_top_lim)
    ax_e.set_xlim(-7.5, 13.0)
    ax_e.set_xticks([-5, 0, 5, 10])
    ax_e.set_xticklabels(["−5%", "0%", "+5%", "+10%"])
    ax_e.set_xlabel("Error reduction vs. phylogeny (%)", fontsize=7.0, labelpad=2.0)

    panel_note(
        canvas, 94.0, 222.8,
        "Overall rows show 95% genus-bootstrap CIs; positive favours added features.",
        color=MUTED, fontsize=6.25,
    )

    # Check layout at 300 and 600 DPI and export
    audit_and_save(
        fig,
        "ED1",
        checks={
            "n_genomes": int(len(df)),
            "n_classes": n_cls,
            "n_busco85": n_b85,
            "n_busco90": n_b90,
            "n_train_records": tot_dev,
            "n_test_records": tot_test,
            "n_test_orders": n_orders,
            "eco_all_gain_pct": round(float(cl_all["gain_vs_tree_pct"]), 3),
            "eco_all_p": round(float(cl_all["p_genus_one_sided"]), 4),
            "eco_b85_gain_pct": round(float(cl_85["gain_vs_tree_pct"]), 3),
            "eco_b85_p": round(float(cl_85["p_genus_one_sided"]), 4),
        },
        min_pt=6.2,
        strict=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
