"""Extended Data Figure 5: Three-state mammalian AOB phylogeny, Pagel Monte Carlo null distribution, sensitivity controls, Echinops audit, and 24-order atlas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from Bio import Phylo
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (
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
    panel_note,
    style_ax,
    tint,
)

AOB_DIR = RESULTS_DIR / "aob"
TREE_PATH = ROOT / "data" / "inputs" / "vertebrate_tree.nwk"
MC_CACHE_PATH = RESULTS_DIR / "aob" / "pagel_mc_null_n23_cache.json"

BIP_COL = "#006359"
UNI_COL = "#5597C0"
ABS_COL = RUST
STATE_COL = {"absent": ABS_COL, "uniform": UNI_COL, "bipartite": BIP_COL}


def format_species(sp: str, max_len: int = 21) -> str:
    """Format Genus_species[_subsp] as clean binomial (or G. species when very long)."""
    parts = sp.split("_")
    if len(parts) >= 2:
        full = f"{parts[0]} {parts[1]}"
        if len(full) <= max_len:
            return full
        return f"{parts[0][0]}. {parts[1]}"
    return sp.replace("_", " ")


def main() -> None:
    init_style(hashsalt="ed5")

    # Load AOB outputs and Pagel Monte Carlo null cache
    ts_pareto = pd.read_csv(AOB_DIR / "threestate_aob_pareto.csv")
    ts_preds = pd.read_csv(AOB_DIR / "threestate_aob_predictions.csv")
    pagel = pd.read_csv(AOB_DIR / "pagel_correlated_evolution.csv")
    atlas = pd.read_csv(AOB_DIR / "mammal_501_aob_atlas.csv")

    p56 = ts_preds[ts_preds["subset"] == "ThreeState_Primary"].copy()
    assert len(p56) == 56 and len(atlas) == 501

    mc_data = json.loads(MC_CACHE_PATH.read_text())
    null_lrts = np.asarray(mc_data["null_lrts"], dtype=float)
    assert len(null_lrts) == 500
    pg_n23 = pagel[pagel["test_id"] == "T2_Zonation_Bipartite_vs_V2R_ge4"].iloc[0]
    assert abs(float(np.percentile(null_lrts, 95.0)) - float(pg_n23["mc_null_q95"])) < 0.05
    assert abs(float(mc_data["p_mc"]) - float(pg_n23["p_parametric_mc"])) < 1e-4

    # Prune consensus phylogeny to the 56 mammals
    tree = Phylo.read(str(TREE_PATH), "newick")
    sp56_set = set(p56["species"])
    clade56 = tree.common_ancestor([t for t in tree.get_terminals() if t.name in sp56_set])
    ordered_tips = [t.name for t in clade56.get_terminals() if t.name in sp56_set]
    assert len(ordered_tips) == 56
    p56_idx = p56.set_index("species").loc[ordered_tips]

    # 2. Canvas setup (180 x 238 mm)
    W, H = 180.0, 238.0
    fig, canvas = new_figure(w_mm=W, h_mm=H, dpi=300)

    # Column and row divider lines
    canvas.plot([101.0, 101.0], [3.0, 235.5], color=GRID, lw=0.65, zorder=2)
    hrule(canvas, 58.2, x0=104.0, x1=178.0)
    hrule(canvas, 116.5, x0=104.0, x1=178.0)
    hrule(canvas, 173.0, x0=104.0, x1=178.0)

    halo = [pe.withStroke(linewidth=2.0, foreground=WHITE)]

    # PANEL a (x = 2..98, y = 2.5..235.5 mm): 56-mammal phylogeny + tracks
    panel_head(
        canvas,
        2.0,
        2.5,
        "a",
        "Three-state AOB phylogeny across 56 mammals",
        "11 orders; OR, V1R, V2R counts, TRPC2 status, and bulb state",
    )

    ax_a = mm_ax(fig, 2.2, 13.5, 96.6, 209.5, w_total_mm=W, h_total_mm=H)
    ax_a.set_xlim(0.0, 96.6)
    ax_a.set_ylim(56.5, -1.5)
    ax_a.set_axis_off()

    # Column x-layout inside ax_a (0..96.6 mm) with breathing room between TRPC2 & Bulb
    x_tr0, x_tr1 = 0.4, 15.2
    x_sp = 16.3
    x_or0, x_or1 = 51.6, 60.4
    x_v10, x_v11 = 61.8, 70.6
    x_v20, x_v21 = 72.0, 80.8
    x_t2 = 85.2
    x_st0, x_st1 = 90.4, 96.0

    hdr_y = -0.88
    ax_a.text(x_sp, hdr_y, "Species", fontsize=6.7, fontweight="bold", color=INK, ha="left", va="center")
    ax_a.text((x_or0 + x_or1) / 2.0, hdr_y, "OR", fontsize=6.7, fontweight="bold", color="#B8760E", ha="center", va="center")
    ax_a.text((x_v10 + x_v11) / 2.0, hdr_y, "V1R", fontsize=6.7, fontweight="bold", color=PURPLE, ha="center", va="center")
    ax_a.text((x_v20 + x_v21) / 2.0, hdr_y, "V2R", fontsize=6.7, fontweight="bold", color=TEAL, ha="center", va="center")
    ax_a.text(x_t2, hdr_y, "TRPC2", fontsize=6.5, fontweight="bold", color=DIM, ha="center", va="center")
    ax_a.text((x_st0 + x_st1) / 2.0, hdr_y, "Bulb", fontsize=6.7, fontweight="bold", color=INK, ha="center", va="center")

    for xb in (x_or0, x_v10, x_v20):
        ax_a.plot([xb, xb], [-0.2, 55.6], color=GRID, lw=0.55, zorder=1)

    # Collapse unary nodes and draw pruned time-calibrated phylogeny
    depths = tree.depths()
    d_root = depths[clade56]
    d_max = max(depths[t] for t in clade56.get_terminals() if t.name in sp56_set)
    y_tips = {sp: float(i) for i, sp in enumerate(ordered_tips)}

    def x_phylo(node) -> float:
        return x_tr0 + (x_tr1 - x_tr0) * (depths[node] - d_root) / max(d_max - d_root, 1e-9)

    def build_pruned(node):
        if node.is_terminal():
            return (node, []) if node.name in sp56_set else None
        kept = []
        for ch in node.clades:
            sub = build_pruned(ch)
            if sub is not None:
                kept.append(sub)
        if not kept:
            return None
        if len(kept) == 1:
            return kept[0]
        return (node, kept)

    pruned_root = build_pruned(clade56)

    def draw_pruned(item) -> float:
        node, kids = item
        if not kids:
            return y_tips[node.name]
        kid_ys = [(kn, draw_pruned((kn, kk))) for kn, kk in kids]
        xn = x_phylo(node)
        ax_a.plot([xn, xn], [kid_ys[0][1], kid_ys[-1][1]], color=DIM, lw=0.65, solid_capstyle="round", zorder=2)
        for kn, ky in kid_ys:
            xk = x_tr1 if kn.is_terminal() else x_phylo(kn)
            ax_a.plot([xn, xk], [ky, ky], color=DIM, lw=0.65, solid_capstyle="round", zorder=2)
        return float(np.mean([ky for _, ky in kid_ys]))

    draw_pruned(pruned_root)

    max_or = float(np.log1p(p56_idx["OR"].max()))
    max_v1r = float(np.log1p(p56_idx["V1R"].max()))
    max_v2r = float(np.log1p(p56_idx["V2R"].max()))
    emph_species = {
        "Echinops_telfairi",
        "Equus_caballus",
        "Dugong_dugon",
        "Trichechus_manatus_latirostris",
    }

    for i, sp in enumerate(ordered_tips):
        r = p56_idx.loc[sp]
        yy = float(i)
        st = str(r["aob_state"])
        col_st = STATE_COL[st]

        # Alternating row striping and focal highlight
        if sp in ("Dugong_dugon", "Trichechus_manatus_latirostris", "Equus_caballus"):
            ax_a.add_patch(Rectangle((x_sp - 0.7, yy - 0.48), 96.6 - (x_sp - 0.7), 0.96, facecolor=PEACH, edgecolor="none", zorder=0.25))
        elif st == "bipartite":
            ax_a.add_patch(Rectangle((x_sp - 0.7, yy - 0.48), 96.6 - (x_sp - 0.7), 0.96, facecolor=PALE_TEAL, edgecolor="none", zorder=0.2))
        elif i % 2 == 1:
            ax_a.add_patch(Rectangle((x_sp - 0.7, yy - 0.48), 96.6 - (x_sp - 0.7), 0.96, facecolor=STRIPE, edgecolor="none", zorder=0.1))

        lbl = format_species(sp, max_len=21)
        if sp == "Dugong_dugon":
            lbl += "*"
        is_em = sp in emph_species
        ax_a.text(
            x_sp, yy, lbl,
            fontsize=6.7, style="italic",
            fontweight="bold" if is_em else "normal",
            color=TEAL if (is_em and st == "bipartite") else (BLUE if (is_em and st == "uniform") else (ABS_COL if is_em else INK)),
            ha="left", va="center", zorder=5,
        )

        # Mini-bars: OR (gold), V1R (purple), V2R (teal/blue)
        w_or = (x_or1 - x_or0) * float(np.log1p(r["OR"])) / max_or
        if w_or > 0.12:
            ax_a.add_patch(Rectangle((x_or0, yy - 0.30), w_or, 0.60, facecolor=GOLD, edgecolor="none", zorder=3))

        w_v1 = (x_v11 - x_v10) * float(np.log1p(r["V1R"])) / max_v1r
        if w_v1 > 0.12:
            ax_a.add_patch(Rectangle((x_v10, yy - 0.30), w_v1, 0.60, facecolor=PURPLE, edgecolor="none", zorder=3))

        w_v2 = (x_v21 - x_v20) * float(np.log1p(r["V2R"])) / max_v2r
        if w_v2 > 0.12:
            v2_col = TEAL if int(r["V2R"]) >= 4 else UNI_COL
            ax_a.add_patch(Rectangle((x_v20, yy - 0.30), w_v2, 0.60, facecolor=v2_col, edgecolor="none", zorder=3))

        # TRPC2 glyph
        t2 = str(r["trpc2_status"])
        if t2 == "intact":
            ax_a.scatter(x_t2, yy, s=15, marker="o", facecolors=TEAL, edgecolors=WHITE, linewidths=0.35, zorder=5)
        elif t2 == "pseudogene":
            ax_a.scatter(x_t2, yy, s=14, marker="s", facecolors=ABS_COL, edgecolors=WHITE, linewidths=0.35, zorder=5)
        else:
            ax_a.scatter(x_t2, yy, s=14, marker="^", facecolors=WHITE, edgecolors=DIM, linewidths=0.65, zorder=5)

        # Observed 3-state AOB tile (grayscale-redundant: slash=absent, solid=uniform, split=bipartite)
        tw = x_st1 - x_st0
        if st == "bipartite":
            ax_a.add_patch(Rectangle((x_st0, yy - 0.34), tw * 0.47, 0.68, facecolor=UNI_COL, edgecolor="none", zorder=4))
            ax_a.add_patch(Rectangle((x_st0 + tw * 0.53, yy - 0.34), tw * 0.47, 0.68, facecolor=BIP_COL, edgecolor="none", zorder=4))
            ax_a.add_patch(Rectangle((x_st0, yy - 0.34), tw, 0.68, facecolor="none", edgecolor=BIP_COL, lw=0.45, zorder=4.5))
        elif st == "uniform":
            ax_a.add_patch(Rectangle((x_st0, yy - 0.34), tw, 0.68, facecolor=UNI_COL, edgecolor=WHITE, lw=0.3, zorder=4))
        else:
            ax_a.add_patch(Rectangle((x_st0, yy - 0.34), tw, 0.68, facecolor=tint(ABS_COL, 0.20), edgecolor=ABS_COL, lw=0.55, zorder=4))
            ax_a.plot([x_st0 + 0.5, x_st1 - 0.5], [yy + 0.24, yy - 0.24], color=ABS_COL, lw=0.75, zorder=4.5)

    leg_a = [
        Patch(facecolor=tint(ABS_COL, 0.20), edgecolor=ABS_COL, label="Absent (33)"),
        Patch(facecolor=UNI_COL, edgecolor=WHITE, label="Uniform (14)"),
        Patch(facecolor=BIP_COL, edgecolor=UNI_COL, lw=1.0, label="Bipartite (9)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=WHITE, markersize=4.6, label="Intact"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=ABS_COL, markeredgecolor=WHITE, markersize=4.4, label="Pseudo."),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=WHITE, markeredgecolor=DIM, markersize=4.6, label="Unver."),
    ]
    ax_a.legend(
        handles=leg_a,
        loc="upper center",
        bbox_to_anchor=(0.49, -0.005),
        ncol=6,
        frameon=False,
        fontsize=6.3,
        handlelength=0.80,
        handletextpad=0.22,
        columnspacing=0.42,
        borderpad=0.0,
    )
    canvas.text(
        2.5, 232.6,
        r"*Blind exception: $\mathit{Dugong\ dugon}$ (TRPC2 pseudogene validated in silico). Bars show log(1 + count).",
        fontsize=6.4, color=DIM, ha="left", va="top", zorder=20,
    )

    # PANEL b (x = 104..178, y = 2.5..56 mm): Monte Carlo null test
    panel_head(
        canvas,
        104.0,
        2.5,
        "b",
        "Monte Carlo null test for V2R zonation",
        "500 phylogenetic simulations on the 23-species tree",
    )

    ax_b = mm_ax(fig, 114.8, 14.2, 62.0, 29.5, w_total_mm=W, h_total_mm=H)
    bins_h = np.linspace(0.0, 20.0, 25)
    ax_b.hist(
        null_lrts,
        bins=bins_h,
        density=True,
        color=tint(UNI_COL, 0.42),
        edgecolor=BLUE,
        linewidth=0.55,
        zorder=2,
    )

    gx = np.linspace(0.15, 19.8, 180)
    ax_b.plot(gx, chi2.pdf(gx, df=4), color=MUTED, lw=1.05, ls="--", zorder=3)

    q95_mc = float(pg_n23["mc_null_q95"])
    lrt_obs = float(pg_n23["LRT_stat"])
    ax_b.axvline(q95_mc, color=BLUE, lw=1.0, ls="--", zorder=4)
    ax_b.axvline(lrt_obs, color=TEAL, lw=1.5, ls="-", zorder=5)
    ax_b.annotate(
        "",
        xy=(lrt_obs, 0.015),
        xytext=(lrt_obs, 0.145),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=8.5),
        zorder=6,
    )

    ax_b.text(q95_mc + 0.35, 0.345, f"95th percentile = {q95_mc:.2f}", fontsize=6.55, fontweight="bold", color=BLUE, ha="left", va="top", path_effects=halo)
    ax_b.text(10.0, 0.255, r"$\chi^2_4$ reference", fontsize=6.45, color=DIM, ha="left", va="top", path_effects=halo)
    ax_b.text(
        lrt_obs - 0.55, 0.185,
        f"Observed = {lrt_obs:.1f}\n0/500 exceed\n" + r"$\mathit{P} = 0.0020$",
        fontsize=6.65, fontweight="bold", color=TEAL,
        ha="right", va="top", linespacing=1.15, path_effects=halo,
    )

    ax_b.set_xlim(0.0, 20.0)
    ax_b.set_ylim(0.0, 0.38)
    ax_b.set_xticks([0, 5, 10, 15, 20])
    ax_b.set_xticklabels(["0", "5", "10", "15", "20"], fontsize=6.7)
    ax_b.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax_b.set_yticklabels(["0.0", "0.1", "0.2", "0.3"], fontsize=6.7)
    style_ax(ax_b, grid_axis="y")
    ax_b.set_xlabel("Simulated Pagel LRT statistic (df = 4)", fontsize=6.9, labelpad=1.8)
    ax_b.set_ylabel("Density", fontsize=6.9, labelpad=2.0)

    panel_note(
        canvas, 104.5, 52.0,
        f"Null max = {float(pg_n23['mc_null_max']):.1f}; empirical error at \u03b1 = 0.05 is {float(pg_n23['mc_emp_alpha05']):.3f}.",
        color=DIM, fontsize=6.45,
    )

    # PANEL c (x = 104..178, y = 60.5..114.5 mm): Six quality controls
    panel_head(
        canvas,
        104.0,
        60.5,
        "c",
        "Three-state accuracy across six controls",
        "Held-out order prediction error (lower is better)",
    )

    p3_idx = ts_pareto.set_index(["subset", "model_id"])
    suites_6 = [
        ("ThreeState_Primary", "Primary (56)"),
        ("ThreeState_BUSCO85", "BUSCO \u2265 85% (52)"),
        ("ThreeState_BUSCO90", "BUSCO \u2265 90% (50)"),
        ("ThreeState_GenomeSize_BUSCO_Ctrl", "+ Genome size & BUSCO"),
        ("ThreeState_MOB_With_Elephant", r"+ $\mathit{L.\ africana}$ (57)"),
        ("ThreeState_All_InTree", "All in-tree (63)"),
    ]

    ax_c = mm_ax(fig, 136.5, 76.5, 40.5, 28.2, w_total_mm=W, h_total_mm=H)
    yc = np.arange(len(suites_6))[::-1].astype(float)

    for idx_s, (yi, (sid, _)) in enumerate(zip(yc, suites_6)):
        if idx_s % 2 == 1:
            ax_c.axhspan(yi - 0.45, yi + 0.45, facecolor=STRIPE, edgecolor="none", zorder=0)
        b_mod = float(p3_idx.loc[(sid, "M3_Rule_2Axis_Modular_Pathway"), "multinomial_brier"])
        b_cpl = float(p3_idx.loc[(sid, "M3_Rule_2Axis_Pathway"), "multinomial_brier"])
        b_ful = float(p3_idx.loc[(sid, "M3_Full_Clean_Receptor"), "multinomial_brier"])
        b_v1r = float(p3_idx.loc[(sid, "M3_Tree_V1R"), "multinomial_brier"])

        ax_c.plot([b_mod, max(b_v1r, b_ful, b_cpl)], [yi, yi], color=GRID, lw=1.2, zorder=1)
        ax_c.scatter([b_v1r], [yi], s=24, marker="^", color=GOLD, edgecolors=WHITE, lw=0.4, zorder=3)
        ax_c.scatter([b_ful], [yi], s=24, marker="s", color=PURPLE, edgecolors=WHITE, lw=0.4, zorder=4)
        ax_c.scatter([b_cpl], [yi], s=24, marker="D", facecolors=WHITE, edgecolors=BLUE, lw=0.95, zorder=5)
        ax_c.scatter([b_mod], [yi], s=32, marker="o", color=TEAL, edgecolors=INK, lw=0.65, zorder=6)

    ax_c.set_xlim(0.06, 0.34)
    ax_c.set_ylim(-0.55, len(suites_6) - 0.45)
    ax_c.set_xticks([0.1, 0.2, 0.3])
    ax_c.set_xticklabels(["0.1", "0.2", "0.3"], fontsize=6.7)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([s[1] for s in suites_6], fontsize=6.55)
    ax_c.get_yticklabels()[0].set_fontweight("bold")
    style_ax(ax_c, grid_axis="x")
    ax_c.spines["left"].set_visible(False)
    ax_c.tick_params(axis="y", length=0, pad=2.5)
    ax_c.set_xlabel("Prediction error (Brier score)", fontsize=6.9, labelpad=1.8)

    leg_c = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=TEAL, markeredgecolor=INK, markersize=4.5, label="Two-axis rule"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=WHITE, markeredgecolor=BLUE, markersize=4.1, label="Coupled rule"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=PURPLE, markeredgecolor=WHITE, markersize=4.5, label="All receptors"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=GOLD, markeredgecolor=WHITE, markersize=4.6, label="Tree + V1R"),
    ]
    ax_c.legend(
        handles=leg_c,
        loc="lower center",
        bbox_to_anchor=(0.38, 1.02),
        ncol=2,
        frameon=False,
        fontsize=6.35,
        handletextpad=0.22,
        columnspacing=0.95,
        labelspacing=0.22,
        borderpad=0.0,
    )

    # PANEL d (x = 104..178, y = 119..170.5 mm): Echinops telfairi sensitivity
    panel_head(
        canvas,
        104.0,
        119.0,
        "d",
        r"Sensitivity to $\mathit{Echinops\ telfairi}$",
        "Zonation prediction error across n = 23, 22, and 20 species",
    )

    ax_d = mm_ax(fig, 114.8, 130.8, 62.0, 26.8, w_total_mm=W, h_total_mm=H)
    z_suites = [
        ("Zonation_Primary_n23", "All present\n(n = 23)"),
        ("Zonation_Excl_Echinops_n22", r"Excl. $\mathit{E.\ telfairi}$" + "\n(n = 22)"),
        ("Zonation_Excl_Borderline_n20", "Excl. borderline\n(n = 20)"),
    ]
    z_mods = [
        ("Z_V2R_Only", "V2R only", TEAL, TEAL),
        ("Z_Tree_V1R", "Tree + V1R", GOLD, "#8F5C00"),
        ("Z_Full_Clean_Receptor", "All receptors", PURPLE, PURPLE),
    ]
    xg = np.arange(len(z_suites), dtype=float)
    bw = 0.24
    for m_i, (zmid, zlab, zcol, tcol) in enumerate(z_mods):
        vals = [float(p3_idx.loc[(zsid, zmid), "multinomial_brier"]) for zsid, _ in z_suites]
        offs = xg + (m_i - 1.0) * (bw + 0.03)
        ax_d.bar(offs, vals, width=bw, color=zcol, edgecolor=WHITE, lw=0.4, label=zlab, zorder=3)
        for bx, bv in zip(offs, vals):
            ax_d.text(
                bx, bv + 0.008, f"{bv:.2f}",
                fontsize=6.45, color=tcol,
                fontweight="bold" if m_i == 0 else "normal",
                ha="center", va="bottom",
            )

    ax_d.set_xlim(-0.52, 2.52)
    ax_d.set_ylim(0.0, 0.245)
    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([z[1] for z in z_suites], fontsize=6.55)
    ax_d.set_yticks([0.0, 0.1, 0.2])
    ax_d.set_yticklabels(["0.0", "0.1", "0.2"], fontsize=6.7)
    style_ax(ax_d, grid_axis="y")
    ax_d.set_ylabel("Prediction error", fontsize=6.9, labelpad=2.0)
    ax_d.legend(
        loc="upper right",
        frameon=False,
        fontsize=6.4,
        ncol=3,
        handlelength=0.85,
        handletextpad=0.25,
        columnspacing=0.65,
        borderpad=0.0,
    )

    canvas.text(
        104.5, 166.2,
        r"Removing $\mathit{E.\ telfairi}$ (10 V1R, 6 V2R) equalizes V2R and V1R error.",
        fontsize=6.4, color=DIM, ha="left", va="top", zorder=20,
    )

    # PANEL e (x = 104..178, y = 175.5..235.5 mm): Complete 24-order atlas
    panel_head(
        canvas,
        104.0,
        175.5,
        "e",
        "Complete 24-order mammalian atlas (n = 501)",
        "Observed anatomy (114) and model predictions (387)",
    )

    ord_rows = []
    for ord_nm, g in atlas.groupby("order_ncbi"):
        n_obs = int((g["observation_status"] != "unverified_forecast").sum())
        uv_g = g[g["observation_status"] == "unverified_forecast"]
        n_fb = int((uv_g["pred_3state_rule_pathway"] == "bipartite").sum())
        n_fu = int((uv_g["pred_3state_rule_pathway"] == "uniform").sum())
        n_fa = int((uv_g["pred_3state_rule_pathway"] == "absent").sum())
        ord_rows.append((ord_nm, len(g), n_obs, n_fb, n_fu, n_fa))
    ord_df = pd.DataFrame(ord_rows, columns=["order", "tot", "obs", "fb", "fu", "fa"]).sort_values(
        ["tot", "order"], ascending=[False, True]
    ).reset_index(drop=True)
    assert len(ord_df) == 24 and int(ord_df["tot"].sum()) == 501

    # Top 12 orders individually + remaining 12 small orders (1-3 species each) grouped cleanly
    top12 = ord_df.iloc[:12].copy()
    rest12 = ord_df.iloc[12:]
    other_row = pd.DataFrame(
        [
            (
                "12 other orders (n = 1\u20133)",
                int(rest12["tot"].sum()),
                int(rest12["obs"].sum()),
                int(rest12["fb"].sum()),
                int(rest12["fu"].sum()),
                int(rest12["fa"].sum()),
            )
        ],
        columns=["order", "tot", "obs", "fb", "fu", "fa"],
    )
    disp_df = pd.concat([top12, other_row], ignore_index=True)
    assert int(disp_df["tot"].sum()) == 501

    ax_e = mm_ax(fig, 133.5, 186.5, 42.5, 38.8, w_total_mm=W, h_total_mm=H)
    ye = np.arange(len(disp_df))[::-1].astype(float)

    for idx_r, (yi, r) in enumerate(zip(ye, disp_df.itertuples())):
        if idx_r % 2 == 1:
            ax_e.axhspan(yi - 0.46, yi + 0.46, facecolor=STRIPE, edgecolor="none", zorder=0)
        left = 0.0
        for cnt, fc in (
            (r.obs, INK),
            (r.fb, tint(BIP_COL, 0.55)),
            (r.fu, tint(UNI_COL, 0.50)),
            (r.fa, tint(ABS_COL, 0.55)),
        ):
            if cnt > 0:
                ax_e.barh(yi, cnt, left=left, height=0.66, color=fc, edgecolor=WHITE, lw=0.3, zorder=3)
                left += cnt
        ax_e.text(r.tot + 2.2, yi, str(int(r.tot)), fontsize=6.35, color=DIM, ha="left", va="center")

    ax_e.set_xlim(0.0, 142.0)
    ax_e.set_ylim(-0.6, len(disp_df) - 0.4)
    ax_e.set_xticks([0, 40, 80, 120])
    ax_e.set_xticklabels(["0", "40", "80", "120"], fontsize=6.6)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(disp_df["order"].tolist(), fontsize=6.35)
    ax_e.get_yticklabels()[-1].set_color(DIM)
    style_ax(ax_e, grid_axis="x")
    ax_e.spines["left"].set_visible(False)
    ax_e.tick_params(axis="y", length=0, pad=2.5)
    ax_e.set_xlabel("Sequenced species", fontsize=6.9, labelpad=1.6)

    leg_e = [
        Patch(facecolor=INK, edgecolor="none", label="Verified (114)"),
        Patch(facecolor=tint(BIP_COL, 0.55), edgecolor="none", label="Forecast Bipartite"),
        Patch(facecolor=tint(UNI_COL, 0.50), edgecolor="none", label="Forecast Uniform"),
        Patch(facecolor=tint(ABS_COL, 0.55), edgecolor="none", label="Forecast Absent"),
    ]
    ax_e.legend(
        handles=leg_e,
        loc="lower right",
        bbox_to_anchor=(1.01, 0.06),
        ncol=1,
        frameon=True,
        facecolor=WHITE,
        edgecolor="none",
        framealpha=0.90,
        fontsize=6.3,
        handlelength=0.9,
        handletextpad=0.35,
        labelspacing=0.25,
        borderpad=0.2,
    )

    # Check layout at 300 and 600 DPI and export
    audit_and_save(
        fig,
        "ED5",
        checks={
            "n_species_tree": len(ordered_tips),
            "mc_n_sims": len(null_lrts),
            "n_suites": len(suites_6),
            "n_orders_atlas": len(ord_df),
            "n_species_atlas": int(disp_df["tot"].sum()),
        },
        min_pt=6.2,
        strict=True,
    )


if __name__ == "__main__":
    main()
