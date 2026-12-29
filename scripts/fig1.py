#!/usr/bin/env python3
"""Figure 1: Vertebrate chemoreceptor phylogeny, 121-feature PCA, intact vs pseudogene counts, class composition, alignment coverage, and olfactory circuit schematic."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = Path(__file__).resolve().parent
for p in (str(ROOT), str(FIG_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from style import (  # noqa: E402
    AIR_OR,
    AQ_OR,
    BLUE,
    DIM,
    GRID,
    INK,
    MUTED,
    PURPLE,
    RUST,
    T1R_COL,
    T2R_COL,
    TAAR_COL,
    TEAL,
    V1R_COL,
    V2R_COL,
    ASSETS_DIR,
    WHITE,
    audit_and_save,
    hrule,
    init_style,
    mm_ax,
    new_figure,
    panel_head,
    place_asset,
    style_ax,
)
from src.features import assert_no_proxies, load_clean_panel  # noqa: E402

W_MM = 180.0
H_MM = 240.0

FAM_COL = {
    "Airborne OR": AIR_OR,
    "Aquatic OR": AQ_OR,
    "V2R": V2R_COL,
    "TAAR": TAAR_COL,
    "V1R": V1R_COL,
    "T1R": T1R_COL,
    "T2R": T2R_COL,
}

CETACEAN_GENERA = set(
    "Eubalaena Balaena Megaptera Balaenoptera Eschrichtius Caperea Tursiops Steno "
    "Stenella Sousa Sotalia Sagmatias Pseudorca Peponocephala Orcinus Orcaella "
    "Lissodelphis Leucopleurus Lagenorhynchus Lagenodelphis Grampus Globicephala "
    "Feresa Delphinus Cephalorhynchus Inia Lipotes Monodon Delphinapterus "
    "Phocoenoides Phocoena Neophocaena Physeter Kogia Platanista Pontoporia Ziphius "
    "Tasmacetus Mesoplodon Indopacetus Hyperoodon Berardius".split()
)


def add_leader(
    canvas: plt.Axes,
    anchor_xy: tuple[float, float],
    text_xy: tuple[float, float],
    label: str,
    *,
    elbow_xy: tuple[float, float] | None = None,
    color: str = INK,
    dot_color: str | None = None,
    ha: str = "left",
    va: str = "center",
    fontsize: float = 6.5,
    bold: bool = False,
) -> None:
    """Draw a leader line and dot in mm coordinates."""
    dc = dot_color or color
    xs = [anchor_xy[0]]
    ys = [anchor_xy[1]]
    if elbow_xy is not None:
        xs.append(elbow_xy[0])
        ys.append(elbow_xy[1])
    xs.append(text_xy[0])
    ys.append(text_xy[1])

    canvas.plot(xs, ys, color=WHITE, lw=1.75, solid_capstyle="round", zorder=11)
    canvas.plot(xs, ys, color=DIM if color == INK else color, lw=0.72, solid_capstyle="round", zorder=12)
    canvas.scatter(
        [anchor_xy[0]], [anchor_xy[1]],
        s=18, color=dc, edgecolor=WHITE, linewidth=0.8, zorder=13,
    )
    dx = 0.7 if ha == "left" else (-0.7 if ha == "right" else 0.0)
    canvas.text(
        text_xy[0] + dx, text_xy[1], label,
        ha=ha, va=va, fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=color, linespacing=1.12, zorder=14,
    )


def main() -> None:
    init_style("fig1")

    # Load verified biological data
    panel = load_clean_panel(ROOT, include_sequence=False, verify_checksums=True)
    assert panel.n_species == 2209
    assert int(panel.meta["in_tree"].sum()) == 1987

    X_clean, cols_clean = panel.get_feature_matrix(["summary_clean", "subfamily_7tm"])
    assert X_clean.shape == (2209, 121)
    assert_no_proxies(cols_clean, allow_pseudo=False, context="Fig1b 121-feature PCA")

    df = pd.read_csv(ROOT / "data" / "inputs" / "vertebrate_panel.csv")
    tree = Phylo.read(ROOT / "data" / "inputs" / "vertebrate_tree.nwk", "newick")

    busco = panel.get_confound_column("busco_quality")
    extra = pd.DataFrame(
        {
            "is_cet": df["genus"].isin(CETACEAN_GENERA),
            "air_OR": df["OR"].to_numpy(float) * np.clip(df["OR_airborne_frac"].to_numpy(float), 0.0, 1.0),
            "aq_OR": df["OR"].to_numpy(float) * (1.0 - np.clip(df["OR_airborne_frac"].to_numpy(float), 0.0, 1.0)),
            "busco": busco,
        },
        index=df.index,
    )
    df = pd.concat([df, extra], axis=1)

    fam5 = ["Airborne OR", "Aquatic OR", "V2R", "TAAR", "V1R"]
    dom_cols = []
    for _, r in df.iterrows():
        vals = {
            "Airborne OR": float(r["air_OR"]),
            "Aquatic OR": float(r["aq_OR"]),
            "V2R": float(r["V2R"]),
            "TAAR": float(r["TAAR"]),
            "V1R": float(r["V1R"]),
        }
        dom_cols.append(FAM_COL[max(vals, key=vals.__getitem__)])

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    # PANEL a: Circular 450-Myr Vertebrate Chemoreceptor Phylogeny
    panel_head(
        canvas, 2.0, 2.5, "a",
        "Chemoreceptor repertoires across the vertebrate tree",
        "1,987 genomes on the time-calibrated tree; bars show intact olfactory genes",
    )

    ax_a = mm_ax(fig, 7.2, 8.8, 84.5, 84.5, w_total_mm=W_MM, h_total_mm=H_MM, projection="polar")
    ax_a.set_theta_zero_location("N")
    ax_a.set_theta_direction(-1)

    sp_meta = df.set_index("species")
    terms = [t for t in tree.get_terminals() if t.name in sp_meta.index]
    n_t = len(terms)
    assert n_t == 1987

    start_rad, end_rad = np.deg2rad(15.0), np.deg2rad(345.0)
    angles = np.linspace(start_rad, end_rad, n_t)
    term_ang = {t.name: angles[i] for i, t in enumerate(terms)}
    depths = tree.depths()
    max_d = max(depths[t] for t in terms)

    clade_ang: dict[object, tuple[float, float, float]] = {}

    def comp_ang(cl):
        if cl.is_terminal():
            if cl.name in term_ang:
                a = term_ang[cl.name]
                clade_ang[cl] = (a, a, a)
                return clade_ang[cl]
            return None
        chs = [c for c in (comp_ang(ch) for ch in cl.clades) if c is not None]
        if not chs:
            return None
        a0, a1 = min(c[0] for c in chs), max(c[1] for c in chs)
        clade_ang[cl] = (a0, a1, 0.5 * (a0 + a1))
        return clade_ang[cl]

    comp_ang(tree.root)

    R_TREE = 0.55
    arc_bg = np.linspace(start_rad, end_rad, 320)
    for ma in (450, 300, 150, 0):
        r_ma = R_TREE * (1.0 - ma / max_d)
        if r_ma > 0.03:
            ax_a.plot(
                arc_bg, np.full_like(arc_bg, r_ma),
                color="#CFDCE4" if ma == 0 else "#DCE6EC",
                ls="-" if ma == 0 else "--",
                lw=0.55 if ma == 0 else 0.45,
                zorder=0,
            )
            ax_a.text(
                0.0, r_ma, "0 Ma" if ma == 0 else f"{ma}",
                ha="center", va="center",
                fontsize=6.25, fontweight="bold" if ma == 0 else "normal",
                color=INK if ma == 0 else MUTED,
                bbox=dict(boxstyle="square,pad=0.05", fc=WHITE, ec="none"),
                zorder=4,
            )

    for cl in tree.find_clades(order="preorder"):
        if cl not in clade_ang:
            continue
        r0 = depths[cl] / max_d * R_TREE
        if not cl.is_terminal():
            chs = [ch for ch in cl.clades if ch in clade_ang]
            if len(chs) >= 2:
                a0 = min(clade_ang[ch][2] for ch in chs)
                a1 = max(clade_ang[ch][2] for ch in chs)
                arc = np.linspace(a0, a1, max(3, int((a1 - a0) * 35)))
                ax_a.plot(arc, np.full_like(arc, r0), color="#334B5A", lw=0.28, alpha=0.84, zorder=1)
            for ch in chs:
                ax_a.plot(
                    [clade_ang[ch][2], clade_ang[ch][2]],
                    [r0, depths[ch] / max_d * R_TREE],
                    color="#4D6676", lw=0.20, alpha=0.72, zorder=1,
                )

    olr_log = np.array([np.log1p(sp_meta.loc[t.name, "OLR"]) for t in terms])
    h_max = float(np.max(olr_log))
    R_BAR0 = R_TREE + 0.022
    BAR_SCALE = 0.215
    bw = (end_rad - start_rad) / n_t * 1.25
    f_arrs = {
        "Airborne OR": np.array([sp_meta.loc[t.name, "air_OR"] for t in terms], dtype=float),
        "Aquatic OR": np.array([sp_meta.loc[t.name, "aq_OR"] for t in terms], dtype=float),
        "V2R": np.array([sp_meta.loc[t.name, "V2R"] for t in terms], dtype=float),
        "TAAR": np.array([sp_meta.loc[t.name, "TAAR"] for t in terms], dtype=float),
        "V1R": np.array([sp_meta.loc[t.name, "V1R"] for t in terms], dtype=float),
    }
    tot_f = np.maximum(sum(f_arrs.values()), 1e-6)
    n_bins = 500
    bin_edges = np.linspace(0, n_t, n_bins + 1, dtype=int)
    for b in range(n_bins):
        i0, i1 = bin_edges[b], bin_edges[b + 1]
        if i1 <= i0:
            continue
        ang_b = 0.5 * (angles[i0] + angles[i1 - 1])
        w_b = (angles[i1 - 1] - angles[i0]) + bw * 0.90
        h_tot = BAR_SCALE * float(np.mean(olr_log[i0:i1])) / h_max
        bot = R_BAR0
        for fk in fam5:
            dh = h_tot * float(np.mean(f_arrs[fk][i0:i1] / tot_f[i0:i1]))
            if dh > 0.001:
                ax_a.bar(ang_b, dh, width=w_b, bottom=bot, color=FAM_COL[fk], lw=0, zorder=2)
                bot += dh

    cls_arr = [str(sp_meta.loc[t.name, "class"]) for t in terms]
    cet_arr = [bool(sp_meta.loc[t.name, "is_cet"]) for t in terms]
    R_ARC = R_BAR0 + BAR_SCALE + 0.025

    clade_specs = [
        ("Aves", [i for i, c in enumerate(cls_arr) if c == "Aves"], 0.00, 1.00, "left", True),
        ("Reptiles", [i for i, c in enumerate(cls_arr) if c in ("Lepidosauria", "Turtle", "Crocodilia")], +0.04, 1.00, "left", False),
        ("Mammalia", [i for i, c in enumerate(cls_arr) if c == "Mammalia"], -0.32, 1.04, "left", True),
        ("Amphibia", [i for i, c in enumerate(cls_arr) if c == "Amphibia"], -0.04, 1.05, "right", False),
        ("Dipnoi", [i for i, c in enumerate(cls_arr) if c == "Dipnoi"], +0.22, 1.04, "right", False),
        ("Actinopterygii", [i for i, c in enumerate(cls_arr) if c == "Actinopterygii"], +0.02, 0.96, "right", True),
        ("Chondrichthyes", [i for i, c in enumerate(cls_arr) if c == "Chondrichthyes"], -0.08, 1.02, "right", False),
    ]
    for nm, idxs, d_ang, r_txt, ha_s, is_bold in clade_specs:
        a0, a1 = angles[min(idxs)], angles[max(idxs)]
        if len(idxs) > 2:
            arc_c = np.linspace(a0, a1, max(8, int((a1 - a0) * 60)))
            ax_a.plot(arc_c, np.full_like(arc_c, R_ARC), color=INK, lw=1.20, solid_capstyle="butt", zorder=3)
        else:
            ax_a.scatter([0.5 * (a0 + a1)], [R_ARC + 0.005], s=10, color=V2R_COL, edgecolor=INK, lw=0.45, zorder=5)
        amid = 0.5 * (a0 + a1)
        a_lbl = amid + d_ang
        ax_a.plot([amid, a_lbl], [R_ARC + 0.010, r_txt - 0.035], color=DIM, lw=0.58, zorder=3)
        ax_a.text(
            a_lbl, r_txt, f"{nm}\n({len(idxs)})",
            ha=ha_s, va="center", fontsize=6.35,
            fontweight="bold" if is_bold else "normal",
            color=INK, linespacing=1.08, zorder=5,
        )

    cet_idxs = [i for i, c in enumerate(cet_arr) if c]
    ac = angles[int(np.median(cet_idxs))]
    ax_a.scatter(ac, R_ARC + 0.014, color=INK, marker="v", s=14, zorder=5)
    ax_a.annotate(
        f"Cetacea ({len(cet_idxs)})",
        xy=(ac, R_ARC + 0.022), xytext=(ac - 0.14, 1.13),
        fontsize=6.3, color=INK, ha="center", va="center",
        arrowprops=dict(arrowstyle="-", lw=0.55, color=INK),
        zorder=5,
    )

    ax_a.set_ylim(0, 1.19)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.spines["polar"].set_visible(False)

    ax_aleg = mm_ax(fig, 3.0, 94.4, 89.0, 4.6, w_total_mm=W_MM, h_total_mm=H_MM)
    ax_aleg.axis("off")
    ax_aleg.legend(
        handles=[
            patches.Patch(facecolor=FAM_COL[k], edgecolor=INK, lw=0.40, label=k)
            for k in fam5
        ],
        loc="center", ncol=5, frameon=False, fontsize=6.4,
        handlelength=0.95, handletextpad=0.32, columnspacing=0.80,
    )

    # PANEL b: Principal components of 121 intact receptor features
    panel_head(
        canvas, 97.5, 2.5, "b",
        "Principal components of 121 intact receptor features",
        "2,209 genomes coloured by dominant olfactory family",
    )

    ax_b = mm_ax(fig, 108.5, 13.0, 68.5, 29.8, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_b)

    Z = np.clip((X_clean - X_clean.mean(0)) / np.maximum(X_clean.std(0), 0.25), -5.0, 5.0)
    pca = PCA(n_components=2, random_state=42).fit(Z)
    XY = pca.transform(Z)
    ev1, ev2 = 100.0 * float(pca.explained_variance_ratio_[0]), 100.0 * float(pca.explained_variance_ratio_[1])

    ax_b.axhline(0.0, color=GRID, lw=0.55, zorder=1)
    ax_b.axvline(0.0, color=GRID, lw=0.55, zorder=1)
    ax_b.scatter(
        XY[:, 0], XY[:, 1],
        c=dom_cols, s=4.4, alpha=0.42, edgecolors="none",
        rasterized=True, zorder=2,
    )

    m_mam = (df["class"] == "Mammalia") & (~df["is_cet"])
    m_cet = df["is_cet"]
    m_bird = df["class"] == "Aves"
    m_rep = df["class"].isin(["Lepidosauria", "Turtle", "Crocodilia"])
    m_ray = df["class"] == "Actinopterygii"
    m_chon = df["class"] == "Chondrichthyes"
    m_dip = df["class"] == "Dipnoi"

    for nm, msk, (tx, ty), ha_s, ring, anc_off in [
        ("Mammals", m_mam, (-4.1, 8.8), "left", False, (0.0, 1.4)),
        ("Lungfishes (2)", m_dip, (5.8, 8.9), "left", True, (0.0, 0.0)),
        ("Ray-finned fishes", m_ray, (13.3, 4.9), "right", False, (0.6, 1.0)),
        ("Reptiles", m_rep, (-2.6, 1.5), "left", False, (0.0, 0.0)),
        ("Birds", m_bird, (-1.8, -4.6), "left", False, (0.3, -0.1)),
        ("Cetaceans (28)", m_cet, (-7.9, -8.5), "left", True, (0.0, -0.4)),
        ("Cartilaginous fishes (14)", m_chon, (3.2, -7.8), "left", True, (0.0, 0.0)),
    ]:
        cx = float(np.median(XY[msk, 0])) + anc_off[0]
        cy = float(np.median(XY[msk, 1])) + anc_off[1]
        if ring:
            ax_b.scatter(
                XY[msk, 0], XY[msk, 1],
                s=14, facecolors="none", edgecolors=INK, lw=0.62, zorder=4,
            )
        ax_b.annotate(
            nm, xy=(cx, cy), xytext=(tx, ty),
            fontsize=6.35, fontweight="bold" if ring else "normal",
            color=INK, ha=ha_s, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.52, color=DIM, shrinkA=1.5, shrinkB=2.0),
            zorder=6,
        )

    ax_b.set_xlim(-8.5, 13.8)
    ax_b.set_ylim(-10.2, 10.8)
    ax_b.set_xticks([-5, 0, 5, 10])
    ax_b.set_yticks([-8, -4, 0, 4, 8])
    ax_b.set_xlabel(f"PC1 ({ev1:.1f}% variance)", fontsize=7.0, labelpad=2.0)
    ax_b.set_ylabel(f"PC2 ({ev2:.1f}% variance)", fontsize=7.0, labelpad=2.0)

    # PANEL c: Intact gene counts and pseudogene fractions
    panel_head(
        canvas, 97.5, 53.0, "c",
        "Intact gene counts and pseudogene fractions",
        "Medians, interquartile ranges, and individual genomes",
    )

    ax_c = mm_ax(fig, 108.5, 63.5, 68.5, 28.5, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_c, grid_axis="both")

    x_olr = np.log10(df["OLR"].to_numpy(float) + 1.0)
    y_ps = df["OLR_pseudo_frac"].to_numpy(float) * 100.0
    ax_c.scatter(
        x_olr, y_ps,
        c=dom_cols, s=3.4, alpha=0.22, edgecolors="none",
        rasterized=True, zorder=1,
    )

    c_specs = [
        ("Cetaceans", m_cet, INK, (2.15, 83.0), "left", True),
        ("Other mammals", m_mam, FAM_COL["Airborne OR"], (2.94, 63.0), "center", False),
        ("Birds", m_bird, DIM, (1.00, 54.0), "center", False),
        ("Cartilaginous fishes", m_chon, FAM_COL["V2R"], (2.10, 46.5), "center", True),
        ("Reptiles", m_rep, FAM_COL["V1R"], (3.34, 15.0), "center", False),
        ("Freshwater fishes", (df["class"] == "Actinopterygii") & (df["T5_fish_salinity"] == 0), FAM_COL["T1R"], (1.30, 2.5), "center", False),
        ("Salt/brackish fishes", (df["class"] == "Actinopterygii") & (df["T5_fish_salinity"] == 1), FAM_COL["Aquatic OR"], (2.72, 2.5), "left", False),
    ]
    for nm, msk, clr, (tx, ty), ha_s, is_bold in c_specs:
        xv, yv = x_olr[msk], y_ps[msk]
        qx = np.percentile(xv, [25, 50, 75])
        qy = np.percentile(yv, [25, 50, 75])
        ax_c.plot([qx[0], qx[2]], [qy[1], qy[1]], color=INK, lw=1.1, zorder=3)
        ax_c.plot([qx[1], qx[1]], [qy[0], qy[2]], color=INK, lw=1.1, zorder=3)
        ax_c.scatter(qx[1], qy[1], s=24, color=clr, marker="D", edgecolor=INK, lw=0.65, zorder=4)
        ax_c.annotate(
            nm, xy=(qx[1], qy[1]), xytext=(tx, ty),
            fontsize=6.3, fontweight="bold" if is_bold else "normal",
            color=INK, ha=ha_s, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.48, color=DIM, shrinkA=1.2, shrinkB=2.2),
            zorder=6,
        )

    ax_c.set_xlim(0.70, 3.68)
    ax_c.set_ylim(-6.0, 95.0)
    ax_c.set_xticks([1, 2, 3])
    ax_c.set_xticklabels(["10", "100", "1,000"])
    ax_c.set_yticks([0, 25, 50, 75])
    ax_c.set_xlabel("Intact olfactory genes + 1 (log scale)", fontsize=7.0, labelpad=2.0)
    ax_c.set_ylabel("Pseudogene fraction (%)", fontsize=7.0, labelpad=2.0)

    # PANEL d: Chemoreceptor family share across vertebrate groups (BUSCO >= 85%)
    panel_head(
        canvas, 2.0, 103.5, "d",
        "Chemoreceptor family share across vertebrate groups",
        "Mean species proportions across seven families (BUSCO ≥ 85%, n = 1,412)",
    )

    fam7 = ["Airborne OR", "Aquatic OR", "V2R", "TAAR", "V1R", "T1R", "T2R"]
    ax_dleg = mm_ax(fig, 22.0, 112.0, 70.0, 6.2, w_total_mm=W_MM, h_total_mm=H_MM)
    ax_dleg.axis("off")
    ax_dleg.legend(
        handles=[
            patches.Patch(facecolor=FAM_COL[k], edgecolor=INK, lw=0.35, label=k)
            for k in fam7
        ],
        loc="center", ncol=4, frameon=False, fontsize=6.3,
        handlelength=0.90, handletextpad=0.30, columnspacing=0.65,
    )

    b85 = df[df["busco"] >= 0.85].copy()
    assert len(b85) == 1412

    d_groups = [
        ("Ray-finned fishes", b85["class"] == "Actinopterygii"),
        ("Cartilaginous fishes", b85["class"] == "Chondrichthyes"),
        ("Coelacanth", b85["class"] == "Coelacanth"),
        ("Lungfishes", b85["class"] == "Dipnoi"),
        ("Amphibians", b85["class"] == "Amphibia"),
        ("Reptiles", b85["class"].isin(["Lepidosauria", "Turtle", "Crocodilia"])),
        ("Birds", b85["class"] == "Aves"),
        ("Other mammals", (b85["class"] == "Mammalia") & (~b85["is_cet"])),
        ("Cetaceans", b85["is_cet"]),
    ]
    assert sum(int(m.sum()) for _, m in d_groups) == 1412

    ax_d = mm_ax(fig, 35.0, 119.5, 56.5, 31.5, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_d)
    ax_d.spines["left"].set_visible(False)
    ax_d.tick_params(axis="y", length=0, pad=2.5)

    yd = np.arange(len(d_groups))
    ylabels_d = []
    for i, (gnm, mask) in enumerate(d_groups):
        sub = b85.loc[mask]
        ylabels_d.append(f"{gnm} ({len(sub)})")
        mat_p = np.column_stack([
            sub["air_OR"], sub["aq_OR"], sub["V2R"],
            sub["TAAR"], sub["V1R"], sub["T1R"], sub["T2R"],
        ]).astype(float)
        props = (mat_p / np.maximum(mat_p.sum(1, keepdims=True), 1.0)).mean(0) * 100.0
        left = 0.0
        for fk, pr in zip(fam7, props):
            if pr > 0.05:
                ax_d.barh(i, pr, left=left, height=0.68, color=FAM_COL[fk], edgecolor=WHITE, lw=0.40)
                if pr >= 20.0:
                    tcol = INK if fk in ("V1R", "T1R") else WHITE
                    ax_d.text(
                        left + pr / 2.0, i, f"{pr:.0f}%",
                        ha="center", va="center", fontsize=6.25,
                        color=tcol, fontweight="bold",
                    )
                left += pr

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(ylabels_d, fontsize=6.5, color=INK)
    ax_d.set_ylim(len(d_groups) - 0.5, -0.5)
    ax_d.set_xlim(0.0, 100.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel("Mean repertoire share (%)", fontsize=7.0, labelpad=2.0)

    # PANEL e: Receptor protein sequences across vertebrate genomes
    cov = pd.read_csv(ROOT / "data" / "inputs" / "seq_coverage.csv").sort_values("aa_pdist", ascending=False)
    mapping = pd.read_csv(ROOT / "data" / "inputs" / "seq_mapping.csv")
    assert set(mapping.species) == set(df.species)
    matched = int(mapping.match.ne("unmatched").sum())
    total_prot = int(cov.panel_records.sum())
    assert total_prot == 694022 and matched == 2205

    panel_head(
        canvas, 97.5, 103.5, "e",
        "Receptor protein sequences across genomes",
        f"{total_prot:,} aligned intact proteins from {matched:,} of {len(df):,} genomes",
    )

    ax_e = mm_ax(fig, 110.5, 119.5, 48.0, 31.5, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_e)
    ax_e.spines["left"].set_visible(False)
    ax_e.tick_params(axis="y", length=0, pad=3.0)

    ye = np.arange(len(cov))
    ax_e.barh(ye, np.full(len(ye), len(df)), height=0.58, color="#E8EEF2", edgecolor="none")
    ax_e.barh(ye, cov["aa_pdist"].to_numpy(), height=0.58, color=BLUE, edgecolor="none")

    canvas.text(177.5, 116.2, "Proteins", fontsize=6.8, fontweight="bold", color=INK, ha="right", va="bottom", zorder=15)
    for i, row in enumerate(cov.itertuples()):
        ax_e.text(
            row.aa_pdist - 55, i, f"{row.aa_pdist:,}",
            color=WHITE, ha="right", va="center", fontsize=6.4, fontweight="bold",
        )
        y_mm_row = 119.5 + (i + 0.5) * (31.5 / len(cov))
        canvas.text(
            177.5, y_mm_row, f"{row.panel_records:,}",
            fontsize=6.6, color=INK, ha="right", va="center", zorder=15,
        )

    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(cov["family"].tolist(), fontsize=6.8, color=INK, fontweight="bold")
    ax_e.set_xlim(0, len(df))
    ax_e.set_ylim(len(ye) - 0.5, -0.5)
    ax_e.set_xticks([0, 500, 1000, 1500, 2000])
    ax_e.set_xlabel("Genomes with aligned protein sequences", fontsize=7.0, labelpad=2.0)

    # Horizontal rule above panel f
    hrule(canvas, 161.0, x0=2.0, x1=178.0, color=GRID, lw=0.70)

    # PANEL f: Three modular olfactory pathways (3-organ roadmap)
    panel_head(
        canvas, 2.0, 164.5, "f",
        "Predicting olfactory anatomy from receptor repertoires",
        "Distinct receptor families govern the three vertebrate olfactory organs",
    )

    # Transparent overlay axis ABOVE organ artwork axes (zorder=15 > zorder=3)
    ax_f = mm_ax(fig, 0.0, 162.0, W_MM, 78.0, w_total_mm=W_MM, h_total_mm=H_MM, zorder=15)
    ax_f.set_xlim(0.0, W_MM)
    ax_f.set_ylim(240.0, 162.0)
    ax_f.axis("off")
    ax_f.patch.set_visible(False)

    # Vertical column dividers
    for x_sep in (60.8, 120.2):
        ax_f.plot([x_sep, x_sep], [176.0, 236.5], color=GRID, lw=0.58, zorder=2)

    def uv_mm(box: tuple[float, float, float, float], u: float, v: float) -> tuple[float, float]:
        return (box[0] + u * box[2], box[1] + v * box[3])

    # --- Column 1: Aquatic olfactory rosette (x = 3..58.5) ---
    ax_f.plot([3.5, 13.5], [176.8, 176.8], color=BLUE, lw=2.1, solid_capstyle="round", zorder=5)
    ax_f.plot([14.7, 21.5], [176.8, 176.8], color=TEAL, lw=2.1, solid_capstyle="round", zorder=5)
    ax_f.text(3.5, 179.0, "Aquatic olfactory rosette", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top", zorder=10)

    box1 = (4.5, 185.0, 25.2, 31.9)  # aspect 316/400 = 0.790
    place_asset(fig, ASSETS_DIR / "organ_rosette.png", *box1, w_total_mm=W_MM, h_total_mm=H_MM, zorder=3)

    add_leader(
        ax_f,
        anchor_xy=uv_mm(box1, 0.76, 0.25),
        elbow_xy=(32.0, 193.0),
        text_xy=(33.5, 193.0),
        label="Primary\nlamellae",
        color=INK, dot_color=BLUE, ha="left", fontsize=6.5,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box1, 0.50, 0.49),
        elbow_xy=(32.0, 202.0),
        text_xy=(33.5, 202.0),
        label="Central\nraphe",
        color=DIM, dot_color=DIM, ha="left", fontsize=6.4,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box1, 0.75, 0.67),
        elbow_xy=(32.0, 211.0),
        text_xy=(33.5, 211.0),
        label="Secondary\nfolds",
        color=TEAL, dot_color=TEAL, ha="left", fontsize=6.5, bold=True,
    )

    ax_f.text(3.5, 220.2, "Aquatic OR · V2R · Secondary folds", fontsize=6.8, fontweight="bold", color=TEAL, ha="left", va="top", zorder=10)
    ax_f.text(
        3.5, 224.8,
        "ORs predict teleost fold count;\nsharks rely on V2Rs and secondary folds",
        fontsize=6.6, color=DIM, ha="left", va="top", linespacing=1.32, zorder=10,
    )

    # --- Column 2: Main olfactory system (x = 63..118) ---
    ax_f.plot([63.0, 81.0], [176.8, 176.8], color=AIR_OR, lw=2.1, solid_capstyle="round", zorder=5)
    ax_f.text(63.0, 179.0, "Main olfactory system", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top", zorder=10)

    box2 = (63.0, 186.2, 34.4, 30.0)  # aspect 441/384 = 1.148
    place_asset(fig, ASSETS_DIR / "organ_turbinals_mob.png", *box2, w_total_mm=W_MM, h_total_mm=H_MM, zorder=3)

    add_leader(
        ax_f,
        anchor_xy=uv_mm(box2, 0.69, 0.25),
        elbow_xy=(77.5, 190.0),
        text_xy=(76.0, 190.0),
        label="Main\nolfactory\nbulb",
        color=AIR_OR, dot_color=AIR_OR, ha="right", fontsize=6.5, bold=True,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box2, 0.64, 0.43),
        elbow_xy=(99.0, 199.0),
        text_xy=(100.3, 199.0),
        label="Cribriform\nplate",
        color=DIM, dot_color=DIM, ha="left", fontsize=6.4,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box2, 0.54, 0.61),
        elbow_xy=(99.0, 209.5),
        text_xy=(100.3, 209.5),
        label="Ethmo-\nturbinals",
        color=INK, dot_color=AIR_OR, ha="left", fontsize=6.5, bold=True,
    )

    ax_f.text(63.0, 220.2, "Airborne OR repertoire", fontsize=6.8, fontweight="bold", color=AIR_OR, ha="left", va="top", zorder=10)
    ax_f.text(
        63.0, 224.8,
        "Intact OR count predicts ethmoturbinals\nand bulb volume across unseen orders",
        fontsize=6.6, color=DIM, ha="left", va="top", linespacing=1.32, zorder=10,
    )

    # --- Column 3: Vomeronasal organ & AOB (x = 122.5..178) ---
    ax_f.plot([122.5, 132.5], [176.8, 176.8], color=PURPLE, lw=2.1, solid_capstyle="round", zorder=5)
    ax_f.plot([133.7, 143.7], [176.8, 176.8], color=TEAL, lw=2.1, solid_capstyle="round", zorder=5)
    ax_f.text(122.5, 179.0, "Accessory olfactory bulb (AOB)", fontsize=8.0, fontweight="bold", color=INK, ha="left", va="top", zorder=10)

    box3 = (123.5, 188.5, 32.8, 28.1)  # aspect 360/308 = 1.169
    place_asset(fig, ASSETS_DIR / "organ_vno_aob.png", *box3, w_total_mm=W_MM, h_total_mm=H_MM, zorder=3)

    add_leader(
        ax_f,
        anchor_xy=uv_mm(box3, 0.56, 0.14),
        elbow_xy=(138.8, 187.8),
        text_xy=(137.3, 187.8),
        label="Anterior\nGαi2 (V1R)",
        color=PURPLE, dot_color=PURPLE, ha="right", fontsize=6.5, bold=True,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box3, 0.85, 0.28),
        elbow_xy=(157.8, 196.5),
        text_xy=(159.0, 196.5),
        label="Posterior\nGαo (V2R)",
        color=TEAL, dot_color=TEAL, ha="left", fontsize=6.5, bold=True,
    )
    add_leader(
        ax_f,
        anchor_xy=uv_mm(box3, 0.37, 0.84),
        elbow_xy=(156.5, 211.5),
        text_xy=(158.0, 211.5),
        label="Vomeronasal\norgan (VNO)",
        color=INK, dot_color=DIM, ha="left", fontsize=6.4,
    )

    ax_f.text(122.5, 220.2, "V1R + TRPC2 · V2R zonation", fontsize=6.8, fontweight="bold", color=PURPLE, ha="left", va="top", zorder=10)
    ax_f.text(
        122.5, 224.8,
        "V1R + TRPC2 predicts bulb presence;\nV2R predicts bipartite zonation",
        fontsize=6.6, color=DIM, ha="left", va="top", linespacing=1.32, zorder=10,
    )

    # Check layout at 300 and 600 DPI and export
    audit_and_save(
        fig,
        "Fig1",
        checks={
            "n_genomes": int(len(df)),
            "n_tree_placed": int(n_t),
            "n_clean_features": int(X_clean.shape[1]),
            "n_busco85": int(len(b85)),
            "n_proteins": total_prot,
            "n_protein_genomes": matched,
            "pc1_var_pct": round(ev1, 2),
            "pc2_var_pct": round(ev2, 2),
        },
        min_pt=6.2,
        strict=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
