"""Figure 3: Cartilaginous fish V2R dominance, phylogenetic stem-shift contrasts, shark-teleost lamellar pairs, and cross-clade transfer inversion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (  # noqa: E402
    BLUE,
    DIM,
    FAM4,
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

W_MM = 180.0
H_MM = 238.0
FAM_ORDER = ["OR", "TAAR", "V1R", "V2R"]
FAM_COLS = [FAM4[f] for f in FAM_ORDER]

GROUP_NAMES = {
    "Chondrichthyes": "Cartilaginous fishes",
    "Dipnoi": "Lungfish",
    "Lepidosauria": "Lepidosaurs",
    "Coelacanth": "Coelacanth",
    "Actinopterygii": "Ray-finned fishes",
    "Amphibia": "Amphibians",
    "Turtle": "Turtles",
    "Aves": "Birds",
    "Crocodilia": "Crocodilians",
    "Mammalia": "Mammals",
}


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


def compact_head(
    canvas: plt.Axes,
    x_mm: float,
    y_mm: float,
    letter: str,
    title: str,
    subtitle: str | None = None,
    title_sz: float = 7.75,
    sub_sz: float = 6.30,
) -> None:
    """Variant of panel_head for narrower 3-column panels so titles stay clear."""
    canvas.text(
        x_mm,
        y_mm,
        letter,
        fontsize=10.4,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        zorder=20,
    )
    canvas.text(
        x_mm + 4.4,
        y_mm + 0.35,
        title,
        fontsize=title_sz,
        fontweight="bold",
        color=INK,
        ha="left",
        va="top",
        zorder=20,
    )
    if subtitle:
        canvas.text(
            x_mm + 4.4,
            y_mm + 4.25,
            subtitle,
            fontsize=sub_sz,
            color=DIM,
            ha="left",
            va="top",
            zorder=20,
        )


def family_key(canvas: plt.Axes, x: float, y: float, step_list=(0.0, 12.0, 27.6, 41.2)) -> None:
    for off, lab, col in zip(step_list, FAM_ORDER, FAM_COLS):
        rect(canvas, x + off, y - 1.0, 2.7, 2.0, col, z=5)
        tx(canvas, x + off + 3.6, y, lab, sz=6.65, c=INK, bold=True)


# Panel a: Share of V2R genes across vertebrate groups (original Fig 4a DNA)
def draw_panel_a(canvas: plt.Axes, vp: pd.DataFrame) -> dict:
    panel_head(
        canvas,
        2.0,
        2.4,
        "a",
        "Share of V2R genes across vertebrate groups",
        "V2R share of olfactory genes; BUSCO ≥ 85%, n = 1,412",
    )

    b85 = vp[(vp["busco_quality"] >= 0.85) & (vp["OLR"] > 0)].copy()
    assert len(b85) == 1412, f"Expected 1412 genomes, got {len(b85)}"
    b85["v2r_share"] = b85["V2R"] / b85["OLR"]

    grp = (
        b85.groupby("class")["v2r_share"]
        .agg(["median", "size"])
        .sort_values(["median", "size"], ascending=[False, False])
    )
    assert len(grp) == 10

    # Key strip
    dot(canvas, 3.2, 13.3, BLUE, s=10, ec="none", lw=0)
    tx(canvas, 5.2, 13.3, "One genome", sz=6.55, c=DIM)
    ln(canvas, 22.8, 12.1, 22.8, 14.5, INK, lw=1.05, z=6)
    tx(canvas, 24.6, 13.3, "Median", sz=6.55, c=DIM)
    tx(canvas, 87.6, 13.3, "9/9 cartilaginous fishes: V2R > OR", sz=6.45, c=RUST, ha="right", bold=True)

    # Column headers
    tx(canvas, 2.4, 17.5, "Vertebrate group", sz=6.55, c=DIM, bold=True)
    tx(canvas, 31.4, 17.5, "n", sz=6.55, c=DIM, ha="center", bold=True)
    tx(canvas, 55.2, 17.5, "V2R share (%)", sz=6.55, c=DIM, ha="center", bold=True)
    tx(canvas, 87.6, 17.5, "Median", sz=6.55, c=DIM, ha="right", bold=True)

    def xa(v: float) -> float:
        return 36.2 + 38.0 * v

    # Gridlines & axis ticks
    for v in (0.0, 0.25, 0.50, 0.75, 1.0):
        ln(canvas, xa(v), 19.6, xa(v), 54.4, GRID, lw=0.45, z=2)
        tx(canvas, xa(v), 57.3, f"{int(v * 100)}", sz=6.5, c=DIM, ha="center")

    rng = np.random.default_rng(421)
    for j, (cls_name, row) in enumerate(grp.iterrows()):
        sub = b85[b85["class"] == cls_name]
        y = 21.4 + 3.42 * j
        is_ch = cls_name == "Chondrichthyes"
        if is_ch:
            rect(canvas, 1.8, y - 1.65, 86.4, 3.30, PEACH, z=0)
        elif j % 2 == 1:
            rect(canvas, 1.8, y - 1.65, 86.4, 3.30, STRIPE, z=0)

        tx(canvas, 2.4, y, GROUP_NAMES[cls_name], sz=6.65, c=RUST if is_ch else INK, bold=is_ch)
        tx(canvas, 31.4, y, f"{int(row['size'])}", sz=6.5, c=RUST if is_ch else DIM, ha="center", bold=is_ch)

        xs = xa(sub["v2r_share"].values)
        if len(sub) == 1:
            ys = np.array([y])
            dot(canvas, xs, ys, TEAL if cls_name == "Dipnoi" else BLUE, s=13.0, ec=WHITE, lw=0.4, z=7, alpha=0.95)
        elif is_ch:
            ys = y + rng.uniform(-0.85, 0.85, len(sub))
            dot(canvas, xs, ys, RUST, s=9.0, ec=WHITE, lw=0.3, z=7, alpha=0.88)
        else:
            ys = y + rng.uniform(-1.02, 1.02, len(sub))
            dot(
                canvas,
                xs,
                ys,
                BLUE,
                s=6.0 if len(sub) < 50 else 3.2,
                ec="none",
                lw=0.0,
                z=6,
                alpha=0.78 if len(sub) < 50 else 0.20,
            )

        xm = xa(float(row["median"]))
        ln(canvas, xm, y - 1.25, xm, y + 1.25, WHITE, lw=1.9, z=8)
        ln(canvas, xm, y - 1.25, xm, y + 1.25, INK, lw=1.0, z=9)
        tx(canvas, 87.6, y, f"{100.0 * row['median']:.1f}%", sz=6.65, c=RUST if is_ch else INK, ha="right", bold=is_ch)

    return {
        "panel_a_n_genomes": int(len(b85)),
        "panel_a_n_groups": int(len(grp)),
        "panel_a_ch_median_v2r_pct": round(100.0 * float(grp.loc["Chondrichthyes", "median"]), 1),
    }


# Panel b: Observed / expected receptor counts across 39 vertebrate clades
def draw_panel_b(canvas: plt.Axes, scan: pd.DataFrame) -> dict:
    panel_head(
        canvas,
        94.0,
        2.4,
        "b",
        "Which clades have fewer OR genes than expected?",
        "Observed / expected counts across 39 clades (BUSCO ≥ 85%)",
    )

    s_or = scan[(scan["subset"] == "BUSCO85") & (scan["endpoint"] == "log1p_OR")].copy()
    s_tot = scan[(scan["subset"] == "BUSCO85") & (scan["endpoint"] == "log1p_OLR")].copy()
    m = s_or.merge(s_tot, on=["level", "group", "n_group"], suffixes=("_or", "_tot"))
    m["r_or"] = np.exp(m["delta_reml_lam_or"])
    m["r_tot"] = np.exp(m["delta_reml_lam_tot"])
    assert len(m) == 39

    # Inline legend
    dot(canvas, 95.4, 13.3, "#7D929C", s=11, ec=WHITE, lw=0.35)
    tx(canvas, 97.6, 13.3, "39 withheld clades", sz=6.5, c=DIM)
    ln(canvas, 127.8, 13.3, 132.5, 13.3, DIM, lw=0.65, ls="--")
    tx(canvas, 133.7, 13.3, "Ratio of 1", sz=6.5, c=DIM)
    ln(canvas, 149.8, 13.3, 154.5, 13.3, "#70939D", lw=0.85, ls=":")
    tx(canvas, 155.7, 13.3, "Equal ratios", sz=6.5, c=DIM)

    # Coordinate mapping (log2 scale: x in [-4.75, +2.45], y in [-5.65, +2.45])
    x_left, x_right = 107.0, 176.2
    y_top, y_bot = 17.0, 50.2
    lx_min, lx_max = -4.80, 2.40
    ly_min, ly_max = -5.65, 2.45

    def xb(r: float) -> float:
        return x_left + (x_right - x_left) * (np.log2(r) - lx_min) / (lx_max - lx_min)

    def yb(r: float) -> float:
        return y_bot - (y_bot - y_top) * (np.log2(r) - ly_min) / (ly_max - ly_min)

    # Gridlines & ticks
    for v, lab in [(1 / 16, "1/16"), (0.25, "1/4"), (1.0, "1"), (4.0, "4")]:
        xx, yy = xb(v), yb(v)
        c = DIM if v == 1.0 else GRID
        ls = "--" if v == 1.0 else "-"
        lw = 0.55 if v == 1.0 else 0.42
        ln(canvas, xx, y_top, xx, y_bot, c, lw=lw, ls=ls, z=2)
        ln(canvas, x_left, yy, x_right, yy, c, lw=lw, ls=ls, z=2)
        tx(canvas, xx, y_bot + 2.7, lab, sz=6.45, c=DIM, ha="center")
        tx(canvas, x_left - 1.6, yy, lab, sz=6.45, c=DIM, ha="right")

    # Equal-ratio line y = x (exact over overlap [-4.80, 2.40])
    ln(canvas, xb(2.0 ** -4.80), yb(2.0 ** -4.80), xb(2.0 ** 2.40), yb(2.0 ** 2.40), "#70939D", lw=0.85, ls=":", z=3)

    # Axes labels
    tx(canvas, 96.4, 33.6, "OR genes / expected", sz=6.9, c=INK, ha="center", rot=90)
    tx(canvas, 0.5 * (x_left + x_right), 57.3, "Total olfactory genes / expected", sz=6.9, c=INK, ha="center")

    # All 39 clades
    hl_groups = {"Chondrichthyes", "Actinopterygii", "Aves", "Dipnoi"}
    bg = m[~m["group"].isin(hl_groups)]
    dot(canvas, xb(bg["r_tot"].values), yb(bg["r_or"].values), "#879AA3", s=12, m="o", ec=WHITE, lw=0.35, z=5, alpha=0.82)

    # Highlighted focal clades with non-overlapping labels & clean leader lines
    callout_specs = [
        ("Actinopterygii", "Ray-finned fishes", 108.5, 20.5, "left", INK, False, 130.2, 20.8),
        ("Aves", "Birds", 108.5, 31.8, "left", INK, False, 115.6, 32.3),
        ("Dipnoi", "Lungfish", 174.8, 36.6, "right", TEAL, True, 168.4, 34.4),
    ]
    for grp_key, label, lx, ly, ha, col, is_b, ltip_x, ltip_y in callout_specs:
        r = m[m["group"] == grp_key].iloc[0]
        u, v = xb(float(r["r_tot"])), yb(float(r["r_or"]))
        dot(canvas, u, v, col, s=24, m="o", ec=WHITE, lw=0.55, z=8)
        ln(canvas, u, v, ltip_x, ltip_y, col, lw=0.55, z=6)
        tx(canvas, lx, ly, label, sz=6.65, c=col, ha=ha, bold=is_b, z=15)

    # Cartilaginous fishes (rust diamond)
    r_ch = m[m["group"] == "Chondrichthyes"].iloc[0]
    ch_x, ch_y = xb(float(r_ch["r_tot"])), yb(float(r_ch["r_or"]))
    dot(canvas, ch_x, ch_y, RUST, s=34, m="D", ec=WHITE, lw=0.65, z=10)
    ln(canvas, ch_x + 1.8, ch_y, 132.5, ch_y, RUST, lw=0.75, z=6)
    # White backdrop behind callout
    rect(canvas, 132.6, 40.8, 43.4, 9.2, WHITE, z=12)
    tx(canvas, 133.4, 42.3, "Cartilaginous fishes", sz=6.85, c=RUST, bold=True, z=16)
    tx(canvas, 133.4, 45.4, "Aquatic BM OR P = 0.0098", sz=6.35, c=INK, z=16)
    tx(canvas, 133.4, 48.2, "V2R count preserved P = 0.66", sz=6.35, c=TEAL, bold=True, z=16)

    return {
        "panel_b_n_clades": int(len(m)),
        "panel_b_ch_or_ratio": round(float(r_ch["r_or"]), 4),
        "panel_b_ch_tot_ratio": round(float(r_ch["r_tot"]), 4),
    }


# Panel c: Phylogeny + stacked receptor counts for all 14 cartilaginous fishes
def draw_panel_c(canvas: plt.Axes, ch_df: pd.DataFrame) -> dict:
    panel_head(
        canvas,
        2.0,
        65.2,
        "c",
        "Receptor genes in all 14 sharks, rays and chimaeras",
        "Consensus phylogeny aligned with intact OR, TAAR, V1R, and V2R counts",
    )

    tree_path = ROOT / "data" / "inputs" / "vertebrate_tree.nwk"
    T = Phylo.read(tree_path, "newick")
    ch_lookup = ch_df.set_index("species")
    tips = [t.name for t in T.get_terminals() if t.name in ch_lookup.index]
    assert len(tips) == 14

    # Inline family legend & column headers
    family_key(canvas, 2.5, 74.5)
    tx(canvas, 73.5, 74.5, "Intact genes", sz=6.55, c=DIM, ha="center", bold=True)
    tx(canvas, 99.4, 74.5, "Total", sz=6.55, c=DIM, ha="right", bold=True)

    y_map = {sp: 78.5 + 3.22 * i for i, sp in enumerate(tips)}

    def xc(n: float) -> float:
        return 56.8 + 0.56 * n

    # Vertical gridlines
    y_gtop, y_gbot = 76.7, 122.1
    for g in (0, 20, 40, 60):
        ln(canvas, xc(g), y_gtop, xc(g), y_gbot, GRID, lw=0.45, z=2)
        tx(canvas, xc(g), 124.2, str(g), sz=6.45, c=DIM, ha="center")

    # Draw pruned consensus phylogeny cleanly on left (x = 2.6..20.4)
    cl = T.common_ancestor(tips)
    depths = T.depths()
    mx = max(depths[t] for t in cl.get_terminals())

    def xtr(node) -> float:
        return 2.8 + 17.6 * (depths[node] - depths[cl]) / (mx - depths[cl])

    def visit(node):
        if node.is_terminal():
            return y_map.get(node.name)
        kids = [(ch, visit(ch)) for ch in node.clades]
        kids = [(ch, y) for ch, y in kids if y is not None]
        if not kids:
            return None
        xn = xtr(node)
        ln(canvas, xn, kids[0][1], xn, kids[-1][1], DIM, lw=0.62, z=4)
        for ch, yk in kids:
            ln(canvas, xn, yk, xtr(ch), yk, DIM, lw=0.62, z=4)
        return float(np.mean([yk for _, yk in kids]))

    visit(cl)

    n_low_busco = 0
    for sp in tips:
        r = ch_lookup.loc[sp]
        y = y_map[sp]
        is_focal = sp == "Hemiscyllium_ocellatum"
        busco = float(r["busco_quality"])
        if is_focal:
            rect(canvas, 1.8, y - 1.56, 98.2, 3.12, PEACH, z=0)

        tx(canvas, 21.8, y, sp.replace("_", " "), sz=6.55, c=INK, bold=is_focal, italic=True)
        if busco < 0.85:
            n_low_busco += 1
            tx(canvas, 54.4, y, "†", sz=6.85, c=DIM, ha="center", bold=True)

        offset = 0
        for gene, col in zip(FAM_ORDER, FAM_COLS):
            cnt = int(r[gene])
            if cnt > 0:
                rect(canvas, xc(offset), y - 1.08, 0.56 * cnt, 2.16, col, z=4)
            offset += cnt
        tx(canvas, 99.4, y, str(offset), sz=6.65, c=INK, ha="right", bold=is_focal)

    assert n_low_busco == 5
    tx(canvas, 2.4, 128.0, "† BUSCO < 85% (L. erinacea 7%, H. affinis 55%)", sz=6.35, c=DIM)
    tx(canvas, 73.6, 128.0, "Number of genes", sz=6.65, c=INK, ha="center")

    return {"panel_c_n_species": len(tips), "panel_c_n_below_85_busco": n_low_busco}


# Panel d: 2D vector schematic of teleost vs. shark lamella
EPITH_CREAM = "#F7F1E8"
EPITH_SHADE = "#EDE3D3"
EPITH_DIV = "#DED5C8"
STROMA_SLATE = "#DCE6EC"
STROMA_SHADE = "#C7D8E2"
OR_HILITE = "#A9CEE2"
OR_DARK = "#245576"
V2R_HILITE = "#9BD8CE"
V2R_DARK = "#005E55"
OB_FILL = "#D3ECE7"
OB_HILITE = "#ECF8F5"
OB_SHADE = "#B4DDD5"
GLOM_FILL = "#79C5B8"
GLOM_HILITE = "#C2EAE3"


def _cubic_curve(
    ax: plt.Axes,
    p0: tuple[float, float],
    c1: tuple[float, float],
    c2: tuple[float, float],
    p3: tuple[float, float],
    color: str,
    lw: float = 0.85,
    zorder: int = 8,
    alpha: float = 1.0,
) -> None:
    """Draw a smooth single cubic Bezier curve with rounded caps."""
    path = MplPath(
        [p0, c1, c2, p3],
        [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4],
    )
    ax.add_patch(
        PathPatch(
            path,
            facecolor="none",
            edgecolor=color,
            linewidth=lw,
            capstyle="round",
            joinstyle="round",
            alpha=alpha,
            zorder=zorder,
        )
    )


def _draw_ciliated_or_neuron(
    ax: plt.Axes,
    cx: float,
    y_surf: float,
    y_soma_bot: float,
) -> tuple[float, float]:
    """Draw a blue ciliated OR neuron with 5-cilium fan.

    Returns the basal axon exit point (x, y).
    """
    # Continuous smooth teardrop soma + slender dendrite + apical olfactory knob
    knob_y = y_surf + 0.30
    knob_r = 0.50
    neck_w = 0.30
    soma_mid_y = y_soma_bot + 1.85
    soma_hw = 1.48

    verts = [
        (cx, y_soma_bot),
        # Right half: base -> wide soma -> pinched dendrite -> olfactory knob
        (cx + 0.88, y_soma_bot),
        (cx + soma_hw, y_soma_bot + 0.65),
        (cx + soma_hw, soma_mid_y),
        (cx + soma_hw, soma_mid_y + 1.25),
        (cx + neck_w + 0.14, y_surf - 1.95),
        (cx + neck_w, y_surf - 0.65),
        (cx + neck_w, y_surf - 0.08),
        (cx + knob_r, y_surf + 0.02),
        (cx + knob_r, knob_y),
        # Top cap of olfactory knob
        (cx + knob_r, knob_y + 0.36),
        (cx + 0.24, knob_y + 0.52),
        (cx, knob_y + 0.52),
        (cx - 0.24, knob_y + 0.52),
        (cx - knob_r, knob_y + 0.36),
        (cx - knob_r, knob_y),
        # Left half: olfactory knob -> pinched dendrite -> wide soma -> base
        (cx - knob_r, y_surf + 0.02),
        (cx - neck_w, y_surf - 0.08),
        (cx - neck_w, y_surf - 0.65),
        (cx - neck_w - 0.14, y_surf - 1.95),
        (cx - soma_hw, soma_mid_y + 1.25),
        (cx - soma_hw, soma_mid_y),
        (cx - soma_hw, y_soma_bot + 0.65),
        (cx - 0.88, y_soma_bot),
        (cx, y_soma_bot),
    ]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(verts) - 1)
    cell_path = MplPath(verts, codes)

    # Fan of 5 graceful blue cilia radiating symmetrically from olfactory knob
    cilium_specs = [
        (-62.0, 3.05, -0.35),
        (-31.0, 3.30, -0.18),
        (0.0, 3.45, 0.0),
        (31.0, 3.30, 0.18),
        (62.0, 3.05, 0.35),
    ]
    base_y = knob_y + 0.32
    for deg, length, bend in cilium_specs:
        ang = np.deg2rad(90.0 - deg)
        dx, dy = np.cos(ang), np.sin(ang)
        # Subtle outward flex perpendicular to ray
        px, py = -dy, dx
        p0 = (cx + 0.24 * dx, base_y + 0.16 * dy)
        c1 = (cx + 0.42 * length * dx - 0.18 * bend * px, base_y + 0.42 * length * dy - 0.18 * bend * py)
        c2 = (cx + 0.78 * length * dx + 0.45 * bend * px, base_y + 0.78 * length * dy + 0.45 * bend * py)
        p3 = (cx + length * dx + 0.65 * bend * px, base_y + length * dy + 0.65 * bend * py)
        _cubic_curve(ax, p0, c1, c2, p3, color=BLUE, lw=0.88, zorder=7)

    # Main cel-shaded cell silhouette
    body = PathPatch(
        cell_path,
        facecolor=BLUE,
        edgecolor=INK,
        linewidth=0.62,
        joinstyle="round",
        zorder=9,
    )
    ax.add_patch(body)

    # Flat cel-shaded lower-right inner shadow clipped to cell body
    sh_ell = Ellipse(
        (cx + 0.58, soma_mid_y - 0.48),
        width=2.10,
        height=2.85,
        angle=12,
        facecolor=OR_DARK,
        edgecolor="none",
        alpha=0.45,
        zorder=9.2,
    )
    ax.add_patch(sh_ell)
    sh_ell.set_clip_path(body)

    # pale-blue specular highlight crescent on upper-left shoulder
    hi_ell = Ellipse(
        (cx - 0.62, soma_mid_y + 0.42),
        width=0.62,
        height=1.55,
        angle=-18,
        facecolor=OR_HILITE,
        edgecolor="none",
        alpha=0.88,
        zorder=9.4,
    )
    ax.add_patch(hi_ell)
    hi_ell.set_clip_path(body)

    # Tiny specular dot on olfactory knob
    ax.add_patch(
        Circle((cx - 0.14, knob_y + 0.16), radius=0.14, fc=OR_HILITE, ec="none", alpha=0.85, zorder=9.6)
    )

    # Neat subtle oval nucleus inside soma
    ax.add_patch(
        Ellipse(
            (cx + 0.04, soma_mid_y - 0.18),
            width=1.12,
            height=1.42,
            facecolor="#D8ECF6",
            edgecolor=OR_DARK,
            linewidth=0.42,
            alpha=0.88,
            zorder=9.7,
        )
    )

    # Re-stroke outline cleanly above clipped cel layers
    ax.add_patch(
        PathPatch(cell_path, facecolor="none", edgecolor=INK, linewidth=0.62, joinstyle="round", zorder=10)
    )

    return (cx, y_soma_bot)


def _draw_microvillous_v2r_neuron(
    ax: plt.Axes,
    x_surf: float,
    y_surf: float,
    nx: float,
    ny: float,
    length: float = 5.4,
    soma_hw: float = 1.52,
    neck_hw: float = 0.56,
    villi_len: float = 1.45,
    n_villi: int = 7,
    outline_lw: float = 0.60,
    villi_lw: float = 0.72,
    zorder: float = 9.0,
) -> tuple[float, float]:
    """Draw a teal microvillous V2R neuron at any orientation.

    (x_surf, y_surf) lies on the luminal surface; (nx, ny) is the outward unit
    normal pointing into the lumen. Returns the basal axon exit point (x, y).
    """
    tx_v, ty_v = -ny, nx  # tangent along surface

    def to_world(u: float, v: float) -> tuple[float, float]:
        # u = tangent offset, v = inward depth from luminal surface (>0 inward, <0 lumen)
        return (x_surf + u * tx_v - v * nx, y_surf + u * ty_v - v * ny)

    # Apical microvilli brush tuft protruding outward into lumen (v < 0)
    tuft_span = neck_hw * 1.18
    for i in range(n_villi):
        frac = -1.0 + 2.0 * i / max(1, n_villi - 1)
        u0 = frac * tuft_span * 0.85
        u1 = frac * tuft_span * 1.22
        # Gentle dome envelope so central microvilli are slightly taller
        vl = villi_len * (1.0 - 0.18 * frac * frac)
        p0 = to_world(u0, -0.04)
        p1 = to_world(u1, -vl)
        ax.plot(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color=TEAL,
            lw=villi_lw,
            solid_capstyle="round",
            zorder=zorder - 1.5,
        )

    # Plump rounded teardrop V2R soma tapering cleanly to flat-crowned apical neck
    soma_center_v = length * 0.62
    crown_hw = neck_hw * 1.12
    local_verts = [
        (0.0, length),
        # Right contour: basal tip -> wide plump soma -> short neck -> flat apical crown
        (soma_hw * 0.62, length),
        (soma_hw, length * 0.86),
        (soma_hw, soma_center_v),
        (soma_hw, length * 0.34),
        (neck_hw * 1.05, length * 0.24),
        (neck_hw, length * 0.14),
        (neck_hw, length * 0.05),
        (crown_hw, 0.02),
        (crown_hw, -0.06),
        # Apical crown edge
        (crown_hw * 0.45, -0.14),
        (-crown_hw * 0.45, -0.14),
        (-crown_hw, -0.06),
        # Left contour: apical crown -> short neck -> wide plump soma -> basal tip
        (-crown_hw, 0.02),
        (-neck_hw, length * 0.05),
        (-neck_hw, length * 0.14),
        (-neck_hw * 1.05, length * 0.24),
        (-soma_hw, length * 0.34),
        (-soma_hw, soma_center_v),
        (-soma_hw, length * 0.86),
        (-soma_hw * 0.62, length),
        (0.0, length),
    ]
    w_verts = [to_world(u, v) for (u, v) in local_verts]
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(w_verts) - 1)
    cell_path = MplPath(w_verts, codes)

    body = PathPatch(
        cell_path,
        facecolor=TEAL,
        edgecolor=INK,
        linewidth=outline_lw,
        joinstyle="round",
        zorder=zorder,
    )
    ax.add_patch(body)

    # Local orientation angle in degrees for inner cel-highlight & nucleus
    ang_deg = float(np.rad2deg(np.arctan2(ty_v, tx_v)))

    # Subtle cel-shaded inner shadow along one side
    sh_c = to_world(soma_hw * 0.36, soma_center_v + length * 0.09)
    sh_ell = Ellipse(
        sh_c,
        width=soma_hw * 1.35,
        height=length * 0.56,
        angle=ang_deg + 10.0,
        facecolor=V2R_DARK,
        edgecolor="none",
        alpha=0.42,
        zorder=zorder + 0.2,
    )
    ax.add_patch(sh_ell)
    sh_ell.set_clip_path(body)

    # pale-teal specular highlight crescent
    hi_c = to_world(-soma_hw * 0.42, soma_center_v - length * 0.08)
    hi_ell = Ellipse(
        hi_c,
        width=soma_hw * 0.42,
        height=length * 0.32,
        angle=ang_deg - 18.0,
        facecolor=V2R_HILITE,
        edgecolor="none",
        alpha=0.88,
        zorder=zorder + 0.4,
    )
    ax.add_patch(hi_ell)
    hi_ell.set_clip_path(body)

    # Clean small pale-mint nucleus oval
    nuc_c = to_world(soma_hw * 0.03, soma_center_v + length * 0.04)
    ax.add_patch(
        Ellipse(
            nuc_c,
            width=soma_hw * 0.72,
            height=length * 0.27,
            angle=ang_deg,
            facecolor="#D4F0EB",
            edgecolor=V2R_DARK,
            linewidth=max(0.32, outline_lw * 0.65),
            alpha=0.90,
            zorder=zorder + 0.6,
        )
    )

    # dark outline above clipped highlights
    ax.add_patch(
        PathPatch(cell_path, facecolor="none", edgecolor=INK, linewidth=outline_lw, joinstyle="round", zorder=zorder + 0.9)
    )

    return to_world(0.0, length)


def _draw_teleost_lamella(ax: plt.Axes) -> None:
    """Pure vector 2D textbook cartoon: teleost smooth primary lamella."""
    ax.set_xlim(0.0, 39.2)
    ax.set_ylim(0.0, 22.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.patch.set_alpha(0.0)

    x0, x1 = 1.4, 37.6
    w = x1 - x0
    y_bas_bot = 8.15
    y_bas_top = 10.05
    y_epi_top = 18.10

    # Composite rounded slab clip path (epithelium + basal lamina)
    slab_box = FancyBboxPatch(
        (x0, y_bas_bot),
        w,
        y_epi_top - y_bas_bot,
        boxstyle="round,pad=0,rounding_size=1.25",
        facecolor=EPITH_CREAM,
        edgecolor="none",
        zorder=1,
    )
    ax.add_patch(slab_box)

    # Subtle cel-shaded top highlight & bottom warm shadow inside cream epithelium
    epi_hi = Rectangle((x0, y_epi_top - 0.52), w, 0.52, fc="#FCF9F4", ec="none", zorder=1.3)
    epi_sh = Rectangle((x0, y_bas_top), w, 0.98, fc=EPITH_SHADE, ec="none", zorder=1.3)
    ax.add_patch(epi_hi)
    ax.add_patch(epi_sh)
    epi_hi.set_clip_path(slab_box)
    epi_sh.set_clip_path(slab_box)

    # Pale-slate basal lamina band along bottom of slab
    basal_rect = Rectangle((x0, y_bas_bot), w, y_bas_top - y_bas_bot, fc=STROMA_SLATE, ec="none", zorder=1.6)
    basal_sh = Rectangle((x0, y_bas_bot), w, 0.55, fc=STROMA_SHADE, ec="none", zorder=1.8)
    ax.add_patch(basal_rect)
    ax.add_patch(basal_sh)
    basal_rect.set_clip_path(slab_box)
    basal_sh.set_clip_path(slab_box)

    # Clean basement membrane horizontal line + dark slab outline (simplified: no busy cell dividers)
    bm_line = ax.plot([x0, x1], [y_bas_top, y_bas_top], color=INK, lw=0.58, zorder=5.5)[0]
    bm_line.set_clip_path(slab_box)
    ax.add_patch(
        FancyBboxPatch(
            (x0, y_bas_bot),
            w,
            y_epi_top - y_bas_bot,
            boxstyle="round,pad=0,rounding_size=1.25",
            facecolor="none",
            edgecolor=INK,
            linewidth=0.86,
            zorder=6,
        )
    )

    # 4 alternating neurons (2 blue ciliated OR + 2 teal microvillous V2R)
    neuron_specs = [
        ("OR", 7.4, 3.80),
        ("V2R", 15.2, 4.45),
        ("OR", 23.0, 5.10),
        ("V2R", 30.8, 5.75),
    ]

    for kind, cx, lane_y in neuron_specs:
        if kind == "OR":
            ax_x, ax_y = _draw_ciliated_or_neuron(ax, cx, y_surf=y_epi_top, y_soma_bot=10.95)
            col = BLUE
        else:
            ax_x, ax_y = _draw_microvillous_v2r_neuron(
                ax,
                x_surf=cx,
                y_surf=y_epi_top,
                nx=0.0,
                ny=1.0,
                length=5.50,
                soma_hw=1.55,
                neck_hw=0.52,
                villi_len=1.45,
                n_villi=5,
                outline_lw=0.62,
                villi_lw=0.72,
                zorder=9.0,
            )
            col = TEAL

        # Straight exit through basal lamina, then smooth sweep right into non-crossing bundle
        p0 = (ax_x, ax_y + 0.08)
        p_exit = (ax_x, y_bas_bot - 0.15)
        ax.plot([p0[0], p_exit[0]], [p0[1], p_exit[1]], color=col, lw=0.88, zorder=6.8, solid_capstyle="round")

        x_join = min(35.8, ax_x + 4.8)
        c1 = (ax_x, lane_y + 0.55)
        c2 = (ax_x + 1.5, lane_y)
        p_mid = (x_join, lane_y)
        _cubic_curve(ax, p_exit, c1, c2, p_mid, color=col, lw=0.88, zorder=6.8)
        ax.plot([x_join, 37.0], [lane_y, lane_y], color=col, lw=0.88, zorder=6.8, solid_capstyle="round")

    # Clean slim directional arrow clearly separated to the right of the mixed axon bundle
    ax.annotate(
        "",
        xy=(39.0, 4.79),
        xytext=(37.55, 4.79),
        arrowprops=dict(arrowstyle="-|>", color=DIM, lw=0.75, mutation_scale=6.0),
        zorder=8,
    )
    ax.text(
        1.6,
        0.75,
        "Mixed OR + V2R axons",
        fontsize=6.25,
        color=DIM,
        ha="left",
        va="bottom",
        zorder=12,
    )


def _pleated_ribbon_points(
    fold_xs: list[float],
    y_crest: float,
    y_cleft: float,
    r_core: float,
    r_cleft: float,
    d: float,
    n_arc: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact G1-continuous outer luminal and inner basal curves for 3 pleated folds."""
    R_crest = r_core + d
    R_trough = r_cleft + d
    half_p = R_crest + r_cleft

    outer_pts: list[tuple[float, float]] = []
    inner_pts: list[tuple[float, float]] = []

    def add_arc(cx: float, cy: float, rad: float, a0: float, a1: float, target: list[tuple[float, float]]) -> None:
        angs = np.linspace(a0, a1, n_arc)
        for a in angs:
            target.append((cx + rad * np.cos(a), cy + rad * np.sin(a)))

    # Left outer smooth fillet curving gracefully from a tapered lateral edge into Fold 1
    xc_left = fold_xs[0] - half_p
    add_arc(xc_left, y_cleft, r_cleft, -0.36 * np.pi, 0.0, outer_pts)
    add_arc(xc_left, y_cleft, R_trough, -0.36 * np.pi, 0.0, inner_pts)

    for k, xk in enumerate(fold_xs):
        # Rise along left vertical wall to crest semicircle (pi -> 0 clockwise)
        add_arc(xk, y_crest, R_crest, np.pi, 0.0, outer_pts)
        add_arc(xk, y_crest, r_core, np.pi, 0.0, inner_pts)

        # Descend along right vertical wall into cleft (or right outer exit on last fold)
        if k < len(fold_xs) - 1:
            xc_mid = xk + half_p
            add_arc(xc_mid, y_cleft, r_cleft, np.pi, 2.0 * np.pi, outer_pts)
            add_arc(xc_mid, y_cleft, R_trough, np.pi, 2.0 * np.pi, inner_pts)
        else:
            xc_right = xk + half_p
            add_arc(xc_right, y_cleft, r_cleft, np.pi, 1.36 * np.pi, outer_pts)
            add_arc(xc_right, y_cleft, R_trough, np.pi, 1.36 * np.pi, inner_pts)

    return np.asarray(outer_pts, dtype=float), np.asarray(inner_pts, dtype=float)


def _draw_shark_pleated_lamella(ax: plt.Axes) -> None:
    """Simplified 2D textbook cartoon: 2 generous shark pleated V2R folds + olfactory bulb."""
    ax.set_xlim(0.0, 39.2)
    ax.set_ylim(0.0, 24.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.patch.set_alpha(0.0)

    # Simplified, spacious 2-fold pleated lamella geometry
    d = 2.75          # epithelium ribbon thickness
    r_core = 1.65     # generous stromal core radius inside each fold
    r_cleft = 2.05    # wide water cleft radius between folds
    R_crest = r_core + d     # 4.40
    half_p = R_crest + r_cleft  # 6.45 -> period = 12.90
    fold_xs = [10.4, 23.3]
    y_crest = 19.15
    y_cleft = 15.85

    outer_pts, inner_pts = _pleated_ribbon_points(fold_xs, y_crest, y_cleft, r_core, r_cleft, d)

    # 1. Pale-slate stromal core filling inside both folds + clean curved basal border
    x_l_in, y_l_in = inner_pts[0]
    x_r_in, y_r_in = inner_pts[-1]
    t_b = np.linspace(0.0, 1.0, 40)
    p0_b = np.array([x_r_in, y_r_in - 1.30])
    c1_b = np.array([25.0, 9.6])
    c2_b = np.array([9.0, 9.6])
    p3_b = np.array([x_l_in, y_l_in - 1.30])
    base_curve = (
        ((1 - t_b) ** 3)[:, None] * p0_b
        + (3 * ((1 - t_b) ** 2) * t_b)[:, None] * c1_b
        + (3 * (1 - t_b) * (t_b ** 2))[:, None] * c2_b
        + (t_b ** 3)[:, None] * p3_b
    )

    stroma_patch = Polygon(
        np.vstack([inner_pts, base_curve]),
        closed=True,
        facecolor=STROMA_SLATE,
        edgecolor=INK,
        linewidth=0.78,
        joinstyle="round",
        zorder=2,
    )
    ax.add_patch(stroma_patch)

    # 2. Clean pleated cream epithelial ribbon with rounded end-caps (no busy divider lines)
    l_mid = 0.5 * (outer_pts[0] + inner_pts[0])
    l_vec = outer_pts[0] - l_mid
    l_rad = float(np.hypot(l_vec[0], l_vec[1]))
    l_ang0 = float(np.arctan2(l_vec[1], l_vec[0]))
    l_cap = np.array(
        [[l_mid[0] + l_rad * np.cos(a), l_mid[1] + l_rad * np.sin(a)] for a in np.linspace(l_ang0 + np.pi, l_ang0, 12)]
    )
    r_mid = 0.5 * (outer_pts[-1] + inner_pts[-1])
    r_vec = outer_pts[-1] - r_mid
    r_rad = float(np.hypot(r_vec[0], r_vec[1]))
    r_ang0 = float(np.arctan2(r_vec[1], r_vec[0]))
    r_cap = np.array(
        [[r_mid[0] + r_rad * np.cos(a), r_mid[1] + r_rad * np.sin(a)] for a in np.linspace(r_ang0, r_ang0 - np.pi, 12)]
    )
    ribbon_patch = Polygon(
        np.vstack([outer_pts, r_cap[1:-1], inner_pts[::-1], l_cap[1:-1]]),
        closed=True,
        facecolor=EPITH_CREAM,
        edgecolor=INK,
        linewidth=0.86,
        joinstyle="round",
        zorder=4,
    )
    ax.add_patch(ribbon_patch)

    # 3. Clean simple rounded olfactory bulb (bottom right) with 2 clean glomeruli
    ob_verts = [
        (22.4, 5.15),
        (24.5, 6.75), (27.8, 7.55), (31.8, 7.50),
        (35.8, 7.45), (38.0, 5.95), (38.0, 4.10),
        (38.0, 2.25), (35.5, 0.90), (31.5, 0.90),
        (27.4, 0.90), (24.4, 1.75), (22.4, 3.05),
        (21.3, 3.70), (21.3, 4.50), (22.4, 5.15),
    ]
    ob_path = MplPath(ob_verts, [MplPath.MOVETO] + [MplPath.CURVE4] * (len(ob_verts) - 1))
    ob_body = PathPatch(ob_path, facecolor=OB_FILL, edgecolor=INK, linewidth=0.88, joinstyle="round", zorder=5)
    ax.add_patch(ob_body)

    glom_centers = [
        (29.2, 3.10, 1.25),
        (33.4, 5.05, 1.25),
    ]
    for gx, gy, gr in glom_centers:
        ax.add_patch(Circle((gx, gy), radius=gr, fc=GLOM_FILL, ec=INK, lw=0.62, zorder=8.2))

    # 4. 6 spacious teal microvillous V2R neurons (3 per generous fold: left wall, crest, right wall)
    for k, xk in enumerate(fold_xs):
        gx, gy, gr = glom_centers[k]
        placements = [
            (xk - R_crest, 17.55, -1.0, 0.0, -0.50),
            (xk, y_crest + R_crest, 0.0, 1.0, 0.0),
            (xk + R_crest, 17.55, 1.0, 0.0, 0.50),
        ]
        for j, (xs, ys, nx, ny, cdx) in enumerate(placements):
            ax_x, ax_y = _draw_microvillous_v2r_neuron(
                ax,
                x_surf=xs,
                y_surf=ys,
                nx=nx,
                ny=ny,
                length=2.55,
                soma_hw=1.02,
                neck_hw=0.36,
                villi_len=0.80,
                n_villi=5,
                outline_lw=0.52,
                villi_lw=0.60,
                zorder=9.0,
            )
            cx_stalk = xk + cdx
            y_stalk_top = 19.3 if j == 1 else 16.6
            y_stalk_bot = 10.8
            if j != 1:
                _cubic_curve(
                    ax, (ax_x, ax_y), (cx_stalk, ax_y), (cx_stalk, ax_y - 0.35), (cx_stalk, y_stalk_top),
                    color=TEAL, lw=0.72, zorder=6.8,
                )
            else:
                ax.plot([ax_x, cx_stalk], [ax_y, y_stalk_top], color=TEAL, lw=0.72, zorder=6.8)
            ax.plot([cx_stalk, cx_stalk], [y_stalk_top, y_stalk_bot], color=TEAL, lw=0.72, zorder=6.8, solid_capstyle="round")

            j_off = (j - 1) * 0.32
            p_end = (gx - gr * 0.72, gy + j_off * 0.72)
            if k == 0:
                c1, c2 = (cx_stalk, 4.6 + j_off * 0.55), (17.5, 3.0 + j_off * 0.65)
            else:
                c1, c2 = (cx_stalk, 6.2 + j_off * 0.45), (24.0, 5.1 + j_off * 0.60)
            _cubic_curve(ax, (cx_stalk, y_stalk_bot), c1, c2, p_end, color=TEAL, lw=0.74, zorder=7.4)

    ax.text(19.4, 1.75, "Olfactory bulb", fontsize=6.25, fontweight="bold", color=TEAL, ha="right", va="center", zorder=12)
    ax.plot([20.0, 22.8], [1.75, 2.35], color=TEAL, lw=0.60, zorder=11, solid_capstyle="round")


def draw_panel_d(fig: plt.Figure, canvas: plt.Axes) -> None:
    panel_head(
        canvas,
        104.0,
        65.2,
        "d",
        "Teleost and shark olfactory epithelia",
        "Smooth teleost sheet vs. pleated shark secondary folds",
    )

    # 1. Top block: Teleost smooth primary lamella (pure vector cartoon)
    tx(canvas, 104.5, 75.5, "Teleost: smooth primary lamella", sz=6.95, c=BLUE, bold=True)
    ax_tel = mm_ax(fig, 104.2, 77.6, 39.2, 22.8, w_total_mm=W_MM, h_total_mm=H_MM, zorder=4)
    _draw_teleost_lamella(ax_tel)

    # Clean aligned right-side labels
    dot(canvas, 145.2, 83.2, BLUE, s=11, ec=WHITE, lw=0.35, z=8)
    tx(canvas, 147.2, 83.2, "Ciliated OR neurons", sz=6.5, c=BLUE, bold=True)
    tx(canvas, 147.2, 86.2, "Main teleost pathway", sz=6.25, c=DIM)

    dot(canvas, 145.2, 92.0, TEAL, s=11, ec=WHITE, lw=0.35, z=8)
    tx(canvas, 147.2, 92.0, "Microvillous V2R neurons", sz=6.5, c=TEAL, bold=True)
    tx(canvas, 147.2, 95.0, "Shared on smooth sheet", sz=6.25, c=DIM)

    # Thin subtle dashed separator
    ln(canvas, 104.5, 101.8, 178.0, 101.8, GRID, lw=0.6, ls="--", z=3)

    # 2. Bottom block: Shark pleated secondary-fold lamella (pure vector cartoon)
    tx(canvas, 104.5, 104.4, "Shark: pleated secondary-fold lamella", sz=6.95, c=RUST, bold=True)
    ax_shk = mm_ax(fig, 104.2, 106.4, 39.2, 24.4, w_total_mm=W_MM, h_total_mm=H_MM, zorder=4)
    _draw_shark_pleated_lamella(ax_shk)

    dot(canvas, 145.2, 110.2, TEAL, s=11, ec=WHITE, lw=0.35, z=8)
    tx(canvas, 147.2, 110.2, "Microvillous V2R only", sz=6.5, c=TEAL, bold=True)
    tx(canvas, 147.2, 113.1, "Ciliated ORs lost", sz=6.25, c=DIM)

    dot(canvas, 145.2, 118.2, INK, s=11, ec=WHITE, lw=0.35, z=8)
    tx(canvas, 147.2, 118.2, "3.5–4.5× area gain", sz=6.5, c=INK, bold=True)
    tx(canvas, 147.2, 121.1, "From secondary folds", sz=6.25, c=DIM)

    dot(canvas, 145.2, 126.2, RUST, s=11, ec=WHITE, lw=0.35, z=8)
    tx(canvas, 147.2, 126.2, "OB up to 18% of brain", sz=6.5, c=RUST, bold=True)
    tx(canvas, 147.2, 129.1, "~50:1 axon convergence", sz=6.25, c=DIM)


# Panel e: Full-width unit strip (one tile per gene | one mark per fold)
def draw_panel_e(canvas: plt.Axes, pairs_df: pd.DataFrame) -> dict:
    panel_head(
        canvas,
        2.0,
        134.4,
        "e",
        "Equal gene totals, up to 105× more olfactory folds",
        "Three high-BUSCO (≥ 90.6%) shark–teleost pairs contrasting intact gene counts with rosette folds",
    )

    # Inline legend strip
    family_key(canvas, 2.5, 143.6, step_list=(0.0, 11.8, 27.2, 40.6))
    rect(canvas, 56.5, 142.5, 0.72, 2.2, TEAL, z=5)
    tx(canvas, 58.6, 143.6, "One coloured tile per gene", sz=6.5, c=DIM)
    rect(canvas, 96.5, 142.4, 0.42, 2.4, RUST, z=5)
    tx(canvas, 98.4, 143.6, "One vertical mark per primary fold", sz=6.5, c=DIM)
    tx(canvas, 177.8, 143.6, "All 6 genomes: BUSCO ≥ 90.6%", sz=6.4, c=DIM, ha="right")

    # Column headers
    tx(canvas, 2.5, 147.8, "Species (BUSCO)", sz=6.55, c=DIM, bold=True)
    tx(canvas, 38.6, 147.8, "Group", sz=6.55, c=DIM, bold=True)
    tx(canvas, 49.5, 147.8, "Intact receptor genes", sz=6.55, c=DIM, bold=True)
    tx(canvas, 90.8, 147.8, "Total", sz=6.55, c=DIM, ha="right", bold=True)
    tx(canvas, 94.2, 147.8, "Primary folds per rosette", sz=6.55, c=DIM, bold=True)
    tx(canvas, 167.2, 147.8, "Folds", sz=6.55, c=DIM, ha="right", bold=True)
    tx(canvas, 177.8, 147.8, "Ratio", sz=6.55, c=RUST, ha="right", bold=True)

    pair_ids = [
        "Pair_1_Exact_OLR50",
        "Pair_2A_NearExact_Extreme",
        "Pair_2C_Apex_Pelagic_HighestBUSCO",
    ]
    pair_rows = [pairs_df[pairs_df["pair_id"] == pid].iloc[0] for pid in pair_ids]

    row_h = 3.72
    pair_gap = 1.25
    y0 = 152.0
    ratios_out = []

    for i, r in enumerate(pair_rows):
        y_tel = y0 + i * (2 * row_h + pair_gap)
        y_sh = y_tel + row_h + 0.18
        y_mid = 0.5 * (y_tel + y_sh)

        # Alternating light-cool / soft-peach bands matching ED4a DNA
        rect(canvas, 1.8, y_tel - row_h / 2.0, 176.4, row_h, "#F0F6F7", z=0)
        rect(
            canvas,
            1.8,
            y_sh - row_h / 2.0,
            176.4,
            row_h,
            PEACH if i == 0 else "#FFF5E8",
            z=0,
        )

        entries = [
            (
                y_tel,
                str(r["teleost_species"]).replace("_", " "),
                int(round(float(r["teleost_busco"]) * 100)),
                "Ray-fin",
                BLUE,
                [int(r["teleost_OR"]), int(r["teleost_TAAR"]), int(r["teleost_V1R"]), int(r["teleost_V2R"])],
                int(r["teleost_OLR"]),
                int(round(float(r["teleost_lamellae"]))),
            ),
            (
                y_sh,
                str(r["shark_species"]).replace("_", " "),
                int(round(float(r["shark_busco"]) * 100)),
                "Shark",
                RUST,
                [int(r["shark_OR"]), int(r["shark_TAAR"]), int(r["shark_V1R"]), int(r["shark_V2R"])],
                int(r["shark_OLR"]),
                int(round(float(r["shark_lamellae"]))),
            ),
        ]

        for y_r, sp_name, busco_pct, grp_lbl, col, counts, tot, n_folds in entries:
            tx(canvas, 2.5, y_r, f"{sp_name}", sz=6.5, c=INK, italic=True, bold=(i == 0 and grp_lbl == "Shark"))
            tx(canvas, 37.2, y_r, f"{busco_pct}%", sz=6.25, c=DIM, ha="right")
            tx(canvas, 38.6, y_r, grp_lbl, sz=6.45, c=col, bold=True)

            # One coloured tile per intact receptor gene
            off = 49.5
            tile_w, tile_step = 0.54, 0.66
            for cnt, fcol in zip(counts, FAM_COLS):
                for _ in range(cnt):
                    rect(canvas, off, y_r - 1.28, tile_w, 2.56, fcol, z=4)
                    off += tile_step

            tx(canvas, 90.8, y_r, str(tot), sz=6.85, c=INK, ha="right", bold=True)

            # One vertical mark per primary fold
            mark_w, mark_step = 0.37, 0.62
            for q in range(n_folds):
                rect(canvas, 94.2 + q * mark_step, y_r - 1.32, mark_w, 2.64, col, z=4)

            tx(canvas, 167.2, y_r, str(n_folds), sz=7.1, c=col, ha="right", bold=True)

        # Clean vertical bracket & bold fold-ratio badge
        ratio = float(r["ratio_lamellae_shark_over_teleost"])
        ratios_out.append(round(ratio, 1))
        ln(canvas, 169.0, y_tel, 169.8, y_tel, RUST, lw=0.55, z=5)
        ln(canvas, 169.0, y_sh, 169.8, y_sh, RUST, lw=0.55, z=5)
        ln(canvas, 169.8, y_tel, 169.8, y_sh, RUST, lw=0.55, z=5)
        tx(canvas, 177.8, y_mid, f"{ratio:.0f}×", sz=8.1, c=RUST, ha="right", bold=True)

    return {"panel_e_ratios": ratios_out}


# Panels f & g: Teleost scaling (n=84) vs. Sharks (n=6) in OR and V2R domains
def _fit_teleost_pgls(tele: pd.DataFrame, C_full: np.ndarray, x_col: str):
    idx_t = tele.index.values
    C_sub = C_full[np.ix_(idx_t, idx_t)]
    Cinv = np.linalg.inv(C_sub)
    y_t = tele["y_fish_folds"].values
    x_vals = np.log1p(tele[x_col].values)
    X = np.column_stack([np.ones_like(x_vals), x_vals])
    cov_b = np.linalg.inv(X.T @ Cinv @ X)
    b = cov_b @ (X.T @ Cinv @ y_t)
    resid = y_t - X @ b
    s2 = float((resid.T @ Cinv @ resid) / (len(y_t) - 2))
    se_beta = float(np.sqrt(s2 * cov_b[1, 1]))
    ones = np.ones_like(x_vals)
    x_bar = float((ones @ Cinv @ x_vals) / (ones @ Cinv @ ones))
    return float(b[0]), float(b[1]), se_beta, x_bar


def draw_panel_f_g(
    fig: plt.Figure,
    canvas: plt.Axes,
    vp: pd.DataFrame,
    shark_preds: pd.DataFrame,
) -> dict:
    tele = vp[
        (vp["class"] == "Actinopterygii")
        & (vp["in_tree"] == True)
        & (vp["busco_quality"] >= 0.85)
        & (vp["y_fish_folds"].notna())
    ].copy()
    assert len(tele) == 84

    arr = np.load(ROOT / "data" / "inputs" / "arrays.npz", allow_pickle=True)
    C_full = arr["C_full"]

    sh_or = shark_preds[
        (shark_preds["regime"] == "shark_transfer_from_busco85_intree_n84")
        & (shark_preds["model"] == "Tree+OR")
    ].copy()
    sh_v2r = shark_preds[
        (shark_preds["regime"] == "shark_transfer_from_busco85_intree_n84")
        & (shark_preds["model"] == "Tree+V2R")
    ].copy()
    assert len(sh_or) == 6 and len(sh_v2r) == 6

    y_ticks_raw = [0, 3, 10, 30, 100, 300]
    y_ticks_pos = [np.log1p(v) for v in y_ticks_raw]
    halo = [pe.withStroke(linewidth=2.2, foreground=WHITE)]

    # ---------------- Panel f: OR domain collapse ----------------
    compact_head(
        canvas,
        2.0,
        181.8,
        "f",
        "Sharks lie outside the teleost OR range",
        "Sharks (6–10 ORs) vs. 84 teleosts; MSE = 6.24",
    )

    ax_f = mm_ax(fig, 11.4, 195.2, 45.2, 29.5, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_f, grid_axis="y")

    a_or, b_or, se_or, xbar_or = _fit_teleost_pgls(tele, C_full, "OR")
    x_t_or = np.log1p(tele["OR"].values)
    y_t = tele["y_fish_folds"].values

    # Pale peach shading for < 15 ORs
    ax_f.axvspan(np.log1p(4.5), np.log1p(15.0), color=PEACH, alpha=0.85, zorder=0)
    ax_f.axvline(np.log1p(15.0), color=RUST, lw=0.75, ls="--", zorder=2)

    ax_f.scatter(
        x_t_or, y_t, s=14, c=BLUE, alpha=0.52, edgecolors=WHITE, linewidths=0.3, zorder=4
    )

    xg_in = np.linspace(np.log1p(20), np.log1p(655), 100)
    yg_in = a_or + b_or * xg_in
    band = 1.96 * se_or * np.abs(xg_in - xbar_or) + 0.16
    ax_f.fill_between(xg_in, yg_in - band, yg_in + band, color=tint(BLUE, 0.22), edgecolor="none", zorder=2)
    ax_f.plot(xg_in, yg_in, color=BLUE, lw=1.45, zorder=5)

    xg_ex = np.linspace(np.log1p(5.8), np.log1p(20), 40)
    ax_f.plot(xg_ex, a_or + b_or * xg_ex, color=RUST, lw=1.35, ls="--", zorder=5)

    ax_f.scatter(
        np.log1p(sh_or["OR"].values),
        sh_or["obs_log1p"].values,
        s=26,
        c=RUST,
        edgecolors=WHITE,
        linewidths=0.55,
        marker="D",
        zorder=8,
    )

    # C. carcharias extrapolation drop: 81 observed vs 3.9 predicted
    cc = sh_or[sh_or["species"] == "Carcharodon_carcharias"].iloc[0]
    cc_x, cc_obs, cc_pred = np.log1p(float(cc["OR"])), float(cc["obs_log1p"]), float(cc["pred_log1p"])
    ax_f.scatter([cc_x], [cc_pred], s=22, facecolor=WHITE, edgecolor=RUST, lw=1.1, marker="o", zorder=9)
    ax_f.annotate(
        "",
        xy=(cc_x, cc_obs - 0.18),
        xytext=(cc_x, cc_pred + 0.16),
        arrowprops=dict(arrowstyle="<->", color=RUST, lw=0.95, mutation_scale=6.5),
        zorder=7,
    )
    ax_f.text(
        np.log1p(22.0),
        5.05,
        "White shark:\n81 vs. 3.9 pred",
        fontsize=6.35,
        fontweight="bold",
        color=RUST,
        ha="left",
        va="center",
        path_effects=halo,
        zorder=10,
    )
    ax_f.annotate(
        "",
        xy=(cc_x + 0.08, 0.5 * (cc_obs + cc_pred) + 0.15),
        xytext=(np.log1p(21.0), 4.75),
        arrowprops=dict(arrowstyle="-|>", color=RUST, lw=0.7, mutation_scale=6),
        zorder=9,
    )
    ax_f.text(
        np.log1p(8.5),
        5.72,
        "<15 ORs",
        fontsize=6.35,
        fontweight="bold",
        color=RUST,
        ha="center",
        va="top",
    )
    rho_or, _ = spearmanr(x_t_or, y_t)
    canvas.text(
        6.4,
        189.2,
        f"Spearman $\\rho$ = {rho_or:.2f}; $\\beta$ = +0.59, P = 2.9×10$^{{-4}}$",
        fontsize=6.25,
        color=DIM,
        ha="left",
        va="top",
        zorder=20,
    )

    or_ticks = [5, 15, 50, 200, 600]
    ax_f.set_xticks([np.log1p(v) for v in or_ticks])
    ax_f.set_xticklabels([str(v) for v in or_ticks], fontsize=6.45)
    ax_f.set_yticks(y_ticks_pos)
    ax_f.set_yticklabels([str(v) for v in y_ticks_raw], fontsize=6.45)
    ax_f.set_xlim(np.log1p(4.5), np.log1p(780))
    ax_f.set_ylim(-0.22, 5.95)
    ax_f.set_xlabel("Intact OR genes", fontsize=6.8, labelpad=2.0)
    ax_f.set_ylabel("Primary folds", fontsize=6.8, labelpad=2.0)

    # ---------------- Panel g: V2R in-domain rescue ----------------
    compact_head(
        canvas,
        62.0,
        181.8,
        "g",
        "Sharks lie within the teleost V2R range",
        "Sharks (13–36 V2Rs) vs. 84 teleosts; MSE = 0.92",
    )

    ax_g = mm_ax(fig, 71.2, 195.2, 45.2, 29.5, w_total_mm=W_MM, h_total_mm=H_MM)
    style_ax(ax_g, grid_axis="y")

    a_v, b_v, se_v, xbar_v = _fit_teleost_pgls(tele, C_full, "V2R")
    x_t_v = np.log1p(tele["V2R"].values)

    # Pale teal band for shark V2R range (13-36 inside teleost 3-189)
    ax_g.axvspan(np.log1p(13), np.log1p(36), color=PALE_TEAL, alpha=0.95, zorder=0)
    ax_g.axvline(np.log1p(13), color=TEAL, lw=0.65, ls=":", zorder=2)
    ax_g.axvline(np.log1p(36), color=TEAL, lw=0.65, ls=":", zorder=2)

    ax_g.scatter(
        x_t_v, y_t, s=14, c=BLUE, alpha=0.52, edgecolors=WHITE, linewidths=0.3, zorder=4
    )

    xg_v = np.linspace(np.log1p(3), np.log1p(189), 100)
    yg_v = a_v + b_v * xg_v
    band_v = 1.96 * se_v * np.abs(xg_v - xbar_v) + 0.16
    ax_g.fill_between(xg_v, yg_v - band_v, yg_v + band_v, color=tint(TEAL, 0.22), edgecolor="none", zorder=2)
    ax_g.plot(xg_v, yg_v, color=TEAL, lw=1.5, zorder=5)

    ax_g.scatter(
        np.log1p(sh_v2r["V2R"].values),
        sh_v2r["obs_log1p"].values,
        s=26,
        c=RUST,
        edgecolors=WHITE,
        linewidths=0.55,
        marker="D",
        zorder=8,
    )

    med_x = np.log1p(31.5)
    med_y = np.log1p(30.1)
    ax_g.scatter([med_x], [med_y], s=26, facecolor=TEAL, edgecolor=WHITE, lw=0.65, marker="^", zorder=9)
    ax_g.annotate(
        "Med. pred: 30.1\n(vs. 5.2 w/ OR)",
        xy=(med_x + 0.08, med_y - 0.10),
        xytext=(np.log1p(48.0), 1.68),
        fontsize=6.35,
        fontweight="bold",
        color=TEAL,
        ha="left",
        va="center",
        path_effects=halo,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.75, mutation_scale=6),
        zorder=10,
    )

    ax_g.text(
        np.log1p(22.0),
        5.72,
        "13–36 V2Rs",
        fontsize=6.35,
        fontweight="bold",
        color=TEAL,
        ha="center",
        va="top",
        path_effects=halo,
        zorder=10,
    )
    rho_v, _ = spearmanr(x_t_v, y_t)
    canvas.text(
        66.4,
        189.2,
        f"Spearman $\\rho$ = {rho_v:.2f}; $\\beta$ = +0.37, P = 0.0043",
        fontsize=6.25,
        color=DIM,
        ha="left",
        va="top",
        zorder=20,
    )

    v2r_ticks = [3, 10, 30, 100, 200]
    ax_g.set_xticks([np.log1p(v) for v in v2r_ticks])
    ax_g.set_xticklabels([str(v) for v in v2r_ticks], fontsize=6.45)
    ax_g.set_yticks(y_ticks_pos)
    ax_g.set_yticklabels([str(v) for v in y_ticks_raw], fontsize=6.45)
    ax_g.set_xlim(np.log1p(2.4), np.log1p(240))
    ax_g.set_ylim(-0.22, 5.95)
    ax_g.set_xlabel("Intact V2R genes", fontsize=6.8, labelpad=2.0)
    ax_g.set_ylabel("Primary folds", fontsize=6.8, labelpad=2.0)

    # Compact legend shared in footer beneath f & g (clear of Panel h footer)
    dot(canvas, 3.2, 234.8, BLUE, s=11, m="o", ec=WHITE, lw=0.35)
    tx(canvas, 5.2, 234.8, "Teleosts (n = 84)", sz=6.35, c=DIM)
    dot(canvas, 30.8, 234.8, RUST, s=14, m="D", ec=WHITE, lw=0.35)
    tx(canvas, 32.8, 234.8, "Sharks (n = 6)", sz=6.35, c=DIM)
    ln(canvas, 56.0, 234.8, 60.8, 234.8, BLUE, lw=1.35)
    tx(canvas, 62.2, 234.8, "Teleost PGLS fit", sz=6.35, c=DIM)
    ln(canvas, 86.2, 234.8, 91.0, 234.8, RUST, lw=1.25, ls="--")
    tx(canvas, 92.4, 234.8, "Extrapolated", sz=6.35, c=RUST)

    return {
        "panel_fg_n_teleosts": int(len(tele)),
        "panel_fg_n_sharks": int(len(sh_or)),
        "panel_f_beta_or": round(b_or, 3),
        "panel_g_beta_v2r": round(b_v, 3),
    }


# Panel h: Predicted folds across all 6 sharks (direct echo of original Fig 4f)
def draw_panel_h(canvas: plt.Axes, shark_preds: pd.DataFrame) -> dict:
    compact_head(
        canvas,
        122.0,
        181.8,
        "h",
        "Predicted folds in all six sharks",
        "Models trained on 84 teleosts · 90% intervals",
    )

    sub_or = shark_preds[
        (shark_preds["regime"] == "shark_transfer_from_busco85_intree_n84")
        & (shark_preds["model"] == "Tree+OR")
    ].set_index("species")
    sub_v2r = shark_preds[
        (shark_preds["regime"] == "shark_transfer_from_busco85_intree_n84")
        & (shark_preds["model"] == "Tree+V2R")
    ].set_index("species")

    sp_order = sub_or.sort_values("obs_lamellae", ascending=True).index.tolist()
    short_names = {
        "Scyliorhinus_canicula": "S. canicula",
        "Hemiscyllium_ocellatum": "H. ocellatum",
        "Chiloscyllium_plagiosum": "C. plagiosum",
        "Carcharodon_carcharias": "C. carcharias",
        "Chiloscyllium_punctatum": "C. punctatum",
        "Stegostoma_fasciatum": "S. fasciatum",
    }

    # Inline legend
    ly = 191.5
    dot(canvas, 123.5, ly, RUST, s=16, m="D", ec=WHITE, lw=0.4)
    tx(canvas, 125.6, ly, "Reported", sz=6.35, c=DIM)
    dot(canvas, 140.5, ly, WHITE, s=14, m="s", ec=BLUE, lw=0.85)
    tx(canvas, 142.6, ly, "Tree+OR", sz=6.35, c=DIM)
    dot(canvas, 158.2, ly, TEAL, s=17, m="^", ec=WHITE, lw=0.4)
    tx(canvas, 160.3, ly, "Tree+V2R", sz=6.35, c=DIM)

    x0, x1 = 140.8, 176.8
    max_tick = 1800.0

    def xh(v: float) -> float:
        return x0 + (x1 - x0) * np.log1p(max(0.0, v)) / np.log1p(max_tick)

    ticks = [0, 5, 20, 80, 300, 1500]
    y_top, y_bot = 194.2, 222.0
    for tv in ticks:
        xx = xh(tv)
        ln(canvas, xx, y_top, xx, y_bot, GRID, lw=0.45, z=2)
        tx(canvas, xx, 224.6, str(tv), sz=6.3, c=DIM, ha="center")

    for i, sp in enumerate(sp_order):
        y = 196.4 + i * 4.55
        is_focal = sp == "Hemiscyllium_ocellatum"
        if is_focal:
            rect(canvas, 122.0, y - 2.15, 56.2, 4.30, PEACH, z=0)

        tx(canvas, 122.4, y, short_names[sp], sz=6.5, c=INK, italic=True, bold=is_focal)

        r_or = sub_or.loc[sp]
        r_v2r = sub_v2r.loc[sp]

        # Slight vertical offset for the two model intervals so both 90% PIs remain crisp
        y_v = y - 0.72
        y_o = y + 0.72
        ln(canvas, xh(float(r_v2r["pred_lo90_lamellae"])), y_v, xh(float(r_v2r["pred_hi90_lamellae"])), y_v, "#85BDB6", lw=1.0, z=4)
        ln(canvas, xh(float(r_or["pred_lo90_lamellae"])), y_o, xh(float(r_or["pred_hi90_lamellae"])), y_o, "#9CB8CB", lw=0.9, z=4)

        # Markers
        dot(canvas, xh(float(r_or["pred_lamellae"])), y_o, WHITE, s=15, m="s", ec=BLUE, lw=0.85, z=7)
        dot(canvas, xh(float(r_v2r["pred_lamellae"])), y_v, TEAL, s=19, m="^", ec=WHITE, lw=0.45, z=8)
        dot(canvas, xh(float(r_or["obs_lamellae"])), y, RUST, s=21, m="D", ec=WHITE, lw=0.5, z=10)

    tx(canvas, 0.5 * (x0 + x1), 229.6, "Primary folds per rosette", sz=6.8, c=INK, ha="center")
    tx(canvas, 122.4, 234.8, "Med. pred: OR 5.2 · V2R 30.1 · Obs. 77.5", sz=6.35, c=DIM)

    return {
        "panel_h_median_or_pred": round(float(sub_or["pred_lamellae"].median()), 1),
        "panel_h_median_v2r_pred": round(float(sub_v2r["pred_lamellae"].median()), 1),
        "panel_h_median_obs": round(float(sub_or["obs_lamellae"].median()), 1),
    }


def main() -> None:
    init_style(hashsalt="fig3")
    tb = RESULTS_DIR / "aquatic"
    vp = pd.read_csv(ROOT / "data" / "inputs" / "vertebrate_panel.csv")
    scan = pd.read_csv(tb / "vertebrate_clade_scan_ml_lambda.csv")
    ch_df = pd.read_csv(DATA_DIR / "curated" / "chondrichthyes_anatomy_curated.csv")
    pairs_df = pd.read_csv(tb / "high_busco_fish_pairs.csv")
    shark_preds = pd.read_csv(tb / "shark_species_predictions.csv")

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    # Subtle row dividers matching original Fig 4 rhythm
    for y_div in (62.8, 131.8, 179.0):
        hrule(canvas, y_div, x0=2.0, x1=178.0, color=GRID, lw=0.72)

    checks = {}
    checks.update(draw_panel_a(canvas, vp))
    checks.update(draw_panel_b(canvas, scan))
    checks.update(draw_panel_c(canvas, ch_df))
    draw_panel_d(fig, canvas)
    checks.update(draw_panel_e(canvas, pairs_df))
    checks.update(draw_panel_f_g(fig, canvas, vp, shark_preds))
    checks.update(draw_panel_h(canvas, shark_preds))

    audit_and_save(fig, "Fig3", checks=checks, min_pt=6.2, strict=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
