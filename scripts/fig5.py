"""Figure 5: Three-state mammalian AOB architecture, V2R zonation separation, Pagel correlated-evolution tests, and 501-mammal atlas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from PIL import Image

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
    PROB_CMAP,
    PURPLE,
    RUST,
    STRIPE,
    TEAL,
    RESULTS_DIR,
    DATA_DIR,
    ASSETS_DIR,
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

# Harmonized 3-state palette with clean grayscale luminance separation:
# Bipartite (teal), Absent (rust), Uniform (blue)
BIP_COL = "#006359"
UNI_COL = "#5597C0"
ABS_COL = RUST
STATE_COL = {"absent": ABS_COL, "uniform": UNI_COL, "bipartite": BIP_COL}


def pack_offsets(xs: np.ndarray, dx_thresh: float, step: float, max_abs: float) -> np.ndarray:
    """Deterministic symmetric vertical micro-packing for tied horizontal points."""
    n = len(xs)
    ys = np.zeros(n, dtype=float)
    order = np.argsort(xs, kind="mergesort")
    placed: list[tuple[float, float]] = []
    for idx in order:
        x = float(xs[idx])
        cands = [0.0]
        for k in range(1, 14):
            cands.extend([k * step, -k * step])
        chosen = 0.0
        for cy in cands:
            if abs(cy) > max_abs + 1e-9:
                continue
            ok = True
            for px, py in placed:
                if abs(x - px) < dx_thresh and abs(cy - py) < step * 0.92:
                    ok = False
                    break
            if ok:
                chosen = cy
                break
        ys[idx] = chosen
        placed.append((x, chosen))
    return ys


def draw_registered_bulb(ax, img_path: Path) -> None:
    """Render 400 x 250 white-background bulb illustration at identical scale."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    ax.imshow(im, extent=(0.0, float(w), float(h), 0.0), interpolation="lanczos", aspect="equal")
    ax.set_xlim(4.0, 396.0)
    ax.set_ylim(252.0, 2.0)
    ax.set_axis_off()


def main() -> None:
    init_style(hashsalt="fig5")

    # Load AOB outputs
    ts_pareto = pd.read_csv(AOB_DIR / "threestate_aob_pareto.csv")
    ts_preds = pd.read_csv(AOB_DIR / "threestate_aob_predictions.csv")
    pagel = pd.read_csv(AOB_DIR / "pagel_correlated_evolution.csv").set_index("test_id")
    atlas = pd.read_csv(AOB_DIR / "mammal_501_aob_atlas.csv")
    rep = json.loads((AOB_DIR / "report.json").read_text())

    p56 = ts_preds[ts_preds["subset"] == "ThreeState_Primary"].copy()
    p57 = ts_preds[ts_preds["subset"] == "ThreeState_MOB_With_Elephant"].copy()
    z23 = ts_preds[ts_preds["subset"] == "Zonation_Primary_n23"].copy()
    par56 = ts_pareto[ts_pareto["subset"] == "ThreeState_Primary"].set_index("model_id")
    par23 = ts_pareto[ts_pareto["subset"] == "Zonation_Primary_n23"].set_index("model_id")
    uv = atlas[atlas["observation_status"] == "unverified_forecast"].copy()

    assert len(p56) == 56
    assert p56["aob_state"].value_counts().to_dict() == {"absent": 33, "uniform": 14, "bipartite": 9}
    assert p56["order_ncbi"].nunique() == 11
    assert len(z23) == 23 and (z23["busco_quality"] >= 0.915).all()
    assert abs(float(par23.loc["Z_V2R_Only", "accuracy"]) - 1.0) < 1e-9
    assert abs(float(par56.loc["M3_Rule_2Axis_Modular_Pathway", "accuracy"]) - 55.0 / 56.0) < 1e-4
    assert len(atlas) == 501 and len(uv) == 387
    assert uv["pred_3state_rule_pathway"].value_counts().to_dict() == {
        "uniform": 221,
        "absent": 83,
        "bipartite": 83,
    }

    r2 = rep["phylogenetic_decoupling_tests"]["zonation_n23_phylo_tests"]["explicit_v2r_zonation_rule"]
    v2r_thr = float(r2["v2r_threshold_neutral"])
    assert abs(v2r_thr - 4.16) < 0.05

    # 2. Canvas setup (180 x 238 mm)
    W, H = 180.0, 238.0
    fig, canvas = new_figure(w_mm=W, h_mm=H, dpi=300)

    # Row dividers
    hrule(canvas, 57.0)
    hrule(canvas, 124.0)
    hrule(canvas, 181.0)

    halo = [pe.withStroke(linewidth=2.2, foreground=WHITE)]
    halo_dark = [pe.withStroke(linewidth=1.4, foreground=INK)]

    # PANEL a (y = 2.5..54.5 mm): Three discrete AOB architectures
    panel_head(
        canvas,
        2.0,
        2.5,
        "a",
        "Three states of the mammalian accessory olfactory bulb",
        "Sagittal bulb anatomy and receptor gene states across 56 mammals",
    )

    # Three-column diagram with top accent lines
    col_specs = [
        (
            3.0,
            "aob_absent.png",
            "Absent AOB (n = 33)",
            "V1R loss or TRPC2 pseudogene",
            "No accessory olfactory bulb",
            ABS_COL,
            "absent",
        ),
        (
            62.75,
            "aob_uniform.png",
            "Uniform AOB (n = 14)",
            "V1R + TRPC2 intact · 0\u20133 V2Rs",
            "Single anterior G\u03b1i2 zone",
            BLUE,
            "uniform",
        ),
        (
            122.5,
            "aob_bipartite.png",
            "Bipartite AOB (n = 9)",
            "V1R + TRPC2 intact · \u22656 V2Rs",
            "Anterior G\u03b1i2 + posterior G\u03b1o zones",
            TEAL,
            "bipartite",
        ),
    ]
    col_w = 54.5

    # Subtle vertical hairlines separating the three open columns
    canvas.plot([60.12, 60.12], [12.5, 54.2], color=GRID, lw=0.55, zorder=2)
    canvas.plot([119.88, 119.88], [12.5, 54.2], color=GRID, lw=0.55, zorder=2)

    for cx0, fname, title_txt, rule_txt, sub_txt, col, kind in col_specs:
        mid_x = cx0 + col_w / 2.0
        # thin top accent bar
        canvas.plot([cx0 + 1.5, cx0 + col_w - 1.5], [12.8, 12.8], color=col, lw=1.6, solid_capstyle="butt", zorder=3)

        # Registered white-background illustration
        art_w, art_h = 37.6, 23.5
        art_x = mid_x - art_w / 2.0
        art_y = 14.3
        ax_art = mm_ax(fig, art_x, art_y, art_w, art_h, w_total_mm=W, h_total_mm=H, zorder=4)
        draw_registered_bulb(ax_art, ASSETS_DIR / fname)

        # anatomical callouts directly registered onto the sagittal bulb
        ax_art.text(134.0, 134.0, "MOB", fontsize=6.9, fontweight="bold", color=DIM, ha="center", va="center", path_effects=halo)
        if kind == "absent":
            ax_art.text(
                274.0, 62.0, "AOB\nlost", fontsize=6.9, fontweight="bold", color=ABS_COL,
                ha="center", va="center", linespacing=1.05, path_effects=halo,
            )
        elif kind == "uniform":
            ax_art.text(
                272.0, 61.0, "G\u03b1i2", fontsize=7.2, fontweight="bold", color=WHITE,
                ha="center", va="center", path_effects=halo_dark,
            )
        else:
            ax_art.text(
                244.0, 50.0, "G\u03b1i2", fontsize=6.7, fontweight="bold", color=WHITE,
                ha="center", va="center", path_effects=halo_dark,
            )
            ax_art.text(
                298.0, 80.0, "G\u03b1o", fontsize=6.7, fontweight="bold", color=WHITE,
                ha="center", va="center", path_effects=halo_dark,
            )

        # Title, subtle pale tint rule bar, and 1-line anatomical summary
        canvas.text(mid_x, 39.6, title_txt, fontsize=8.0, fontweight="bold", color=col, ha="center", va="top", zorder=10)
        canvas.add_patch(
            Rectangle((cx0 + 2.0, 44.3), col_w - 4.0, 4.4, facecolor=tint(col, 0.085), edgecolor="none", zorder=2)
        )
        canvas.text(mid_x, 46.5, rule_txt, fontsize=6.8, fontweight="bold", color=INK, ha="center", va="center", zorder=10)
        canvas.text(mid_x, 50.4, sub_txt, fontsize=6.55, color=DIM, ha="center", va="top", zorder=10)

    # PANEL b (x = 2..99, y = 60..121 mm): Plain-axis V1R vs V2R scatter
    panel_head(
        canvas,
        2.0,
        60.0,
        "b",
        "V1R and V2R gene counts separate all three architectures",
        "56 mammals across 11 orders; shape shows TRPC2 gene status",
    )

    ax_b = mm_ax(fig, 13.8, 70.8, 83.2, 38.2, w_total_mm=W, h_total_mm=H)
    x_thr = float(np.log1p(5.0))
    y_thr = float(np.log1p(v2r_thr))
    x_lo, x_hi = -0.48, float(np.log1p(460.0))
    y_lo, y_hi = -0.52, float(np.log1p(195.0))

    # Light zone shading
    ax_b.add_patch(Rectangle((x_lo, y_lo), x_thr - x_lo, y_hi - y_lo, facecolor=tint(ABS_COL, 0.05), edgecolor="none", zorder=0))
    ax_b.add_patch(Rectangle((x_thr, y_lo), x_hi - x_thr, y_thr - y_lo, facecolor=tint(UNI_COL, 0.055), edgecolor="none", zorder=0))
    ax_b.add_patch(Rectangle((x_thr, y_thr), x_hi - x_thr, y_hi - y_thr, facecolor=tint(BIP_COL, 0.06), edgecolor="none", zorder=0))

    # Soft dashed guide lines at V1R = 5 and V2R = 4.2
    ax_b.plot([x_thr, x_thr], [y_lo, y_hi], color=DIM, lw=0.85, ls="--", alpha=0.80, zorder=2)
    ax_b.plot([x_thr, x_hi], [y_thr, y_thr], color=DIM, lw=0.85, ls="--", alpha=0.80, zorder=2)

    # Zone labels in open corners
    ax_b.text(x_lo + 0.14, y_hi - 0.14, "Absent", fontsize=7.2, fontweight="bold", color=ABS_COL, ha="left", va="top", zorder=3)
    ax_b.text(x_hi - 0.14, y_lo + 0.14, "Uniform", fontsize=7.2, fontweight="bold", color=BLUE, ha="right", va="bottom", zorder=3)
    ax_b.text(x_thr + 0.14, y_hi - 0.14, "Bipartite", fontsize=7.2, fontweight="bold", color=TEAL, ha="left", va="top", zorder=3)
    ax_b.text(x_thr - 0.10, y_hi - 0.14, "V1R = 5", fontsize=6.5, color=DIM, ha="right", va="top", zorder=3)
    ax_b.text(x_hi - 0.14, y_thr + 0.12, "V2R = 4.2", fontsize=6.5, color=DIM, ha="right", va="bottom", zorder=3)

    # Prepare coordinates with gentle deterministic micro-packing ONLY for V2R == 0 ties
    p56["x_plot"] = np.log1p(p56["V1R"].to_numpy(dtype=float))
    p56["y_plot"] = np.log1p(p56["V2R"].to_numpy(dtype=float))

    # Tidy micro-grid for V1R == 0, V2R == 0 (9 species) so all dots stay and distinct at x ≈ 0
    m_00 = (p56["V1R"] == 0) & (p56["V2R"] == 0)
    idx_00 = p56.index[m_00].to_numpy()
    for k_i, ridx in enumerate(idx_00):
        col_i = k_i % 3
        row_i = k_i // 3
        p56.loc[ridx, "x_plot"] = (col_i - 1) * 0.12
        p56.loc[ridx, "y_plot"] = (row_i - 1) * 0.19

    # Tidy micro-pack for V1R == 1, V2R == 0 (7 species)
    m_10 = (p56["V1R"] == 1) & (p56["V2R"] == 0)
    idx_10 = p56.index[m_10].to_numpy()
    for k_i, ridx in enumerate(idx_10):
        col_i = k_i % 2
        row_i = k_i // 2
        p56.loc[ridx, "x_plot"] = float(np.log1p(1.0)) + (col_i - 0.5) * 0.11
        p56.loc[ridx, "y_plot"] = (row_i - 1.5) * 0.18

    # Vertical micro-packing for remaining V2R == 0 species (V1R >= 2) preserving exact x = log1p(V1R)
    m_rest0 = (p56["V1R"] >= 2) & (p56["V2R"] == 0)
    idx_r0 = p56.index[m_rest0].to_numpy()
    y_pack = pack_offsets(p56.loc[idx_r0, "x_plot"].to_numpy(), dx_thresh=0.14, step=0.19, max_abs=0.34)
    p56.loc[idx_r0, "y_plot"] = y_pack

    # Pin key landmarks cleanly at their exact y = 0 (or distinct slot) so leaders point straight
    p56.loc[p56["species"] == "Trichechus_manatus_latirostris", "y_plot"] = 0.08
    p56.loc[p56["species"] == "Dugong_dugon", "y_plot"] = 0.0

    landmarks = {
        "Trichechus_manatus_latirostris",
        "Dugong_dugon",
        "Equus_caballus",
        "Echinops_telfairi",
    }
    shape_map = {"intact": "o", "pseudogene": "s", "unverified": "^"}

    for _, r in p56.iterrows():
        sp = str(r["species"])
        is_lm = sp in landmarks
        col = STATE_COL[str(r["aob_state"])]
        mk = shape_map[str(r["trpc2_status"])]
        ax_b.scatter(
            float(r["x_plot"]),
            float(r["y_plot"]),
            s=34 if is_lm else 20,
            marker=mk,
            facecolors=col,
            edgecolors=INK if is_lm else WHITE,
            linewidths=0.85 if is_lm else 0.45,
            zorder=8 if is_lm else 5,
            alpha=1.0 if is_lm else 0.90,
        )

    # Loxodonta africana paradox diamond
    ele = p57[p57["species"] == "Loxodonta_africana"].iloc[0]
    ele_x = float(np.log1p(float(ele["V1R"])))
    ele_y = float(np.log1p(float(ele["V2R"])))
    ax_b.scatter(ele_x, ele_y, s=38, marker="D", facecolors=GOLD, edgecolors=INK, linewidths=0.85, zorder=9)

    # Clean direct labels for the 5 landmarks
    def callout_b(px: float, py: float, tx: float, ty: float, text: str, col: str, ha: str = "left", va: str = "center") -> None:
        ax_b.annotate(
            text,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.55,
            fontweight="bold",
            color=col,
            ha=ha,
            va=va,
            linespacing=1.08,
            path_effects=halo,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1.2, shrinkB=3.0),
            zorder=10,
        )

    tri = p56[p56["species"] == "Trichechus_manatus_latirostris"].iloc[0]
    dug = p56[p56["species"] == "Dugong_dugon"].iloc[0]
    eq = p56[p56["species"] == "Equus_caballus"].iloc[0]
    ech = p56[p56["species"] == "Echinops_telfairi"].iloc[0]

    callout_b(
        float(tri["x_plot"]), float(tri["y_plot"]),
        -0.32, 2.48,
        r"$\mathit{T.\ manatus}$" + "\n(8 V1R, TRPC2\u2212)",
        ABS_COL, ha="left",
    )
    callout_b(
        float(dug["x_plot"]), float(dug["y_plot"]),
        2.54, 0.94,
        r"$\mathit{D.\ dugon}$" + "\n(blind*)",
        ABS_COL, ha="left",
    )
    callout_b(
        float(ech["x_plot"]), float(ech["y_plot"]),
        2.06, 3.60,
        r"$\mathit{E.\ telfairi}$" + "\n(6 V2R)",
        TEAL, ha="left",
    )
    callout_b(
        float(eq["x_plot"]), float(eq["y_plot"]),
        4.32, 1.24,
        r"$\mathit{E.\ caballus}$" + " (3 V2R)",
        BLUE, ha="left",
    )
    callout_b(
        ele_x, ele_y,
        4.15, 0.50,
        r"$\mathit{L.\ africana}$" + "\n(VNO+/AOB\u2212)",
        "#8F5C00", ha="left",
    )

    x_ticks_raw = [0, 1, 3, 10, 30, 100, 300]
    y_ticks_raw = [0, 1, 3, 6, 15, 40, 140]
    ax_b.set_xlim(x_lo, x_hi)
    ax_b.set_ylim(y_lo, y_hi)
    ax_b.set_xticks([float(np.log1p(v)) for v in x_ticks_raw])
    ax_b.set_xticklabels([str(v) for v in x_ticks_raw], fontsize=6.8)
    ax_b.set_yticks([float(np.log1p(v)) for v in y_ticks_raw])
    ax_b.set_yticklabels([str(v) for v in y_ticks_raw], fontsize=6.8)
    style_ax(ax_b)
    ax_b.set_xlabel("Intact V1R genes (log scale)", fontsize=7.2, labelpad=2.0)
    ax_b.set_ylabel("Intact V2R genes (log scale)", fontsize=7.2, labelpad=2.0)

    # Compact TRPC2 marker legend cleanly below Panel b x-axis
    leg_b = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=DIM, markeredgecolor=WHITE, markersize=4.8, label="TRPC2 intact"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=DIM, markeredgecolor=WHITE, markersize=4.6, label="Pseudogene"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=DIM, markeredgecolor=WHITE, markersize=5.0, label="Unverified"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=GOLD, markeredgecolor=INK, markersize=4.6, label="Discordant"),
    ]
    ax_b.legend(
        handles=leg_b,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.205),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.22,
        columnspacing=0.65,
        borderpad=0.0,
    )

    # PANEL c (x = 104..178, y = 60..121 mm): Pure V2R zonation dot-strip
    panel_head(
        canvas,
        104.0,
        60.0,
        "c",
        "V2R count splits Uniform from Bipartite",
        "23 AOB-positive species across 9 orders (BUSCO \u2265 91.5%)",
    )

    ax_c = mm_ax(fig, 122.5, 73.8, 54.0, 35.2, w_total_mm=W, h_total_mm=H)
    z_bip = z23[z23["aob_state"] == "bipartite"].copy()
    z_uni = z23[z23["aob_state"] == "uniform"].copy()
    xb = np.log1p(z_bip["V2R"].to_numpy(dtype=float))
    xu = np.log1p(z_uni["V2R"].to_numpy(dtype=float))

    # Zero-overlap peach gap band between V2R = 3 and V2R = 6
    ax_c.axvspan(float(np.log1p(3.0)), float(np.log1p(6.0)), facecolor=PEACH, edgecolor="none", zorder=0.5)
    ax_c.axvline(y_thr, color=ABS_COL, lw=1.0, ls="--", zorder=3)

    # Soft rounded range capsules for the two rows
    ax_c.add_patch(
        FancyBboxPatch(
            (xb.min() - 0.09, 0.72), xb.max() - xb.min() + 0.18, 0.56,
            boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=tint(BIP_COL, 0.13), edgecolor=tint(BIP_COL, 0.42), lw=0.6, zorder=1.5,
        )
    )
    ax_c.add_patch(
        FancyBboxPatch(
            (xu.min() - 0.11, -0.28), xu.max() - xu.min() + 0.22, 0.56,
            boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=tint(UNI_COL, 0.14), edgecolor=tint(UNI_COL, 0.44), lw=0.6, zorder=1.5,
        )
    )

    # Deterministic beeswarm packing inside each row
    yb_off = pack_offsets(xb, dx_thresh=0.16, step=0.13, max_abs=0.22)
    # For Uniform, 13 of 14 species sit at V2R == 0: lay them out cleanly in a tight 2-column cluster at x ≈ 0
    yu_x = xu.copy()
    yu_off = np.zeros_like(xu)
    zero_u = np.where(z_uni["V2R"].to_numpy() == 0)[0]
    for k_i, zi in enumerate(zero_u):
        col_i = k_i % 3
        row_i = k_i // 3
        yu_x[zi] = (col_i - 1) * 0.09
        yu_off[zi] = (row_i - 2.0) * 0.10

    for (_, r), px, dy in zip(z_bip.iterrows(), xb, yb_off):
        is_ech = r["species"] == "Echinops_telfairi"
        ax_c.scatter(
            px, 1.0 + dy,
            s=36 if is_ech else 22, color=BIP_COL,
            edgecolors=INK if is_ech else WHITE, linewidths=0.85 if is_ech else 0.45,
            zorder=7 if is_ech else 5,
        )
    for (_, r), px, dy in zip(z_uni.iterrows(), yu_x, yu_off):
        is_eq = r["species"] == "Equus_caballus"
        ax_c.scatter(
            px, 0.0 + dy,
            s=36 if is_eq else 22, color=UNI_COL,
            edgecolors=INK if is_eq else WHITE, linewidths=0.85 if is_eq else 0.45,
            zorder=7 if is_eq else 5,
        )

    # landmark & threshold labels
    ax_c.text(y_thr - 0.10, 1.54, "4.2 V2Rs", fontsize=6.6, fontweight="bold", color=ABS_COL, ha="right", va="center")
    ax_c.text(float(np.log1p(22.0)), 1.54, "6\u2013142 V2Rs", fontsize=6.55, fontweight="bold", color=TEAL, ha="center", va="center")
    ax_c.text(float(np.log1p(0.6)), -0.46, "0\u20133 V2Rs", fontsize=6.55, fontweight="bold", color=BLUE, ha="center", va="center")

    ax_c.annotate(
        r"$\mathit{E.\ telfairi}$ (6)",
        xy=(float(np.log1p(6.0)), 0.96),
        xytext=(float(np.log1p(12.0)), 0.44),
        fontsize=6.6, fontweight="bold", color=TEAL, ha="left", va="center",
        path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.65, shrinkA=1.2, shrinkB=3.0),
        zorder=8,
    )
    ax_c.annotate(
        r"$\mathit{E.\ caballus}$ (3)",
        xy=(float(np.log1p(3.0)), 0.0),
        xytext=(float(np.log1p(12.0)), 0.0),
        fontsize=6.6, fontweight="bold", color=BLUE, ha="left", va="center",
        path_effects=halo,
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.65, shrinkA=1.2, shrinkB=3.0),
        zorder=8,
    )

    c_ticks = [0, 1, 3, 6, 15, 40, 140]
    ax_c.set_xlim(-0.32, float(np.log1p(175.0)))
    ax_c.set_ylim(-0.66, 1.72)
    ax_c.set_xticks([float(np.log1p(v)) for v in c_ticks])
    ax_c.set_xticklabels([str(v) for v in c_ticks], fontsize=6.8)
    ax_c.set_yticks([0.0, 1.0])
    ax_c.set_yticklabels(["Uniform\n(n = 14)", "Bipartite\n(n = 9)"], fontsize=7.0, fontweight="bold")
    ax_c.get_yticklabels()[0].set_color(BLUE)
    ax_c.get_yticklabels()[1].set_color(TEAL)
    style_ax(ax_c, grid_axis="x")
    ax_c.set_xlabel("Intact V2R genes (log scale)", fontsize=7.2, labelpad=2.0)

    panel_note(canvas, 104.5, 117.8, "23/23 (100%) classified correctly by V2R alone.", color=TEAL, bold=True, fontsize=6.65)

    # PANEL d (x = 2..64, y = 127..179 mm): Held-out 3x3 confusion matrix
    panel_head(
        canvas,
        2.0,
        127.0,
        "d",
        "Held-out classification accuracy",
        "55/56 = 98.2% across 11 held-out orders",
    )

    cm_row = par56.loc["M3_Rule_2Axis_Modular_Pathway"]
    cm = np.array(
        [
            [int(cm_row["cm_absent_pred_absent"]), int(cm_row["cm_absent_pred_uniform"]), int(cm_row["cm_absent_pred_bipartite"])],
            [int(cm_row["cm_uniform_pred_absent"]), int(cm_row["cm_uniform_pred_uniform"]), int(cm_row["cm_uniform_pred_bipartite"])],
            [int(cm_row["cm_bipartite_pred_absent"]), int(cm_row["cm_bipartite_pred_uniform"]), int(cm_row["cm_bipartite_pred_bipartite"])],
        ]
    )
    assert cm.tolist() == [[32, 1, 0], [0, 14, 0], [0, 0, 9]]

    # 3x3 confusion matrix drawn in mm coordinates
    m_x0, m_y0 = 21.5, 143.8
    cw, ch = 13.6, 8.2
    labels_cm = ["Absent", "Uniform", "Bipartite"]

    canvas.text(m_x0 + 1.5 * cw, 137.4, "Predicted", fontsize=7.0, fontweight="bold", color=DIM, ha="center", va="center", zorder=10)
    canvas.text(5.2, m_y0 + 1.5 * ch, "Observed", fontsize=7.0, fontweight="bold", color=DIM, ha="center", va="center", rotation=90, zorder=10)

    for idx_l, lbl in enumerate(labels_cm):
        canvas.text(m_x0 + (idx_l + 0.5) * cw, m_y0 - 2.2, lbl, fontsize=6.8, color=INK, ha="center", va="center", zorder=10)
        canvas.text(m_x0 - 2.0, m_y0 + (idx_l + 0.5) * ch, lbl, fontsize=6.8, color=INK, ha="right", va="center", zorder=10)

    for ri in range(3):
        rsum = float(cm[ri].sum())
        for cj in range(3):
            val = int(cm[ri, cj])
            frac = val / max(rsum, 1.0)
            if ri == cj:
                fc = PROB_CMAP(0.86 if ri == 0 else 0.96)
                tc = WHITE
            elif val > 0:
                fc = PEACH
                tc = ABS_COL
            else:
                fc = STRIPE
                tc = MUTED
            canvas.add_patch(
                Rectangle(
                    (m_x0 + cj * cw, m_y0 + ri * ch), cw, ch,
                    facecolor=fc, edgecolor=WHITE, linewidth=1.2, zorder=4,
                )
            )
            canvas.text(
                m_x0 + (cj + 0.5) * cw,
                m_y0 + (ri + 0.5) * ch,
                str(val),
                fontsize=8.2 if val > 0 else 7.2,
                fontweight="bold" if val > 0 else "normal",
                color=tc,
                ha="center",
                va="center",
                zorder=10,
            )

    panel_note(canvas, 2.5, 171.2, "14/14 Uniform, 9/9 Bipartite; blind exception:", color=DIM, fontsize=6.35)
    canvas.text(
        2.5, 175.0,
        r"$\mathit{Dugong\ dugon}$ (56/56* after in silico check).",
        fontsize=6.35, color=DIM, ha="left", va="top", zorder=20,
    )

    # PANEL e (x = 70..178, y = 127..179 mm): Pagel correlated evolution
    panel_head(
        canvas,
        70.0,
        127.0,
        "e",
        "Two gene families co-evolve with presence and zonation",
        "Phylogenetic correlated-evolution test (Pagel 1994) across mammals",
    )

    ax_e = mm_ax(fig, 102.5, 138.2, 43.0, 33.0, w_total_mm=W, h_total_mm=H)
    pagel_rows = [
        ("TRPC2 (n = 69)", "T1_Pathway_AOB_vs_TRPC2_Primary", PURPLE, r"$\mathit{P} = 1.9{\times}10^{-11}$", True),
        ("V1R \u2265 5 (n = 107)", "T1_Primary_AOB_vs_V1R_ge5", PURPLE, r"$\mathit{P} = 1.2{\times}10^{-8}$", True),
        ("ancV1R (n = 70)", "T1_Pathway_AOB_vs_ancV1R_Primary", "#9676BA", r"$\mathit{P} = 2.5{\times}10^{-8}$", True),
        ("V2R \u2265 4", "T2_Zonation_Bipartite_vs_V2R_ge4", TEAL, r"$\mathit{P} = 0.002$ (MC)", True),
        ("OR count", "T3_Decouple_Zonation_Bipartite_vs_OR_median", "#B7C4CC", r"$\mathit{P} = 0.22$", False),
        ("Total olfactory", "T3_Decouple_Zonation_Bipartite_vs_OLR_median", "#B7C4CC", r"$\mathit{P} = 0.23$", False),
        ("V1R count", "T3_Decouple_Zonation_Bipartite_vs_V1R_median", "#B7C4CC", r"$\mathit{P} = 0.27$", False),
    ]
    ye = np.array([7.6, 6.5, 5.4, 3.1, 2.0, 0.9, -0.2])

    # Subtle row highlight for V2R zonation winner & thin rule dividing the two biological groups
    ax_e.axhspan(2.65, 3.55, facecolor=PALE_TEAL, edgecolor="none", zorder=0)
    ax_e.axhline(4.45, color=GRID, lw=0.75, zorder=1)

    for yi, (lbl, tid, col, ptxt, is_sig) in zip(ye, pagel_rows):
        lrt = float(pagel.loc[tid, "LRT_stat"])
        ax_e.barh(yi, lrt, height=0.62, color=col, edgecolor="none", zorder=3)
        if lrt >= 16.0:
            ax_e.text(lrt - 1.4, yi, f"{lrt:.1f}", fontsize=6.5, fontweight="bold", color=WHITE, ha="right", va="center", zorder=5)
        else:
            ax_e.text(lrt + 1.0, yi, f"{lrt:.1f}", fontsize=6.45, color=DIM, ha="left", va="center", path_effects=halo, zorder=6)
        ax_e.text(
            1.05, yi, ptxt,
            transform=ax_e.get_yaxis_transform(),
            fontsize=6.6,
            fontweight="bold" if is_sig else "normal",
            color=TEAL if tid == "T2_Zonation_Bipartite_vs_V2R_ge4" else (INK if is_sig else DIM),
            ha="left", va="center", clip_on=False,
        )

    # Dashed P = 0.05 chi2_4 = 9.49 significance guide, cleanly labeled in open top space
    ax_e.axvline(9.49, color=ABS_COL, lw=0.85, ls="--", zorder=2)
    ax_e.text(10.8, 8.45, r"$\mathit{P} = 0.05$", fontsize=6.45, color=ABS_COL, ha="left", va="center", path_effects=halo, zorder=6)

    # Clean group headers right-aligned inside open upper-right areas
    ax_e.text(60.5, 8.45, "AOB presence", fontsize=6.7, fontweight="bold", color=PURPLE, ha="right", va="center")
    ax_e.text(60.5, 3.96, "Bipartite zonation (n = 23)", fontsize=6.7, fontweight="bold", color=TEAL, ha="right", va="center")

    ax_e.set_xlim(0.0, 62.0)
    ax_e.set_ylim(-0.85, 8.95)
    ax_e.set_xticks([0, 20, 40, 60])
    ax_e.set_xticklabels(["0", "20", "40", "60"], fontsize=6.8)
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([r[0] for r in pagel_rows], fontsize=6.8)
    for tl, (_, tid, _, _, is_sig) in zip(ax_e.get_yticklabels(), pagel_rows):
        if tid == "T2_Zonation_Bipartite_vs_V2R_ge4":
            tl.set_color(TEAL)
            tl.set_fontweight("bold")
        elif is_sig:
            tl.set_color(INK)
            tl.set_fontweight("bold")
        else:
            tl.set_color(DIM)
    style_ax(ax_e, grid_axis="x")
    ax_e.set_xlabel("Correlated-evolution statistic (Pagel LRT)", fontsize=7.0, labelpad=2.0)

    # PANEL f (x = 2..99, y = 184..236 mm): 501-mammal superorder atlas
    panel_head(
        canvas,
        2.0,
        184.0,
        "f",
        "Predicted bulb states across 501 mammals",
        "114 verified (solid) + 387 forecasts (light tint); 24 orders",
    )

    clade_map = {
        "Monotremata": "Monotremata & Marsupialia",
        "Didelphimorphia": "Monotremata & Marsupialia",
        "Dasyuromorphia": "Monotremata & Marsupialia",
        "Diprotodontia": "Monotremata & Marsupialia",
        "Microbiotheria": "Monotremata & Marsupialia",
        "Rodentia": "Glires (rodents, rabbits)",
        "Lagomorpha": "Glires (rodents, rabbits)",
        "Afrosoricida": "Afrotheria & Xenarthra",
        "Macroscelidea": "Afrotheria & Xenarthra",
        "Tubulidentata": "Afrotheria & Xenarthra",
        "Hyracoidea": "Afrotheria & Xenarthra",
        "Proboscidea": "Afrotheria & Xenarthra",
        "Sirenia": "Afrotheria & Xenarthra",
        "Cingulata": "Afrotheria & Xenarthra",
        "Pilosa": "Afrotheria & Xenarthra",
        "Primates": "Primates & Euarchonta",
        "Scandentia": "Primates & Euarchonta",
        "Dermoptera": "Primates & Euarchonta",
        "Artiodactyla": "Artiodactyla",
        "Carnivora": "Carnivora",
        "Chiroptera": "Chiroptera",
        "Perissodactyla": "Other Laurasiatheria",
        "Eulipotyphla": "Other Laurasiatheria",
        "Pholidota": "Other Laurasiatheria",
    }
    clade_order = [
        "Monotremata & Marsupialia",
        "Glires (rodents, rabbits)",
        "Afrotheria & Xenarthra",
        "Primates & Euarchonta",
        "Artiodactyla",
        "Carnivora",
        "Chiroptera",
        "Other Laurasiatheria",
    ]
    atlas["clade"] = atlas["order_ncbi"].map(clade_map)
    assert atlas["clade"].notna().all()

    ax_f = mm_ax(fig, 40.5, 194.8, 50.0, 29.8, w_total_mm=W, h_total_mm=H)
    yf = np.arange(len(clade_order))[::-1].astype(float)

    for yi, cl in zip(yf, clade_order):
        g = atlas[atlas["clade"] == cl]
        tot = float(len(g))
        obs = g[g["observation_status"] != "unverified_forecast"]
        fcs = g[g["observation_status"] == "unverified_forecast"]
        obs_eff = obs["observed_aob_state"].where(
            obs["observed_aob_state"].isin(["absent", "uniform", "bipartite"]),
            obs["pred_3state_rule_pathway"],
        )

        # Solid bars for observed species, light tint for forecasts
        segs = [
            (int((obs_eff == "bipartite").sum()), BIP_COL),
            (int((fcs["pred_3state_rule_pathway"] == "bipartite").sum()), tint(BIP_COL, 0.42)),
            (int((obs_eff == "uniform").sum()), UNI_COL),
            (int((fcs["pred_3state_rule_pathway"] == "uniform").sum()), tint(UNI_COL, 0.30)),
            (int((obs_eff == "absent").sum()), ABS_COL),
            (int((fcs["pred_3state_rule_pathway"] == "absent").sum()), tint(ABS_COL, 0.38)),
        ]
        left = 0.0
        for cnt, fc in segs:
            if cnt <= 0:
                continue
            frac = 100.0 * cnt / tot
            ax_f.barh(yi, frac, left=left, height=0.66, color=fc, edgecolor=WHITE, linewidth=0.35, zorder=3)
            left += frac

        # white seam between major state blocks
        n_bip = int((obs_eff == "bipartite").sum()) + int((fcs["pred_3state_rule_pathway"] == "bipartite").sum())
        n_uni = int((obs_eff == "uniform").sum()) + int((fcs["pred_3state_rule_pathway"] == "uniform").sum())
        for bn in (n_bip, n_bip + n_uni):
            if 0 < bn < tot:
                bx = 100.0 * bn / tot
                ax_f.plot([bx, bx], [yi - 0.33, yi + 0.33], color=WHITE, lw=1.0, zorder=4.2)

        ax_f.add_patch(Rectangle((0.0, yi - 0.33), 100.0, 0.66, facecolor="none", edgecolor=MUTED, lw=0.4, zorder=4.5))
        ax_f.text(102.5, yi, f"n={int(tot)}", fontsize=6.55, color=DIM, ha="left", va="center", clip_on=False)

    ax_f.axhline(4.5, color=DIM, lw=0.6, ls=":", zorder=5)
    ax_f.set_xlim(0.0, 100.0)
    ax_f.set_ylim(-0.6, len(clade_order) - 0.4)
    ax_f.set_xticks([0, 25, 50, 75, 100])
    ax_f.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=6.7)
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels(clade_order, fontsize=6.7)
    for idx_y, tl in enumerate(ax_f.get_yticklabels()):
        if idx_y < 3:
            tl.set_color(TEAL)
            tl.set_fontweight("bold")
        else:
            tl.set_color(INK)
    style_ax(ax_f, grid_axis="x")
    ax_f.spines["left"].set_visible(False)
    ax_f.tick_params(axis="y", length=0, pad=3.0)
    ax_f.set_xlabel("Share of sequenced mammals (%)", fontsize=7.0, labelpad=1.8)

    leg_f = [
        Patch(facecolor=BIP_COL, edgecolor="none", label="Bipartite"),
        Patch(facecolor=UNI_COL, edgecolor="none", label="Uniform"),
        Patch(facecolor=ABS_COL, edgecolor="none", label="Absent"),
        Patch(facecolor=DIM, edgecolor="none", label="Verified"),
        Patch(facecolor=tint(DIM, 0.35), edgecolor=MUTED, lw=0.4, label="Forecast"),
    ]
    ax_f.legend(
        handles=leg_f,
        loc="upper center",
        bbox_to_anchor=(0.24, -0.255),
        ncol=5,
        frameon=False,
        fontsize=6.45,
        handlelength=0.95,
        handletextpad=0.30,
        columnspacing=0.65,
        borderpad=0.0,
    )

    # PANEL g (x = 104..178, y = 184..236 mm): 7 histological priority targets
    panel_head(
        canvas,
        104.0,
        184.0,
        "g",
        "Predictions for seven unexamined mammals",
        "Species without published accessory bulb reports",
    )

    targets = [
        ("Mirounga_angustirostris", "Northern elephant seal", False),
        ("Neomonachus_schauinslandi", "Hawaiian monk seal", False),
        ("Enhydra_lutris_nereis", "Sea otter", False),
        ("Cryptoprocta_ferox", "Fossa", False),
        ("Halichoerus_grypus", "Grey seal", False),
        ("Odobenus_rosmarus_divergens", "Walrus", False),
        ("Sarcophilus_harrisii", "Tasmanian devil", False),
    ]
    atlas_idx = atlas.set_index("species")
    for sp, _, _ in targets:
        assert atlas_idx.loc[sp, "observation_status"] == "unverified_forecast"

    ax_g = mm_ax(fig, 136.0, 195.2, 22.0, 29.4, w_total_mm=W, h_total_mm=H)
    yg = np.arange(len(targets))[::-1].astype(float)

    for yi, (sp, cname, is_focal) in zip(yg, targets):
        r = atlas_idx.loc[sp]
        pa = float(r["p_3state_absent_rule_pathway"])
        pu = float(r["p_3state_uniform_rule_pathway"])
        pb = float(r["p_3state_bipartite_rule_pathway"])
        pred = str(r["pred_3state_rule_pathway"])

        if is_focal:
            ax_g.axhspan(yi - 0.43, yi + 0.43, xmin=-1.48, xmax=1.92, facecolor=PEACH, edgecolor="none", clip_on=False, zorder=0)
        elif int(yi) % 2 == 1:
            ax_g.axhspan(yi - 0.43, yi + 0.43, xmin=-1.48, xmax=1.92, facecolor=STRIPE, edgecolor="none", clip_on=False, zorder=0)

        bh = 0.56
        ax_g.barh(yi, pa, left=0.0, height=bh, color=ABS_COL, edgecolor=WHITE, lw=0.45, zorder=3)
        ax_g.barh(yi, pu, left=pa, height=bh, color=UNI_COL, edgecolor=WHITE, lw=0.45, zorder=3)
        ax_g.barh(yi, pb, left=pa + pu, height=bh, color=BIP_COL, edgecolor=WHITE, lw=0.45, zorder=3)
        ax_g.add_patch(Rectangle((0.0, yi - bh / 2.0), 1.0, bh, facecolor="none", edgecolor=MUTED, lw=0.45, zorder=4))

        top_p = int(round(100.0 * max(pa, pu, pb)))
        tag = {"absent": "Absent", "uniform": "Uniform", "bipartite": "Bipartite"}[pred]
        ax_g.text(
            1.07, yi, f"{top_p}% {tag}",
            transform=ax_g.get_yaxis_transform(),
            fontsize=6.6, fontweight="bold",
            color=TEAL if pred == "bipartite" else (BLUE if pred == "uniform" else ABS_COL),
            ha="left", va="center", clip_on=False,
        )

    ax_g.set_xlim(0.0, 1.0)
    ax_g.set_ylim(-0.55, len(targets) - 0.45)
    ax_g.set_xticks([0.0, 0.5, 1.0])
    ax_g.set_xticklabels(["0", "0.5", "1.0"], fontsize=6.7)
    ax_g.set_yticks(yg)
    ax_g.set_yticklabels([t[1] for t in targets], fontsize=6.8)
    for tl, (_, _, is_focal) in zip(ax_g.get_yticklabels(), targets):
        tl.set_color(INK)
        if is_focal:
            tl.set_fontweight("bold")
    style_ax(ax_g)
    ax_g.spines["left"].set_visible(False)
    ax_g.tick_params(axis="y", length=0, pad=3.0)
    ax_g.set_xlabel("Forecast probability", fontsize=7.0, labelpad=1.8)

    panel_note(canvas, 104.5, 232.6, "Predicted state probabilities from V1R, TRPC2 and V2R.", color=DIM, fontsize=6.45)

    # Check layout at 300 and 600 DPI and export
    audit_and_save(
        fig,
        "Fig5",
        checks={
            "n_threestate": len(p56),
            "n_zonation": len(z23),
            "accuracy_56": float(par56.loc["M3_Rule_2Axis_Modular_Pathway", "accuracy"]),
            "macro_f1": float(par56.loc["M3_Rule_2Axis_Modular_Pathway", "macro_f1"]),
            "n_atlas": len(atlas),
            "n_unverified": len(uv),
            "targets": [t[0] for t in targets],
        },
        min_pt=6.2,
        strict=True,
    )


if __name__ == "__main__":
    main()
