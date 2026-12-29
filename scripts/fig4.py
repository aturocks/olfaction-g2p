"""Figure 4: Mammalian accessory olfactory bulb pathway logic (V1R + TRPC2), held-out accuracy, Brier comparison, matched-OR pairs, and pinniped inversion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as es

W_MM = 180.0
H_MM = 238.0

AOB_DIR = es.RESULTS_DIR / "aob"
DATA_DIR = es.DATA_DIR / "curated"


def load_data() -> dict:
    pareto = pd.read_csv(AOB_DIR / "binary_aob_pareto.csv")
    preds = pd.read_csv(AOB_DIR / "binary_aob_predictions.csv")
    disc = pd.read_csv(AOB_DIR / "discordant_taxa_scores.csv")
    report = json.loads((AOB_DIR / "report.json").read_text())
    dugong_audit = json.loads((AOB_DIR / "dugong_trpc2_audit.json").read_text())

    df_prim = preds[(preds["subset"] == "Primary_InTree") & (preds["cv_scheme"] == "LOOO")].copy()
    assert len(df_prim) == 107, f"Expected 107 primary mammals, got {len(df_prim)}"

    p_prim = pareto[(pareto["subset"] == "Primary_InTree") & (pareto["cv_scheme"] == "LOOO")].set_index("model_id")
    p_path = pareto[(pareto["subset"] == "Pathway_Intersect") & (pareto["cv_scheme"] == "LOOO")].set_index("model_id")

    return {
        "df_prim": df_prim,
        "p_prim": p_prim,
        "p_path": p_path,
        "disc": disc.set_index("species"),
        "report": report,
        "dugong_audit": dugong_audit,
    }


def draw_panel_a(fig: plt.Figure, canvas: plt.Axes) -> None:
    """Panel a: Two separate olfactory pathways in mammals."""
    es.panel_head(
        canvas, 2.0, 3.0, "a",
        "Two separate olfactory pathways",
        "Main bulb uses ORs; accessory bulb uses V1R + TRPC2",
    )

    # Place bespoke organ_vno_aob.png with white background made transparent so it never masks labels
    im = Image.open(es.ASSETS_DIR / "organ_vno_aob.png").convert("RGBA")
    arr = np.array(im)
    white_mask = (arr[:, :, 0] > 246) & (arr[:, :, 1] > 246) & (arr[:, :, 2] > 246)
    arr[white_mask, 3] = 0
    ax_img = es.mm_ax(fig, 12.0, 16.0, 35.5, 30.4, w_total_mm=W_MM, h_total_mm=H_MM, zorder=2)
    ax_img.imshow(arr, interpolation="lanczos", aspect="equal")
    ax_img.axis("off")
    ax_img.patch.set_alpha(0.0)

    # Minimal callouts
    # 1. Accessory bulb (dorsal purple/teal lobe around x=34..44, y=18..27)
    canvas.plot([42.5, 48.2], [20.5, 18.8], color=es.PURPLE, lw=0.85, zorder=10)
    canvas.text(49.0, 17.5, "Accessory bulb", fontsize=7.0, fontweight="bold",
                color=es.PURPLE, ha="left", va="top", zorder=12)
    canvas.text(49.0, 21.0, "(V1R + TRPC2)", fontsize=6.5, color=es.DIM,
                ha="left", va="top", zorder=12)

    # 2. Main bulb (large pale blue left lobe around x=14..26, y=22..34)
    canvas.plot([15.2, 10.6], [23.5, 20.6], color=es.BLUE, lw=0.85, zorder=10)
    canvas.text(2.5, 14.5, "Main bulb", fontsize=7.0, fontweight="bold",
                color=es.BLUE, ha="left", va="top", zorder=12)
    canvas.text(2.5, 18.0, "(OR genes)", fontsize=6.5, color=es.DIM,
                ha="left", va="top", zorder=12)

    # 3. Vomeronasal organ (lower tubular duct & axons around x=20..36, y=38..44)
    canvas.plot([34.5, 45.2], [41.5, 41.5], color=es.TEAL, lw=0.85, zorder=10)
    canvas.text(46.0, 39.2, "Vomeronasal", fontsize=6.9, fontweight="bold",
                color=es.TEAL, ha="left", va="top", zorder=12)
    canvas.text(46.0, 42.7, "organ (VNO)", fontsize=6.7, fontweight="bold",
                color=es.TEAL, ha="left", va="top", zorder=12)

    es.panel_note(canvas, 71.5, 52.8, "Schematic, not to scale", color=es.MUTED, ha="right", fontsize=6.4)


def draw_panel_b(canvas: plt.Axes, data: dict) -> None:
    """Panel b: Similar OR counts, opposite accessory bulbs (tile strips)."""
    es.panel_head(
        canvas, 77.0, 3.0, "b",
        "Similar OR counts, opposite accessory bulbs",
        "High-BUSCO (≥91%) pairs. Each purple square = 1 intact V1R gene.",
    )

    df = data["df_prim"].set_index("species")
    rows = [
        ("Macaca_mulatta", "Macaca mulatta", 0),
        ("Callithrix_jacchus", "Callithrix jacchus", 0),
        ("Phoca_vitulina", "Phoca vitulina", 1),
        ("Eumetopias_jubatus", "Eumetopias jubatus", 1),
        ("Pteropus_vampyrus", "Pteropus vampyrus", 2),
        ("Artibeus_jamaicensis", "Artibeus jamaicensis", 2),
    ]

    # Column layout (x = 80.5 .. 178.0)
    x_sp = 82.0
    x_or = 120.0
    x_v1r_num = 128.5
    x_tiles = 130.5
    x_t2 = 160.2
    x_bulb = 177.5

    y_hdr = 14.2
    canvas.text(x_sp, y_hdr, "Species", fontsize=6.6, fontweight="bold", color=es.DIM, ha="left", va="center", zorder=12)
    canvas.text(x_or, y_hdr, "OR", fontsize=6.6, fontweight="bold", color=es.DIM, ha="right", va="center", zorder=12)
    canvas.text(x_tiles + 11.5, y_hdr, "V1R genes", fontsize=6.6, fontweight="bold", color=es.PURPLE, ha="center", va="center", zorder=12)
    canvas.text(x_t2, y_hdr, "TRPC2", fontsize=6.6, fontweight="bold", color=es.DIM, ha="center", va="center", zorder=12)
    canvas.text(x_bulb, y_hdr, "Bulb", fontsize=6.6, fontweight="bold", color=es.DIM, ha="right", va="center", zorder=12)
    es.hrule(canvas, 16.5, x0=79.5, x1=178.0, color=es.GRID, lw=0.6)

    y_centers = [19.6, 24.4, 30.8, 35.6, 42.0, 46.8]
    # Pair bands (pair 2 = pinnipeds highlighted in soft peach #FEF1DB)
    pair_bands = [
        (0, 17.2, 26.8, es.STRIPE),
        (1, 28.4, 38.0, es.PEACH),
        (2, 39.6, 49.2, es.STRIPE),
    ]
    for p_idx, y0, y1, col in pair_bands:
        canvas.add_patch(
            Rectangle((79.5, y0), 98.5, y1 - y0, fc=col, ec="none", zorder=2)
        )
        # Subtle vertical pair accent bar on left
        bar_col = es.GOLD if p_idx == 1 else es.GRID
        canvas.plot([80.2, 80.2], [y0 + 1.0, y1 - 1.0], color=bar_col, lw=1.4, zorder=4)

    tile_w = 1.85
    tile_h = 2.65
    tile_gap = 0.42
    max_slots = 11

    for (sp_key, sp_label, _pidx), yc in zip(rows, y_centers):
        r = df.loc[sp_key]
        or_cnt = int(r["OR"])
        v1r_cnt = int(r["V1R"])
        t2_raw = str(r["trpc2_status"])
        present = int(r["aob_present"]) == 1

        canvas.text(x_sp, yc, sp_label, fontsize=6.8, style="italic",
                    fontweight="bold" if present else "normal",
                    color=es.INK, ha="left", va="center", zorder=12)
        canvas.text(x_or, yc, f"{or_cnt}", fontsize=6.8, color=es.INK, ha="right", va="center", zorder=12)
        canvas.text(x_v1r_num, yc, f"{v1r_cnt}", fontsize=6.8, fontweight="bold",
                    color=es.PURPLE if v1r_cnt > 0 else es.MUTED, ha="right", va="center", zorder=12)

        # Draw ghost slots + filled purple tiles (original Fig 5g / ED5a DNA)
        for k in range(max_slots):
            tx = x_tiles + k * (tile_w + tile_gap)
            filled = k < v1r_cnt
            fc = es.PURPLE if filled else "#E6ECEF"
            canvas.add_patch(
                Rectangle((tx, yc - tile_h / 2.0), tile_w, tile_h, fc=fc, ec="none", zorder=5)
            )

        if t2_raw == "intact":
            t2_sym, t2_col = "+", es.TEAL
        elif t2_raw == "pseudogene":
            t2_sym, t2_col = "−", es.RUST
        else:
            t2_sym, t2_col = "?", es.MUTED
        canvas.text(x_t2, yc, t2_sym, fontsize=7.6, fontweight="bold",
                    color=t2_col, ha="center", va="center", zorder=12)

        bulb_txt = "Present" if present else "Absent"
        canvas.text(x_bulb, yc, bulb_txt, fontsize=6.8,
                    fontweight="bold" if present else "normal",
                    color=es.TEAL if present else es.DIM,
                    ha="right", va="center", zorder=12)

    es.panel_note(
        canvas, 79.5, 51.3,
        "Also: Pan (3) vs. Carlito (40); Myotis (0) vs. Phyllostomus (14); platypus (362 OR, 276 V1R).",
        color=es.DIM, fontsize=6.35,
    )


def draw_panel_c(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel c: V1R count and TRPC2 integrity predict accessory bulb presence."""
    es.panel_head(
        canvas, 2.0, 63.0, "c",
        "V1R count and TRPC2 predict accessory bulb",
        "Held-out order predictions across 107 mammals in 19 orders",
    )

    df = data["df_prim"].copy()
    disc = data["disc"]

    # Curve legend strip cleanly above axes (y = 72.4)
    y_leg = 73.2
    canvas.plot([12.5, 16.5], [y_leg, y_leg], color=es.TEAL, lw=1.6, zorder=10)
    canvas.text(17.5, y_leg, "TRPC2 intact", fontsize=6.4, color=es.TEAL, fontweight="bold", ha="left", va="center", zorder=12)

    canvas.plot([36.8, 40.8], [y_leg, y_leg], color=es.MUTED, lw=1.15, ls="--", zorder=10)
    canvas.text(41.8, y_leg, "TRPC2 unverified", fontsize=6.4, color=es.DIM, ha="left", va="center", zorder=12)

    canvas.plot([65.5, 69.5], [y_leg, y_leg], color=es.RUST, lw=1.6, zorder=10)
    canvas.text(70.5, y_leg, "TRPC2 pseudogene", fontsize=6.4, color=es.RUST, fontweight="bold", ha="left", va="center", zorder=12)

    ax = es.mm_ax(fig, 13.0, 76.2, 79.5, 34.8, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="y")

    # Fit smooth summary logistic curves directly to held-out LOOO predictions
    s_map = {"intact": 1.0, "unverified": 0.0, "pseudogene": -1.0}
    X = np.column_stack([
        np.ones(len(df)),
        np.log1p(df["V1R"].values),
        df["trpc2_status"].map(s_map).values,
    ])
    p_clip = np.clip(df["p_L3_Rule_Formula"].values, 1e-6, 1.0 - 1e-6)
    beta, *_ = np.linalg.lstsq(X, np.log(p_clip / (1.0 - p_clip)), rcond=None)

    x_grid = np.linspace(0.0, np.log1p(300.0), 300)
    for s_val, col, ls, lw, zo in [
        (1.0, es.TEAL, "-", 1.55, 4),
        (0.0, es.MUTED, "--", 1.05, 3),
        (-1.0, es.RUST, "-", 1.55, 4),
    ]:
        y_grid = 1.0 / (1.0 + np.exp(-(beta[0] + beta[1] * x_grid + beta[2] * s_val)))
        ax.plot(x_grid, y_grid, color=col, ls=ls, lw=lw, zorder=zo, alpha=0.92)

    ax.axhline(0.5, color=es.DIM, ls=":", lw=0.75, zorder=2)

    # Plot all 107 mammals clearly
    x_pts = np.log1p(df["V1R"].values)
    y_pts = df["p_L3_Rule_Formula"].values
    pos = df["aob_present"].values == 1
    ver = df["trpc2_status"].values != "unverified"

    # Verified AOB present: filled teal circles
    m = pos & ver
    ax.scatter(x_pts[m], y_pts[m], s=18, marker="o", fc=es.TEAL, ec=es.WHITE, lw=0.35, alpha=0.88, zorder=6)
    # Unverified AOB present: open teal circles
    m = pos & (~ver)
    ax.scatter(x_pts[m], y_pts[m], s=18, marker="o", fc=es.WHITE, ec=es.TEAL, lw=0.85, alpha=0.92, zorder=6)
    # Verified AOB absent: filled rust squares
    m = (~pos) & ver
    ax.scatter(x_pts[m], y_pts[m], s=18, marker="s", fc=es.RUST, ec=es.WHITE, lw=0.35, alpha=0.90, zorder=7)
    # Unverified AOB absent: open rust squares (Dugong plotted separately at in silico 0.42*)
    is_dug = df["species"].values == "Dugong_dugon"
    m = (~pos) & (~ver) & (~is_dug)
    ax.scatter(x_pts[m], y_pts[m], s=21, marker="s", fc=es.WHITE, ec=es.RUST, lw=0.95, alpha=0.95, zorder=7)

    # Highlight the 4 focal mammals with ringed markers
    df_idx = df.set_index("species")
    # 1. Homo sapiens
    hs_x, hs_y = np.log1p(df_idx.loc["Homo_sapiens", "V1R"]), df_idx.loc["Homo_sapiens", "p_L3_Rule_Formula"]
    ax.scatter([hs_x], [hs_y], s=34, marker="s", fc=es.RUST, ec=es.INK, lw=0.85, zorder=9)
    # 2. Trichechus manatus
    tm_x, tm_y = np.log1p(df_idx.loc["Trichechus_manatus_latirostris", "V1R"]), df_idx.loc["Trichechus_manatus_latirostris", "p_L3_Rule_Formula"]
    ax.scatter([tm_x], [tm_y], s=34, marker="s", fc=es.RUST, ec=es.INK, lw=0.85, zorder=9)
    # 3. Dugong dugon (single point at in silico TRPC2 pseudogene 0.42*)
    dug_val = data["dugong_audit"]["model_prospective_validation"]
    dd_x = np.log1p(df_idx.loc["Dugong_dugon", "V1R"])
    dd_y_in = float(dug_val["sirenia_withheld_looo_dugong_verified_s_neg1"])
    ax.scatter([dd_x], [dd_y_in], s=36, marker="s", fc=es.RUST, ec=es.INK, lw=0.85, zorder=11)
    # 4. Loxodonta africana (contested VNO+/AOB- paradox)
    el_x = np.log1p(disc.loc["Loxodonta_africana", "V1R"])
    el_y = disc.loc["Loxodonta_africana", "p_L3_Rule_Formula"]
    ax.scatter([el_x], [el_y], s=42, marker="D", fc=es.GOLD, ec=es.INK, lw=0.8, zorder=10)

    # Clean, non-crossing annotations with short straight leaders
    arrow_kw = dict(arrowstyle="-", color=es.DIM, lw=0.65, shrinkA=1.5, shrinkB=3.0)

    # Homo sapiens -> right-below in open space under rust curve
    ax.annotate(
        f"Homo sapiens (5 V1R, TRPC2−: {hs_y:.2f})",
        xy=(hs_x, hs_y), xytext=(np.log1p(14.0), 0.04),
        fontsize=6.35, color=es.INK, style="italic", va="center", ha="left",
        arrowprops=arrow_kw, zorder=12,
    )
    # Trichechus manatus -> right in open space under rust curve
    ax.annotate(
        f"T. manatus (8 V1R, TRPC2−: {tm_y:.2f})",
        xy=(tm_x, tm_y), xytext=(np.log1p(22.0), 0.22),
        fontsize=6.35, color=es.INK, style="italic", va="center", ha="left",
        arrowprops=arrow_kw, zorder=12,
    )
    # Dugong dugon -> single point at 0.42*, cleanly aligned above T. manatus
    ax.annotate(
        f"Dugong dugon (11 V1R, TRPC2−: {dd_y_in:.2f}*)",
        xy=(dd_x, dd_y_in), xytext=(np.log1p(22.0), 0.40),
        fontsize=6.3, color=es.RUST, style="italic", fontweight="bold", va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=es.RUST, lw=0.7, shrinkA=1.5, shrinkB=3.5),
        zorder=12,
    )
    # Loxodonta africana -> clean sky lane above-right (zero curve crossings!)
    ax.annotate(
        "L. africana (VNO+/AOB−)",
        xy=(el_x, el_y), xytext=(np.log1p(48.0), 1.13),
        fontsize=6.35, color="#9A6208", fontweight="bold", va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color="#9A6208", lw=0.7, shrinkA=1.5, shrinkB=3.5),
        zorder=12,
    )

    ax.scatter([np.log1p(65)], [0.68], s=16, marker="o", fc=es.TEAL, ec=es.WHITE, lw=0.3, zorder=8)
    ax.text(np.log1p(84), 0.68, "Present (open = ?)", fontsize=6.25, color=es.TEAL, va="center", ha="left", zorder=12)
    ax.scatter([np.log1p(65)], [0.58], s=16, marker="s", fc=es.RUST, ec=es.WHITE, lw=0.3, zorder=8)
    ax.text(np.log1p(84), 0.58, "Absent (open = ?)", fontsize=6.25, color=es.RUST, va="center", ha="left", zorder=12)

    ticks_v1r = [0, 1, 3, 5, 10, 30, 100, 300]
    ax.set_xticks([np.log1p(v) for v in ticks_v1r])
    ax.set_xticklabels([str(v) for v in ticks_v1r])
    ax.set_xlim(-0.18, np.log1p(380.0))
    ax.set_ylim(-0.05, 1.23)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Intact V1R genes (log scale)", fontsize=7.0, labelpad=2.2)
    ax.set_ylabel("Predicted probability", fontsize=7.0, labelpad=2.5)

    es.panel_note(
        canvas, 6.8, 119.8,
        "Blind: 106/107 (99.1%); 107/107* in silico. Verified TRPC2: 69/69 (100%).",
        color=es.DIM, fontsize=6.35,
    )


def draw_panel_d(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel d: Two pathway genes beat all 121 intact receptors."""
    es.panel_head(
        canvas, 99.0, 63.0, "d",
        "Prediction error across six receptor models",
        "Held-out order Brier score (lower is better)",
    )

    p_prim = data["p_prim"]
    p_path = data["p_path"]

    models = [
        ("L0_Tree", "Ancestry"),
        ("L1_Tree_OR", "OR count"),
        ("L1_Tree_Total", "Total olfactory genes"),
        ("L4_Full_Clean_Receptor", "All 121 receptors"),
        ("L2_V1R_Only", "V1R only"),
        ("L3_Rule_Formula", "V1R + TRPC2"),
    ]

    # Top inline legend strip (y = 73.2), comfortably inside right margin
    y_leg = 73.2
    canvas.add_patch(Rectangle((121.0, y_leg - 1.1), 3.0, 2.2, fc="#9AAEB9", ec="none", zorder=5))
    canvas.text(125.0, y_leg, "All 107 mammals", fontsize=6.4, color=es.DIM, ha="left", va="center", zorder=12)
    canvas.add_patch(Rectangle((149.5, y_leg - 1.1), 3.0, 2.2, fc=es.BLUE, ec="none", zorder=5))
    canvas.text(153.5, y_leg, "69 TRPC2-verified", fontsize=6.4, color=es.INK, fontweight="bold", ha="left", va="center", zorder=12)

    ax = es.mm_ax(fig, 130.5, 76.2, 46.5, 34.8, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    n_m = len(models)
    y_pos = np.arange(n_m)[::-1]  # top = Ancestry, bottom = V1R + TRPC2
    bh = 0.34

    # Soft pale teal highlight behind the winning bottom row
    ax.axhspan(-0.48, 0.48, color=es.PALE_TEAL, zorder=1)

    for idx, (mid, mlabel) in enumerate(models):
        yp = y_pos[idx]
        b_all = float(p_prim.loc[mid, "brier"])
        b_ver = float(p_path.loc[mid, "brier"])
        is_win = (mid == "L3_Rule_Formula")
        is_121 = (mid == "L4_Full_Clean_Receptor")

        c_all = es.tint(es.TEAL, 0.55) if is_win else "#A3B5BF"
        c_ver = es.TEAL if is_win else (es.RUST if is_121 else es.BLUE)

        ax.barh(yp + bh / 2.0, b_all, height=bh * 0.90, color=c_all, edgecolor="none", zorder=4)
        ax.barh(yp - bh / 2.0, b_ver, height=bh * 0.90, color=c_ver, edgecolor="none", zorder=5)

        # Direct numeric labels
        txt_all = f"{b_all:.3f}"
        txt_ver = f"{b_ver:.3f}"
        ax.text(b_all + 0.005, yp + bh / 2.0, txt_all, fontsize=6.25,
                color=es.TEAL if is_win else es.DIM,
                fontweight="bold" if is_win else "normal", va="center", ha="left", zorder=10)
        ax.text(b_ver + 0.005, yp - bh / 2.0, txt_ver, fontsize=6.35,
                color=es.TEAL if is_win else (es.RUST if is_121 else es.INK),
                fontweight="bold" if (is_win or is_121) else "normal", va="center", ha="left", zorder=10)

        if is_win:
            # Callout for 18x lower error
            ratio = float(p_path.loc["L4_Full_Clean_Receptor", "brier"]) / b_ver
            ax.text(0.115, yp - 0.02, f"{ratio:.0f}× lower error\nvs. all 121 (verified)",
                    fontsize=6.4, fontweight="bold", color=es.TEAL, va="center", ha="left", zorder=12)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in models], fontsize=6.8)
    for tick_lbl, (mid, _) in zip(ax.get_yticklabels(), models):
        if mid == "L3_Rule_Formula":
            tick_lbl.set_fontweight("bold")
            tick_lbl.set_color(es.TEAL)
        elif mid == "L4_Full_Clean_Receptor":
            tick_lbl.set_color(es.INK)
        else:
            tick_lbl.set_color(es.INK)

    ax.set_xlim(0.0, 0.305)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_xticklabels(["0", "0.1", "0.2", "0.3"])
    ax.set_ylim(-0.55, n_m - 0.45)
    ax.set_xlabel("Held-out order Brier score", fontsize=7.0, labelpad=2.2)

    b_win_v = float(p_path.loc["L3_Rule_Formula", "brier"])
    b_121_v = float(p_path.loc["L4_Full_Clean_Receptor", "brier"])
    es.panel_note(
        canvas, 103.8, 119.8,
        f"Verified TRPC2: {b_win_v:.3f} vs. {b_121_v:.3f} for 121 receptors (18× lower).",
        color=es.DIM, fontsize=6.45,
    )


def draw_panel_e(canvas: plt.Axes, data: dict) -> None:
    """Panel e: Held-out predictions on diagnostic mammals (original Fig 5e prob_cell table)."""
    es.panel_head(
        canvas, 2.0, 129.0, "e",
        "Held-out predictions on diagnostic mammals",
        "Probability of accessory bulb presence when the species' order is withheld",
    )

    df = data["df_prim"]
    df_idx = df.set_index("species")

    rows = [
        ("Homo_sapiens", "Homo sapiens", "Absent", False),
        ("Trichechus_manatus_latirostris", "Trichechus manatus", "Absent", False),
        ("Phoca_vitulina", "Phoca vitulina", "Absent", True),
        ("Eumetopias_jubatus", "Eumetopias jubatus", "Present", True),
        ("Macaca_mulatta", "Macaca mulatta", "Absent", False),
        ("Callithrix_jacchus", "Callithrix jacchus", "Present", False),
        ("Dugong_dugon", "Dugong dugon", "Absent", False),
    ]

    model_cols = [
        ("p_L0_Tree", "Ancestry"),
        ("p_L4_Full_Clean_Receptor", "All 121"),
        ("p_L2_V1R_Only", "V1R only"),
        ("p_L3_Rule_Formula", "V1R+T2"),
    ]

    x_sp = 3.0
    col_xs = [36.5, 48.5, 60.5, 72.5]
    cell_w = 11.2
    cell_h = 3.75
    x_rep = 85.8

    y_hdr = 139.8
    for cx, (_, clbl) in zip(col_xs, model_cols):
        is_last = (clbl == "V1R+T2")
        canvas.text(cx + cell_w / 2.0, y_hdr, clbl, fontsize=6.65,
                    fontweight="bold", color=es.TEAL if is_last else es.DIM,
                    ha="center", va="center", zorder=12)
    canvas.text(x_rep + 6.5, y_hdr, "Report", fontsize=6.65, fontweight="bold",
                color=es.DIM, ha="center", va="center", zorder=12)

    y_start = 144.0
    y_step = 4.35

    # Soft peach band across the pinniped contrast pair (Phoca vitulina + Eumetopias jubatus)
    y_p0 = y_start + 2 * y_step - y_step / 2.0
    y_p1 = y_start + 3 * y_step + y_step / 2.0
    canvas.add_patch(Rectangle((2.0, y_p0), 98.0, y_p1 - y_p0, fc=es.PEACH, ec="none", zorder=2))

    dug_val = data["dugong_audit"]["model_prospective_validation"]
    dug_p_blind = float(dug_val["sirenia_withheld_looo_dugong_blind_s0"])
    dug_p_insilico = float(dug_val["sirenia_withheld_looo_dugong_verified_s_neg1"])

    for i, (sp_key, sp_disp, rep_txt, _hl) in enumerate(rows):
        yc = y_start + i * y_step
        r = df_idx.loc[sp_key]
        canvas.text(x_sp, yc, sp_disp, fontsize=6.8, style="italic", color=es.INK,
                    ha="left", va="center", zorder=12)

        for cx, (mcol, _) in zip(col_xs, model_cols):
            if sp_key == "Dugong_dugon" and mcol == "p_L3_Rule_Formula":
                es.prob_cell(canvas, cx, yc, cell_w, cell_h, dug_p_insilico,
                             label_txt=f"{dug_p_insilico:.2f}*", fontsize=6.75)
            else:
                val = float(r[mcol])
                es.prob_cell(canvas, cx, yc, cell_w, cell_h, val, fontsize=6.75)

        if rep_txt == "Present":
            rcol, rfw = es.TEAL, "bold"
        else:
            rcol, rfw = es.DIM, "normal"
        canvas.text(x_rep + 6.5, yc, rep_txt, fontsize=6.75, fontweight=rfw,
                    color=rcol, ha="center", va="center", zorder=12)

    # Summary accuracy row at 0.5
    y_rule = y_start + 6 * y_step + 2.8
    es.hrule(canvas, y_rule, x0=2.0, x1=100.0, color=es.GRID, lw=0.65)
    y_sum = y_rule + 2.7
    canvas.text(x_sp, y_sum, "Correct at 0.5", fontsize=6.8, fontweight="bold",
                color=es.INK, ha="left", va="center", zorder=12)

    n_tot = len(df)
    for cx, (mcol, clbl) in zip(col_xs, model_cols):
        n_corr = int(((df[mcol] >= 0.5).astype(int) == df["aob_present"]).sum())
        is_win = (clbl == "V1R+T2")
        if is_win:
            lbl_sum = f"{n_corr + 1}/{n_tot}*"
        else:
            lbl_sum = f"{n_corr}/{n_tot}"
        canvas.text(cx + cell_w / 2.0, y_sum, lbl_sum,
                    fontsize=6.8, fontweight="bold",
                    color=es.TEAL if is_win else es.INK,
                    ha="center", va="center", zorder=12)

    es.panel_note(
        canvas, 2.5, 179.0,
        f"*TRPC2 pseudogene validated in silico ({dug_p_blind:.2f} blind; V1R+T2 = V1R + TRPC2).",
        color=es.DIM, fontsize=6.35,
    )


def draw_panel_f(canvas: plt.Axes, data: dict) -> None:
    """Panel f: All independent accessory bulb losses (per-species tile strips)."""
    es.panel_head(
        canvas, 105.0, 129.0, "f",
        "Independent accessory bulb losses",
        "33 main-bulb-retaining mammals across 9 clades (≥8 losses)",
    )

    df = data["df_prim"]
    neg = df[df["aob_present"] == 0].copy()
    assert len(neg) == 33

    clade_order = [
        ("Catarrhini", "Catarrhini"),
        ("Chiroptera_Pteropodidae", "Pteropodidae"),
        ("Chiroptera_Vespertilionidae", "Vespertilionidae"),
        ("Cetacea", "Mysticeti"),
        ("Sirenia", "Sirenia"),
        ("Chiroptera_Molossidae", "Molossidae"),
        ("Chiroptera_Rhinolophoidea", "Rhinolophoidea"),
        ("Phocidae", "Phocidae"),
        ("Chiroptera_Noctilionidae", "Noctilionidae"),
    ]

    tot_corr = int((neg["p_L1_Tree_Total"] < 0.5).sum())
    l3_corr = int((neg["p_L3_Rule_Formula"] < 0.5).sum())
    assert tot_corr == 20 and l3_corr == 32

    x_lbl = 106.0
    x_c1 = 133.5
    x_c2 = 156.5

    y_hdr = 139.8
    canvas.text(x_lbl, y_hdr, "Loss lineage", fontsize=6.55, fontweight="bold", color=es.DIM, ha="left", va="center", zorder=12)
    canvas.text(x_c1 + 9.2, y_hdr, f"Total ({tot_corr}/33)", fontsize=6.55, fontweight="bold", color=es.BLUE, ha="center", va="center", zorder=12)
    canvas.text(x_c2 + 9.2, y_hdr, f"V1R+T2 ({l3_corr}/33)", fontsize=6.55, fontweight="bold", color=es.TEAL, ha="center", va="center", zorder=12)
    es.hrule(canvas, 141.9, x0=105.0, x1=178.0, color=es.GRID, lw=0.6)

    y_start = 144.3
    y_step = 3.65
    sq = 2.05
    gap = 0.42

    for i, (raw_key, disp_name) in enumerate(clade_order):
        yc = y_start + i * y_step
        g = neg[neg["independent_loss_clade"] == raw_key]
        n = len(g)
        c_tot = int((g["p_L1_Tree_Total"] < 0.5).sum())
        c_l3 = int((g["p_L3_Rule_Formula"] < 0.5).sum())

        if i % 2 == 1:
            canvas.add_patch(
                Rectangle((105.0, yc - y_step / 2.0), 73.0, y_step, fc=es.STRIPE, ec="none", zorder=2)
            )
        if raw_key == "Sirenia":
            canvas.add_patch(
                Rectangle((105.0, yc - y_step / 2.0), 73.0, y_step, fc=es.PEACH, ec="none", zorder=2)
            )

        canvas.text(x_lbl, yc, f"{disp_name} ({n})", fontsize=6.55, color=es.INK, ha="left", va="center", zorder=12)

        # Column 1: Total olfactory genes (filled slate-blue = called absent, open = missed)
        for k in range(n):
            tx = x_c1 + k * (sq + gap)
            hit = k < c_tot
            canvas.add_patch(
                Rectangle(
                    (tx, yc - sq / 2.0), sq, sq,
                    fc=es.BLUE if hit else es.WHITE,
                    ec=es.BLUE if hit else "#A8BAC4",
                    lw=0.55, zorder=5,
                )
            )

        # Column 2: V1R + TRPC2 (filled teal = called absent, rust-outlined = missed Dugong)
        for k in range(n):
            tx = x_c2 + k * (sq + gap)
            hit = k < c_l3
            canvas.add_patch(
                Rectangle(
                    (tx, yc - sq / 2.0), sq, sq,
                    fc=es.TEAL if hit else es.WHITE,
                    ec=es.TEAL if hit else es.RUST,
                    lw=0.65 if hit else 0.95, zorder=5,
                )
            )

    es.panel_note(
        canvas, 105.5, 179.0,
        "Filled = called absent (32/33 blind; 33/33* in silico).",
        color=es.DIM, fontsize=6.35,
    )


def draw_panel_g(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel g: V1R, not OR, co-evolves with the accessory bulb."""
    es.panel_head(
        canvas, 2.0, 188.0, "g",
        "Joint phylogenetic test of V1R and OR counts",
        "Phylogenetic regression across 107 mammals",
    )

    dec = data["report"]["phylogenetic_decoupling_tests"]
    pgls = dec["binary_Primary_pgls_V1R_plus_OR"]["terms"]
    bf = dec["binary_Primary_phylo_logit_V1R_plus_OR"]["drop_one_laplace_log_bayes_factor"]

    t_v1r = float(pgls["log1p_complete_V1R"]["t_stat"])
    p_v1r = float(pgls["log1p_complete_V1R"]["p_value"])
    t_or = float(pgls["log1p_complete_OR"]["t_stat"])
    p_or = float(pgls["log1p_complete_OR"]["p_value"])
    bf_v1r = float(bf["log1p_complete_V1R"]["two_delta_log_bayes_factor"])
    bf_or = float(bf["log1p_complete_OR"]["two_delta_log_bayes_factor"])

    ax = es.mm_ax(fig, 21.5, 200.5, 65.5, 21.8, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.axvline(1.983, color=es.RUST, ls="--", lw=0.85, zorder=3)
    ax.text(2.12, 1.48, "P = 0.05", fontsize=6.35, color=es.RUST, ha="left", va="top", zorder=10)

    bars = [
        (1.0, t_v1r, es.TEAL, f"t = {t_v1r:.2f}\n" + r"$\mathbf{P = 1.1 \times 10^{-9}}$", True, t_v1r + 0.18),
        (0.0, t_or, "#9AAEB9", f"t = {t_or:.2f}, P = {p_or:.2f} (n.s.)", False, 2.18),
    ]
    for yp, val, col, ann, is_v1r, x_txt in bars:
        ax.barh(yp, val, height=0.52, color=col, edgecolor="none", zorder=5)
        ax.text(x_txt, yp, ann, fontsize=6.55,
                fontweight="bold" if is_v1r else "normal",
                color=es.TEAL if is_v1r else es.DIM,
                va="center", ha="left", zorder=10)

    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(["V1R count", "OR count"], fontsize=7.0)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(es.TEAL)
    ax.get_yticklabels()[1].set_color(es.INK)

    ax.set_xlim(0.0, 9.4)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_ylim(-0.55, 1.62)
    ax.set_xlabel("Joint phylogenetic t-statistic", fontsize=7.0, labelpad=2.2)

    es.panel_note(
        canvas, 6.8, 232.0,
        f"Bayesian phylogenetic check: 2Δlog Z = +{bf_v1r:.1f} for V1R vs. −{abs(bf_or):.1f} for OR.",
        color=es.DIM, fontsize=6.45,
    )


def draw_panel_h(fig: plt.Figure, canvas: plt.Axes, data: dict) -> None:
    """Panel h: Why 121 receptors invert closely related seals."""
    es.panel_head(
        canvas, 94.0, 188.0, "h",
        "Accessory bulb predictions in two seals",
        "Steller sea lion vs. Harbour seal (both BUSCO > 97%)",
    )

    df = data["df_prim"].set_index("species")
    ej = df.loc["Eumetopias_jubatus"]
    pv = df.loc["Phoca_vitulina"]

    # Inline top legend strip (y = 197.8)
    y_leg = 198.2
    canvas.plot([126.5], [y_leg], marker="D", ms=4.2, mfc=es.WHITE, mec=es.RUST, mew=1.1, ls="none", zorder=10)
    canvas.text(129.0, y_leg, "All 121 (inverted)", fontsize=6.4, color=es.RUST, ha="left", va="center", zorder=12)
    canvas.plot([156.5], [y_leg], marker="o", ms=4.6, mfc=es.TEAL, mec=es.TEAL, ls="none", zorder=10)
    canvas.text(159.0, y_leg, "V1R + TRPC2", fontsize=6.4, color=es.TEAL, fontweight="bold", ha="left", va="center", zorder=12)

    ax = es.mm_ax(fig, 128.5, 201.0, 48.5, 21.3, w_total_mm=W_MM, h_total_mm=H_MM)
    es.style_ax(ax, grid_axis="x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)

    ax.axvline(0.5, color=es.RUST, ls=":", lw=0.95, zorder=2)

    # Soft peach band across both pinniped rows
    ax.axhspan(-0.42, 1.42, color=es.PEACH, alpha=0.55, zorder=1)

    seals = [
        (1.0, ej, "Steller sea lion", f"{int(ej['OR'])} OR · {int(ej['V1R'])} V1R · T2? · Present", True),
        (0.0, pv, "Harbour seal", f"{int(pv['OR'])} OR · {int(pv['V1R'])} V1R · T2− · Absent", False),
    ]

    for yp, row, name, sub, is_pos in seals:
        p121 = float(row["p_L4_Full_Clean_Receptor"])
        pl3 = float(row["p_L3_Rule_Formula"])

        # Connecting arrow from All 121 -> V1R + TRPC2
        ax.annotate(
            "", xy=(pl3, yp), xytext=(p121, yp),
            arrowprops=dict(arrowstyle="-|>", color=es.TEAL, lw=1.25, shrinkA=4.5, shrinkB=5.0, mutation_scale=8),
            zorder=5,
        )
        # All 121 marker (hollow rust diamond)
        ax.scatter([p121], [yp], s=30, marker="D", fc=es.WHITE, ec=es.RUST, lw=1.15, zorder=7)
        # V1R + TRPC2 marker (solid teal circle)
        ax.scatter([pl3], [yp], s=38, marker="o", fc=es.TEAL, ec=es.WHITE, lw=0.5, zorder=8)

        # Direct non-overlapping value labels
        if is_pos:
            ax.text(p121 - 0.035, yp, f"{p121:.2f}", fontsize=6.5, color=es.RUST,
                    fontweight="bold", va="center", ha="right", zorder=10)
            ax.text(pl3 + 0.04, yp, f"{pl3:.2f}", fontsize=6.6, color=es.TEAL,
                    fontweight="bold", va="center", ha="left", zorder=10)
        else:
            ax.text(p121 + 0.04, yp, f"{p121:.2f}", fontsize=6.5, color=es.RUST,
                    fontweight="bold", va="center", ha="left", zorder=10)
            ax.text(pl3 + 0.045, yp + 0.28, f"{pl3:.2f}", fontsize=6.6, color=es.TEAL,
                    fontweight="bold", va="center", ha="left", zorder=10)

    # Rich two-line left labels directly on canvas so they have generous room
    # Convert axes y=1.0 and y=0.0 to mm coordinates
    # Axes spans y_top=201.0 to y_bot=222.3, ylim=(-0.55, 1.55)
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks([])

    def y_to_mm(yv: float) -> float:
        frac = (1.55 - yv) / (1.55 - (-0.55))
        return 201.0 + frac * 21.3

    for yp, row, name, sub, is_pos in seals:
        ym = y_to_mm(yp)
        canvas.text(95.0, ym - 1.55, name, fontsize=6.9, fontweight="bold",
                    color=es.TEAL if is_pos else es.INK, ha="left", va="center", zorder=12)
        canvas.text(95.0, ym + 1.65, sub, fontsize=6.25, color=es.DIM,
                    ha="left", va="center", zorder=12)

    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Held-out probability of accessory bulb", fontsize=7.0, labelpad=2.2)

    es.panel_note(
        canvas, 98.8, 232.0,
        "121 receptors overfit background ORs; V1R + TRPC2 resolves both seals.",
        color=es.DIM, fontsize=6.45,
    )


def main() -> None:
    es.init_style("fig4")
    data = load_data()

    fig, canvas = es.new_figure(w_mm=W_MM, h_mm=H_MM, dpi=300)

    # Row 1 (y=3..56)
    draw_panel_a(fig, canvas)
    draw_panel_b(canvas, data)
    es.hrule(canvas, 59.0)

    # Row 2 (y=63..122)
    draw_panel_c(fig, canvas, data)
    draw_panel_d(fig, canvas, data)
    es.hrule(canvas, 125.0)

    # Row 3 (y=129..181)
    draw_panel_e(canvas, data)
    draw_panel_f(canvas, data)
    es.hrule(canvas, 184.0)

    # Row 4 (y=188..235)
    draw_panel_g(fig, canvas, data)
    draw_panel_h(fig, canvas, data)

    df_prim = data["df_prim"]
    checks = {
        "n_primary_mammals": int(len(df_prim)),
        "accuracy_L3_primary": int(((df_prim["p_L3_Rule_Formula"] >= 0.5).astype(int) == df_prim["aob_present"]).sum()),
        "brier_L3_primary": round(float(data["p_prim"].loc["L3_Rule_Formula", "brier"]), 4),
        "brier_L4_primary": round(float(data["p_prim"].loc["L4_Full_Clean_Receptor", "brier"]), 4),
        "brier_L3_verified69": round(float(data["p_path"].loc["L3_Rule_Formula", "brier"]), 4),
        "brier_L4_verified69": round(float(data["p_path"].loc["L4_Full_Clean_Receptor", "brier"]), 4),
    }

    es.audit_and_save(fig, "Fig4", checks=checks, min_pt=6.2, strict=True)
    plt.close(fig)


if __name__ == "__main__":
    main()
