#!/usr/bin/env python3
"""Figure 2: Modular genotype-to-phenotype framework, ecological vs anatomical prediction gains, held-out R2, organ scaling, smooth-epithelium fishes, and observed ecological contrasts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from style import (
    AIR_OR,
    BLUE,
    DIM,
    GOLD,
    GRID,
    INK,
    MUTED,
    PALE_TEAL,
    PEACH,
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
from src.features import assert_observed_only, load_clean_panel

W_MM = 180.0
H_MM = 246.0
OCHRE = "#B8650A"


def fit_reml_pgls(
    C: np.ndarray, y: np.ndarray, X: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact REML-lambda phylogenetic generalized least squares."""
    n, p = X.shape

    def nll(lam: float) -> float:
        V = lam * C + (1.0 - lam) * np.eye(n)
        L = np.linalg.cholesky(V)
        zX = np.linalg.solve(L, X)
        zy = np.linalg.solve(L, y)
        XtX = zX.T @ zX
        b = np.linalg.solve(XtX, zX.T @ zy)
        r = zy - zX @ b
        s2 = float((r @ r) / (n - p))
        return 0.5 * (
            2.0 * np.sum(np.log(np.diag(L)))
            + np.linalg.slogdet(XtX)[1]
            + (n - p) * np.log(max(s2, 1e-12))
        )

    lam = float(minimize_scalar(nll, bounds=(0.0, 0.995), method="bounded").x)
    V = lam * C + (1.0 - lam) * np.eye(n)
    L = np.linalg.cholesky(V)
    zX = np.linalg.solve(L, X)
    zy = np.linalg.solve(L, y)
    XtX = zX.T @ zX
    b = np.linalg.solve(XtX, zX.T @ zy)
    r = zy - zX @ b
    s2 = float((r @ r) / (n - p))
    cov_b = s2 * np.linalg.inv(XtX)
    return lam, b, cov_b


def pgls_slope_band(
    x_grid: np.ndarray,
    x_obs: np.ndarray,
    x_size_ref: float,
    b: np.ndarray,
    cov_b: np.ndarray,
    C: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """REML-lambda PGLS fitted line and conditional 95% slope CI band."""
    n = len(x_obs)
    V = lam * C + (1.0 - lam) * np.eye(n)
    ones = np.ones(n)
    Vinv_1 = np.linalg.solve(V, ones)
    w = Vinv_1 / float(ones @ Vinv_1)
    x_gls_mean = float(w @ x_obs)
    mu = b[0] + b[1] * x_size_ref + b[2] * x_grid
    se_slope = float(np.sqrt(cov_b[2, 2]))
    se_band = np.sqrt((se_slope * (x_grid - x_gls_mean)) ** 2 + (0.50 * se_slope) ** 2)
    return mu, mu - 1.96 * se_band, mu + 1.96 * se_band


def deterministic_swarm(vals: np.ndarray, radius: float = 0.08, max_off: float = 0.30) -> np.ndarray:
    """Clean deterministic beeswarm offsets for horizontal dot-strips."""
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    order = np.argsort(vals)
    offs = np.zeros(n, dtype=float)
    placed_x: list[float] = []
    placed_y: list[float] = []
    step = 0.065
    for idx in order:
        x = vals[idx]
        chosen = 0.0
        for k in range(25):
            cand_list = [0.0] if k == 0 else [k * step, -k * step]
            found = False
            for cand in cand_list:
                if abs(cand) > max_off:
                    continue
                ok = True
                for px, py in zip(placed_x, placed_y):
                    if ((x - px) / radius) ** 2 + ((cand - py) / (step * 1.12)) ** 2 < 1.0:
                        ok = False
                        break
                if ok:
                    chosen = cand
                    found = True
                    break
            if found:
                break
        offs[idx] = chosen
        placed_x.append(x)
        placed_y.append(chosen)
    return offs


def _draw_stage_card(
    canvas: plt.Axes,
    x0: float,
    y0: float,
    w: float,
    h: float,
    hdr_h: float,
    accent: str,
    hdr_fc,
    body_fc,
    border_col,
    border_lw: float,
    step_num: str,
    title: str,
    accent_h: float = 1.15,
) -> FancyBboxPatch:
    """Draw a rounded card with header tint and top accent bar."""
    card = FancyBboxPatch(
        (x0, y0), w, h,
        boxstyle="round,pad=0,rounding_size=1.8",
        fc=body_fc, ec=border_col, lw=border_lw, zorder=3,
    )
    canvas.add_patch(card)

    hdr_rect = Rectangle((x0, y0), w, hdr_h, fc=hdr_fc, ec="none", zorder=4)
    hdr_rect.set_clip_path(card)
    canvas.add_patch(hdr_rect)

    top_bar = Rectangle((x0, y0), w, accent_h, fc=accent, ec="none", zorder=5)
    top_bar.set_clip_path(card)
    canvas.add_patch(top_bar)

    canvas.plot(
        [x0 + 0.4, x0 + w - 0.4], [y0 + hdr_h, y0 + hdr_h],
        color=border_col, lw=0.55, zorder=6,
    )

    # Numbered circle badge + title
    yc_hdr = y0 + accent_h + (hdr_h - accent_h) / 2.0
    badge = Circle((x0 + 3.4, yc_hdr), radius=1.75, fc=accent, ec="none", zorder=7)
    canvas.add_patch(badge)
    canvas.text(
        x0 + 3.4, yc_hdr + 0.08, step_num,
        fontsize=6.3, fontweight="bold", color=WHITE,
        ha="center", va="center", zorder=8,
    )
    canvas.text(
        x0 + 6.3, yc_hdr + 0.05, title,
        fontsize=7.05, fontweight="bold", color=INK,
        ha="left", va="center", zorder=8,
    )
    return card


def _draw_flow_arrow(canvas: plt.Axes, x0: float, x1: float, yc: float, color: str) -> None:
    """Draw a sleek flat-vector stage connector arrow."""
    arr = FancyArrowPatch(
        (x0, yc), (x1, yc),
        arrowstyle="-|>,head_length=3.4,head_width=2.3",
        lw=1.45, color=color, shrinkA=0, shrinkB=0, zorder=9,
    )
    canvas.add_patch(arr)


def draw_panel_a_schematic(canvas: plt.Axes) -> None:
    """Draw Panel a: 3-stage schematic of the predictive framework."""
    panel_head(
        canvas, 2.0, 2.5, "a",
        "Predicting olfactory phenotypes from receptor genomes",
        "Intact receptor counts and phylogeny predict unseen species and identify biological exceptions",
    )

    y0 = 12.6
    h_card = 35.6
    hdr_h = 6.5

    # STAGE 1: Genomic & tree inputs (x = 2.6..48.2, w = 45.6)
    s1_x, s1_w = 2.6, 45.6
    _draw_stage_card(
        canvas, s1_x, y0, s1_w, h_card, hdr_h,
        accent=BLUE,
        hdr_fc=tint(BLUE, 0.12),
        body_fc=WHITE,
        border_col=tint(BLUE, 0.42),
        border_lw=0.80,
        step_num="1",
        title="Genomic & tree inputs",
    )

    # Row geometry inside Stage 1 (y = 19.1..48.2)
    r_ys = [24.2, 33.4, 42.6]
    for yd in (28.8, 38.0):
        canvas.plot([s1_x + 9.2, s1_x + s1_w - 2.0], [yd, yd], color=GRID, lw=0.45, zorder=5)

    # Icon 1.1: Minimal hand-sketched 7TM olfactory receptor crossing a lipid membrane
    ix = s1_x + 1.8
    iy_mid = r_ys[0]
    # Thin lipid bilayer band
    canvas.add_patch(
        Rectangle((ix, iy_mid - 1.15), 6.2, 2.30, fc=tint(BLUE, 0.16), ec="none", zorder=6)
    )
    canvas.plot([ix, ix + 6.2], [iy_mid - 1.15, iy_mid - 1.15], color=tint(BLUE, 0.55), lw=0.55, zorder=6.5)
    canvas.plot([ix, ix + 6.2], [iy_mid + 1.15, iy_mid + 1.15], color=tint(BLUE, 0.55), lw=0.55, zorder=6.5)
    # Clean serpentine 7-transmembrane GPCR sketch crossing the membrane
    ts = np.linspace(0.0, 1.0, 120)
    gx = ix + 0.55 + 5.10 * ts
    gy = iy_mid - 2.05 * np.sin(3.5 * np.pi * ts + 0.15)
    canvas.plot(gx, gy, color=INK, lw=0.95, solid_capstyle="round", zorder=8)
    # Small ligand dot approaching extracellular N-terminus
    canvas.add_patch(Circle((ix + 0.55, iy_mid - 2.25), radius=0.42, fc=RUST, ec=WHITE, lw=0.25, zorder=9))

    canvas.text(
        s1_x + 9.5, r_ys[0] - 1.45, "121 intact receptor genes",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s1_x + 9.5, r_ys[0] + 1.55, "OR, V2R, V1R, TAAR & taste",
        fontsize=6.2, color=DIM, ha="left", va="center", zorder=8,
    )

    # Icon 1.2: Pathway gene integrity (top intact teal exons, bottom broken rust gene)
    iy2 = r_ys[1]
    # Top intact locus
    canvas.plot([ix, ix + 5.6], [iy2 - 1.35, iy2 - 1.35], color=TEAL, lw=0.7, zorder=6)
    for ex_x, ex_w in ((0.2, 1.4), (2.2, 1.2), (4.0, 1.4)):
        canvas.add_patch(
            Rectangle((ix + ex_x, iy2 - 2.05), ex_w, 1.4, fc=TEAL, ec="none", zorder=7)
        )
    # Bottom lost/pseudogenized locus
    canvas.plot([ix, ix + 5.6], [iy2 + 1.35, iy2 + 1.35], color=tint(RUST, 0.55), lw=0.7, ls=":", zorder=6)
    for ex_x, ex_w in ((0.2, 1.4), (4.0, 1.4)):
        canvas.add_patch(
            Rectangle((ix + ex_x, iy2 + 0.65), ex_w, 1.4, fc=tint(RUST, 0.32), ec=RUST, lw=0.5, zorder=7)
        )
    # Tiny X across middle deletion
    canvas.plot([ix + 2.25, ix + 3.35], [iy2 + 0.75, iy2 + 1.95], color=RUST, lw=0.9, zorder=8)
    canvas.plot([ix + 2.25, ix + 3.35], [iy2 + 1.95, iy2 + 0.75], color=RUST, lw=0.9, zorder=8)

    canvas.text(
        s1_x + 9.5, r_ys[1] - 1.45, "Pathway gene integrity",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s1_x + 9.5, r_ys[1] + 1.55, "TRPC2 & ancV1R intact / lost",
        fontsize=6.2, color=DIM, ha="left", va="center", zorder=8,
    )

    # Icon 1.3: 4-tip phylogenetic cladogram + scaled tip nodes
    iy3 = r_ys[2]
    tx0, tx1, tx2, tx3 = ix + 0.1, ix + 1.7, ix + 3.5, ix + 5.4
    # Root stem & upper/lower clades
    canvas.plot([tx0, tx1], [iy3, iy3], color=BLUE, lw=0.95, zorder=7)
    canvas.plot([tx1, tx1], [iy3 - 1.7, iy3 + 1.7], color=BLUE, lw=0.95, zorder=7)
    # Upper split
    canvas.plot([tx1, tx2], [iy3 - 1.7, iy3 - 1.7], color=BLUE, lw=0.9, zorder=7)
    canvas.plot([tx2, tx2], [iy3 - 2.45, iy3 - 0.95], color=BLUE, lw=0.9, zorder=7)
    canvas.plot([tx2, tx3], [iy3 - 2.45, iy3 - 2.45], color=BLUE, lw=0.85, zorder=7)
    canvas.plot([tx2, tx3], [iy3 - 0.95, iy3 - 0.95], color=BLUE, lw=0.85, zorder=7)
    # Lower split
    canvas.plot([tx1, tx2], [iy3 + 1.7, iy3 + 1.7], color=BLUE, lw=0.9, zorder=7)
    canvas.plot([tx2, tx2], [iy3 + 0.95, iy3 + 2.45], color=BLUE, lw=0.9, zorder=7)
    canvas.plot([tx2, tx3], [iy3 + 0.95, iy3 + 0.95], color=BLUE, lw=0.85, zorder=7)
    canvas.plot([tx2, tx3], [iy3 + 2.45, iy3 + 2.45], color=BLUE, lw=0.85, zorder=7)
    # Scaled size circles at tips
    for ty_t, tr in ((iy3 - 2.45, 0.58), (iy3 - 0.95, 0.40), (iy3 + 0.95, 0.50), (iy3 + 2.45, 0.36)):
        canvas.add_patch(Circle((tx3 + 0.15, ty_t), radius=tr, fc=TEAL, ec=WHITE, lw=0.35, zorder=8))

    canvas.text(
        s1_x + 9.5, r_ys[2] - 1.45, "1,987-species tree + size",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s1_x + 9.5, r_ys[2] + 1.55, "Time tree, body & brain size",
        fontsize=6.2, color=DIM, ha="left", va="center", zorder=8,
    )

    # Connector Arrow 1 -> 2
    _draw_flow_arrow(canvas, 48.9, 52.3, y0 + h_card * 0.53, color=TEAL)

    # STAGE 2: Pathway-matched model (x = 53.0..121.6, w = 68.6)
    s2_x, s2_w = 53.0, 68.6
    _draw_stage_card(
        canvas, s2_x, y0, s2_w, h_card, hdr_h,
        accent=TEAL,
        hdr_fc=tint(TEAL, 0.17),
        body_fc=tint(PALE_TEAL, 0.45),
        border_col=TEAL,
        border_lw=1.05,
        step_num="2",
        title="Pathway-matched model",
        accent_h=1.35,
    )

    # 3 modular circuit tracks inside Stage 2 (y = 20.4..42.0)
    tracks = [
        (
            "OR count + tree + size",
            "REML-λ · two-part hurdle",
            "Organ size",
            "Turbinals, bulb, fish folds",
            TEAL,
        ),
        (
            "V2R count + tree",
            "REML-λ · transfer test",
            "Shark transfer & zonation",
            "Shark folds & AOB zones",
            RUST,
        ),
        (
            "V1R + TRPC2",
            "Pathway logistic rule",
            "Accessory bulb presence",
            "Mammalian AOB switch",
            PURPLE,
        ),
    ]

    tr_h = 6.3
    tr_gap = 1.05
    tr_y0 = 20.5
    tr_x = s2_x + 1.7
    tr_w = s2_w - 3.4

    for idx_t, (in_main, in_sub, out_main, out_sub, tcol) in enumerate(tracks):
        ty = tr_y0 + idx_t * (tr_h + tr_gap)
        tyc = ty + tr_h / 2.0

        tcard = FancyBboxPatch(
            (tr_x, ty), tr_w, tr_h,
            boxstyle="round,pad=0,rounding_size=1.1",
            fc=WHITE, ec=tint(tcol, 0.35), lw=0.65, zorder=5,
        )
        canvas.add_patch(tcard)

        # Clipped left accent tab
        tab = Rectangle((tr_x, ty), 1.45, tr_h, fc=tcol, ec="none", zorder=6)
        tab.set_clip_path(tcard)
        canvas.add_patch(tab)

        # Left input text
        canvas.text(
            tr_x + 2.6, tyc - 1.30, in_main,
            fontsize=6.25, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
        )
        canvas.text(
            tr_x + 2.6, tyc + 1.38, in_sub,
            fontsize=6.2, color=MUTED, ha="left", va="center", zorder=8,
        )

        # internal circuit arrow
        arr_t = FancyArrowPatch(
            (tr_x + 27.0, tyc), (tr_x + 30.2, tyc),
            arrowstyle="-|>,head_length=2.3,head_width=1.6",
            lw=1.05, color=tcol, shrinkA=0, shrinkB=0, zorder=8,
        )
        canvas.add_patch(arr_t)

        # Right predicted output text
        canvas.text(
            tr_x + 31.3, tyc - 1.30, out_main,
            fontsize=6.25, fontweight="bold", color=tcol, ha="left", va="center", zorder=8,
        )
        canvas.text(
            tr_x + 31.3, tyc + 1.38, out_sub,
            fontsize=6.2, color=DIM, ha="left", va="center", zorder=8,
        )

    # Bottom validation ribbon inside Stage 2
    val_y = 43.1
    val_h = 3.7
    canvas.add_patch(
        FancyBboxPatch(
            (tr_x, val_y), tr_w, val_h,
            boxstyle="round,pad=0,rounding_size=0.9",
            fc=tint(TEAL, 0.13), ec="none", zorder=5,
        )
    )
    canvas.text(
        s2_x + s2_w / 2.0, val_y + val_h / 2.0 + 0.05,
        "Evaluated on withheld genera, orders & clades",
        fontsize=6.25, style="italic", color=INK, ha="center", va="center", zorder=8,
    )

    # Connector Arrow 2 -> 3
    _draw_flow_arrow(canvas, 122.3, 125.7, y0 + h_card * 0.53, color=RUST)

    # STAGE 3: Predictions & new biology (x = 126.4..177.4, w = 51.0)
    s3_x, s3_w = 126.4, 51.0
    _draw_stage_card(
        canvas, s3_x, y0, s3_w, h_card, hdr_h,
        accent=RUST,
        hdr_fc=PEACH,
        body_fc=WHITE,
        border_col=tint(RUST, 0.42),
        border_lw=0.80,
        step_num="3",
        title="Predictions & new biology",
    )

    for yd in (28.8, 38.0):
        canvas.plot([s3_x + 9.2, s3_x + s3_w - 2.0], [yd, yd], color=GRID, lw=0.45, zorder=5)

    # Icon 3.1: Mini error-reduction benchmark bars (previews Panel b!)
    ix3 = s3_x + 2.0
    iy3_1 = r_ys[0]
    x_zero = ix3 + 1.0
    canvas.plot([x_zero, x_zero], [iy3_1 - 2.4, iy3_1 + 2.4], color=INK, lw=0.65, zorder=7)
    mini_bars = [
        (iy3_1 - 1.85, 0.7, DIM),
        (iy3_1 - 0.60, 4.6, TEAL),
        (iy3_1 + 0.65, 3.6, PURPLE),
        (iy3_1 + 1.90, 2.2, BLUE),
    ]
    for by_m, bw_m, bc_m in mini_bars:
        canvas.add_patch(Rectangle((x_zero, by_m - 0.36), bw_m, 0.72, fc=bc_m, ec="none", zorder=8))

    canvas.text(
        s3_x + 9.4, r_ys[0] - 1.45, "Error reduction vs. phylogeny",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s3_x + 9.4, r_ys[0] + 1.55, "Measured directly in panel b",
        fontsize=6.2, fontweight="bold", color=TEAL, ha="left", va="center", zorder=8,
    )

    # Icon 3.2: Forecast unstudied species (observed solid dots -> predicted open rings)
    iy3_2 = r_ys[1]
    obs_pts = [(ix3 + 1.0, iy3_2 - 1.3), (ix3 + 1.2, iy3_2 + 1.2), (ix3 + 2.8, iy3_2)]
    pred_pts = [(ix3 + 4.8, iy3_2 - 1.7), (ix3 + 5.3, iy3_2 + 0.1), (ix3 + 4.4, iy3_2 + 1.7)]
    for (ox, oy), (px, py) in zip(obs_pts, pred_pts):
        canvas.plot([ox, px], [oy, py], color=tint(TEAL, 0.45), lw=0.65, ls="--", zorder=6)
    for ox, oy in obs_pts:
        canvas.add_patch(Circle((ox, oy), radius=0.62, fc=BLUE, ec=WHITE, lw=0.35, zorder=8))
    for px, py in pred_pts:
        canvas.add_patch(Circle((px, py), radius=0.68, fc=tint(TEAL, 0.22), ec=TEAL, lw=0.8, zorder=8))

    canvas.text(
        s3_x + 9.4, r_ys[1] - 1.45, "Predict unexamined species",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s3_x + 9.4, r_ys[1] + 1.55, "387 unexamined mammals",
        fontsize=6.2, color=DIM, ha="left", va="center", zorder=8,
    )

    # Icon 3.3: Residual outlier discovery (fitted line + glowing rust outlier residual)
    iy3_3 = r_ys[2]
    canvas.plot([ix3 + 0.2, ix3 + 5.7], [iy3_3 + 1.9, iy3_3 - 1.9], color=DIM, lw=0.85, zorder=6)
    for dx, dy in ((0.9, 1.35), (2.4, 0.35), (4.6, -1.15)):
        canvas.add_patch(Circle((ix3 + dx, iy3_3 + dy), radius=0.48, fc=TEAL, ec=WHITE, lw=0.3, zorder=7))
    # Prominent outlier square with vertical residual line
    out_x, out_y_line, out_y_pt = ix3 + 3.5, iy3_3 - 0.35, iy3_3 + 1.85
    canvas.plot([out_x, out_x], [out_y_line, out_y_pt], color=RUST, lw=0.85, ls="--", zorder=7)
    canvas.add_patch(
        Rectangle((out_x - 0.62, out_y_pt - 0.62), 1.24, 1.24, fc=PEACH, ec=RUST, lw=0.9, zorder=8)
    )

    canvas.text(
        s3_x + 9.4, r_ys[2] - 1.45, "Diagnose model failures",
        fontsize=6.4, fontweight="bold", color=INK, ha="left", va="center", zorder=8,
    )
    canvas.text(
        s3_x + 9.4, r_ys[2] + 1.55, "Shark V2R, TRPC2 & smooth fish",
        fontsize=6.2, color=RUST, ha="left", va="center", zorder=8,
    )


def main() -> None:
    init_style("fig2")

    panel = load_clean_panel(ROOT, include_sequence=False, verify_checksums=True)
    ta_dir = ROOT / "results" / "scaling"
    ta = json.loads((ta_dir / "report.json").read_text())
    ps = pd.read_csv(ta_dir / "pareto_summary.csv")
    lev = pd.read_csv(ta_dir / "leverage_and_residuals.csv")
    eco = pd.read_csv(ta_dir / "ecology_clean_audit.csv")
    oec = pd.read_csv(ta_dir / "observed_ecology_contrasts.csv")
    fhp = pd.read_csv(ta_dir / "fish_hurdle_predictions.csv")

    assert (oec["provenance"] == "observed").all()
    assert_observed_only("observed", "Fig2h ecological contrasts")

    fig, canvas = new_figure(W_MM, H_MM, dpi=300)

    # ROW 1 (y = 2.5..49.5): Panel a (vivid vector schematic of final model)
    draw_panel_a_schematic(canvas)

    hrule(canvas, 50.8)

    # Row 2 (y = 53.4..106.5): Panel b and Panel c
    panel_head(
        canvas, 2.0, 53.4, "b",
        "Prediction gain across ecological and anatomical traits",
        "Held-out error reduction vs. phylogeny alone (from panel a)",
    )

    # Pull exact verified values from ecology_clean_audit.csv & pareto_summary.csv
    e_all = eco[
        (eco["model"] == "KernelBank_Tree_plus_v2_Clean_Tabular")
        & (eco["busco_filter"] == "All_in_tree")
    ].iloc[0]
    e_b85 = eco[
        (eco["model"] == "KernelBank_Tree_plus_v2_Clean_Tabular")
        & (eco["busco_filter"] == "BUSCO>=0.85_in_tree")
    ].iloc[0]

    def get_ps(ep: str, mid: str) -> pd.Series:
        return ps[(ps["endpoint"] == ep) & (ps["model_id"] == mid)].iloc[0]

    v_turb = float(get_ps("mammal_turbinals_bm", "L1_Hurdle_PGLS_OR")["LOOO_MSE_red_vs_tree"])
    v_endo = float(get_ps("mammal_endocast", "L1_PGLS_OR")["LOOO_MSE_red_vs_tree"])
    v_fish = float(get_ps("fish_folds", "L1_PGLS_OR_OLR")["BUSCO85_MSE_red_vs_tree"])
    v_bird = float(get_ps("bird_bulb", "L1_PGLS_OR")["LOOO_MSE_red_vs_tree"])

    rows_b = [
        (
            "8 traits (all species)",
            float(e_all["gain_vs_tree_pct"]),
            (float(e_all["genus_ci95_lo"]), float(e_all["genus_ci95_hi"])),
            DIM,
            f"+{e_all['gain_vs_tree_pct']:.1f}% (P = {e_all['p_genus_one_sided']:.2f})",
            False,
        ),
        (
            "8 traits (BUSCO ≥ 85%)",
            float(e_b85["gain_vs_tree_pct"]),
            (float(e_b85["genus_ci95_lo"]), float(e_b85["genus_ci95_hi"])),
            DIM,
            f"+{e_b85['gain_vs_tree_pct']:.1f}% (P = {e_b85['p_genus_one_sided']:.2f})",
            False,
        ),
        (
            "Mammal ethmoturbinals",
            v_turb,
            None,
            TEAL,
            f"+{v_turb:.0f}%",
            True,
        ),
        (
            "Mammal bulb endocast",
            v_endo,
            None,
            PURPLE,
            f"+{v_endo:.0f}%",
            True,
        ),
        (
            "Fish lamellae (BUSCO ≥ 85%)",
            v_fish,
            None,
            BLUE,
            f"+{v_fish:.0f}%",
            True,
        ),
        (
            "Avian bulb (null)",
            v_bird,
            None,
            RUST,
            f"−{abs(v_bird):.1f}% (null)",
            False,
        ),
    ]

    y_ax_b_top, h_ax_b = 63.8, 34.0
    ax_b = mm_ax(fig, 37.5, y_ax_b_top, 50.5, h_ax_b, W_MM, H_MM, zorder=5)
    ax_b.patch.set_alpha(0.0)
    style_ax(ax_b, grid_axis="x")
    ax_b.spines["left"].set_visible(False)

    y_pos_b = [0.0, 1.0, 2.38, 3.38, 4.38, 5.38]
    y_min_b, y_max_b = -0.62, 6.02

    def data_y_to_mm_b(yv: float) -> float:
        return y_ax_b_top + (yv - y_min_b) / (y_max_b - y_min_b) * h_ax_b

    y_eco_top = data_y_to_mm_b(-0.52)
    y_eco_bot = data_y_to_mm_b(1.52)
    canvas.add_patch(Rectangle((2.0, y_eco_top), 86.2, y_eco_bot - y_eco_top, fc=STRIPE, ec="none", zorder=2))

    y_div_mm = data_y_to_mm_b(1.70)
    canvas.plot([2.0, 88.2], [y_div_mm, y_div_mm], color=GRID, lw=0.7, zorder=3)

    for yv_s in (2.38, 4.38):
        yt = data_y_to_mm_b(yv_s - 0.48)
        yb = data_y_to_mm_b(yv_s + 0.48)
        canvas.add_patch(Rectangle((2.0, yt), 86.2, yb - yt, fc=tint(PALE_TEAL, 0.55), ec="none", zorder=2))

    ax_b.axvline(0.0, color=INK, lw=0.8, zorder=4)

    for (lbl, val, ci, col, txt, is_bold), yp in zip(rows_b, y_pos_b):
        if ci is not None:
            ax_b.barh(yp, val, height=0.46, color=tint(col, 0.35), edgecolor="none", zorder=3)
            ax_b.plot([ci[0], ci[1]], [yp, yp], color=DIM, lw=1.25, zorder=5)
            ax_b.scatter(val, yp, s=22, color=WHITE, edgecolor=INK, lw=1.0, zorder=6)
            tx = max(ci[1], val) + 2.8
        else:
            bar_col = col if val > 0 else tint(col, 0.55)
            ax_b.barh(yp, val, height=0.56, color=bar_col, edgecolor="none", zorder=4)
            tx = max(val, 0.0) + 2.6

        ax_b.text(
            tx, yp, txt,
            ha="left", va="center", fontsize=6.55,
            fontweight="bold" if is_bold else "normal",
            color=col if val > 10 else DIM, zorder=7,
        )
        canvas.text(
            36.2, data_y_to_mm_b(yp), lbl,
            ha="right", va="center", fontsize=6.55,
            fontweight="bold" if is_bold else "normal",
            color=INK if is_bold else DIM, zorder=10,
        )

    ax_b.set_xlim(-10.0, 100.0)
    ax_b.set_ylim(y_max_b, y_min_b)
    ax_b.set_yticks([])
    ax_b.set_xticks([0, 25, 50, 75])
    ax_b.set_xticklabels(["0%", "+25%", "+50%", "+75%"], fontsize=6.55)
    ax_b.set_xlabel("Held-out error reduction vs. phylogeny (%)", fontsize=6.8, labelpad=2.0)

    # Panel c: shaded model comparison table
    panel_head(
        canvas, 92.2, 53.4, "c",
        "Held-out accuracy across five olfactory organs",
        "Held-out genus R² across all five measured organs",
    )

    pan4 = {r["model_id"]: r for r in ta["v2_macro_pan_order4_table"]}

    tbl_rows = [
        (
            "Mammal endocast",
            48,
            float(get_ps("mammal_endocast", "L0_Tree_Size")["LOGO_R2"]),
            float(get_ps("mammal_endocast", "L3_FullClean_Kernel")["LOGO_R2"]),
            float(get_ps("mammal_endocast", "L1_PGLS_OR")["LOGO_R2"]),
            True,
        ),
        (
            "Mammal turbinals",
            54,
            float(get_ps("mammal_turbinals_bm", "L0_Tree_Size")["LOGO_R2"]),
            float(get_ps("mammal_turbinals_bm", "L3_FullClean_Kernel")["LOGO_R2"]),
            float(get_ps("mammal_turbinals_bm", "L1_Hurdle_PGLS_OR")["LOGO_R2"]),
            True,
        ),
        (
            "Fish lamellae",
            98,
            float(get_ps("fish_folds", "L0_Tree_Size")["LOGO_R2"]),
            float(get_ps("fish_folds", "L3_FullClean_Kernel")["LOGO_R2"]),
            float(get_ps("fish_folds", "L1_PGLS_OR_OLR")["LOGO_R2"]),
            True,
        ),
        (
            "Mammal soft bulb",
            25,
            float(get_ps("mammal_bulb", "L0_Tree_Size")["LOGO_R2"]),
            float(get_ps("mammal_bulb", "L3_FullClean_Kernel")["LOGO_R2"]),
            float(get_ps("mammal_bulb", "L1_PGLS_OLR")["LOGO_R2"]),
            True,
        ),
        (
            "Avian bulb (null)",
            38,
            float(get_ps("bird_bulb", "L0_Tree_Size")["LOGO_R2"]),
            float(get_ps("bird_bulb", "L3_FullClean_Kernel")["LOGO_R2"]),
            float(get_ps("bird_bulb", "L1_PGLS_OR")["LOGO_R2"]),
            False,
        ),
    ]

    x_org = 93.4
    x_n = 125.6
    col_xs = [128.6, 144.8, 161.0]
    col_ws = [15.2, 15.2, 16.6]

    y_hdr = 65.8
    canvas.text(x_org, y_hdr, "Organ", fontsize=6.6, fontweight="bold", color=INK, ha="left", va="center", zorder=12)
    canvas.text(x_n, y_hdr, "n", fontsize=6.6, fontweight="bold", color=INK, ha="right", va="center", zorder=12)
    hdr_labels = ["Phylogeny\n+ size", "All 156\nfeatures", "Pathway OR\n/ hurdle"]
    for cx, cw, hlbl, is_win_col in zip(col_xs, col_ws, hdr_labels, [False, False, True]):
        canvas.text(
            cx + cw / 2.0, y_hdr, hlbl,
            fontsize=6.45, fontweight="bold",
            color=TEAL if is_win_col else INK,
            ha="center", va="center", linespacing=1.08, zorder=12,
        )
    canvas.plot([93.0, 177.8], [69.4, 69.4], color=GRID, lw=0.8, zorder=5)

    y_row_centers = [72.2, 76.9, 81.6, 86.3, 91.0]
    cell_h = 3.9
    for idx_r, (org_name, n_val, v0, v156, vsp, sp_wins) in enumerate(tbl_rows):
        yc = y_row_centers[idx_r]
        if idx_r % 2 == 1:
            canvas.add_patch(Rectangle((93.0, yc - 2.3), 84.8, 4.6, fc=STRIPE, ec="none", zorder=2))
        canvas.text(x_org, yc, org_name, fontsize=6.55, color=INK, ha="left", va="center", zorder=12)
        canvas.text(x_n, yc, f"{n_val}", fontsize=6.55, color=DIM, ha="right", va="center", zorder=12)

        vals = [v0, v156, vsp]
        for j, (cx, cw, v) in enumerate(zip(col_xs, col_ws, vals)):
            if j == 2:
                fc = tint(TEAL, 0.24 if sp_wins else 0.10) if sp_wins else PALE_TEAL
            else:
                fc = tint(TEAL, 0.08 + 0.14 * max(0.0, min(1.0, v))) if v >= 0.45 else tint(RUST, 0.07)
            canvas.add_patch(
                Rectangle((cx, yc - cell_h / 2.0), cw, cell_h, fc=fc, ec=WHITE, lw=0.6, zorder=4)
            )
            canvas.text(
                cx + cw / 2.0, yc, f"{v:.2f}",
                fontsize=6.65,
                fontweight="bold" if (j == 2 and sp_wins) else "normal",
                color=INK if (j == 2 and sp_wins) else DIM if j < 2 else INK,
                ha="center", va="center", zorder=12,
            )

    canvas.plot([93.0, 177.8], [94.0, 94.0], color=DIM, lw=0.7, zorder=6)
    y_sum = 97.6
    canvas.add_patch(Rectangle((93.0, y_sum - 2.85), 84.8, 5.7, fc=PEACH, ec="none", zorder=2))
    canvas.text(
        x_org, y_sum, "Multi-order mean\n(held-out order, 4 organs)",
        fontsize=6.25, fontweight="bold", color=INK, ha="left", va="center", linespacing=1.10, zorder=12,
    )
    sum_vals = [
        float(pan4["L0_Tree_Size"]["LOOO_R2"]),
        float(pan4["L3_FullClean_Kernel"]["LOOO_R2"]),
        float(pan4["L1_PGLS_OR_OLR"]["LOOO_R2"]),
    ]
    for j, (cx, cw, sv) in enumerate(zip(col_xs, col_ws, sum_vals)):
        if j == 2:
            canvas.add_patch(
                Rectangle((cx, y_sum - 2.15), cw, 4.3, fc=tint(TEAL, 0.30), ec=WHITE, lw=0.6, zorder=4)
            )
        canvas.text(
            cx + cw / 2.0, y_sum, f"{sv:.2f}",
            fontsize=6.85,
            fontweight="bold" if j == 2 else "normal",
            color=TEAL if j == 2 else INK,
            ha="center", va="center", zorder=12,
        )

    panel_note(
        canvas, 93.4, 102.0,
        "Hurdle for turbinals; OR + total receptors for fish; total receptors for soft bulb.",
        color=MUTED, fontsize=6.2,
    )

    hrule(canvas, 107.6)

    # Row 3 (y = 110.2..168.5): Panels d, e, f scaling scatters
    y_row3_head = 110.2
    y_row3_ax = 122.0
    h_row3_ax = 34.2

    # --- Panel d: Ethmoturbinal count (mammals; n = 54, 12 orders) ---
    panel_head(
        canvas, 2.0, y_row3_head, "d",
        "Ethmoturbinal count (mammals)",
        r"54 species, 12 orders; $\beta$ = +0.99, P = 2.1×$10^{-15}$",
    )

    sub_mt = lev[lev["endpoint"] == "mammal_turbinals_bm"].copy().reset_index(drop=True)
    assert len(sub_mt) == 54 and sub_mt["in_tree"].all()
    idx_mt = panel.species_indices(sub_mt["species"].tolist())
    C_mt = panel.get_tree_submatrix(idx_mt, require_in_tree=True)
    y_mt = sub_mt["y_obs"].to_numpy(float)
    xsz_mt = sub_mt["x_cov"].to_numpy(float)
    xor_mt = np.log1p(sub_mt["OR"].to_numpy(float))
    xsz_mt_med = float(np.median(xsz_mt))
    lam_mt, b_mt, cov_mt = fit_reml_pgls(
        C_mt, y_mt, np.column_stack([np.ones(len(y_mt)), xsz_mt, xor_mt])
    )
    y_adj_mt = y_mt - b_mt[1] * (xsz_mt - xsz_mt_med)
    pos_mt = y_mt > 0.0
    assert int((~pos_mt).sum()) == 9 and int(pos_mt.sum()) == 45
    _, b_mt_pos, _ = fit_reml_pgls(
        C_mt[np.ix_(pos_mt, pos_mt)],
        y_mt[pos_mt],
        np.column_stack([np.ones(pos_mt.sum()), xsz_mt[pos_mt], xor_mt[pos_mt]]),
    )

    ax_d = mm_ax(fig, 11.5, y_row3_ax, 45.8, h_row3_ax, W_MM, H_MM)
    style_ax(ax_d, grid_axis="y")
    xlim_d = (2.82, 8.08)
    ylim_d = (-0.65, 4.38)

    ax_d.axvspan(xlim_d[0], 4.26, color=PEACH, alpha=0.88, zorder=0)
    ax_d.axvline(4.26, color=RUST, ls=":", lw=0.75, alpha=0.7, zorder=1)
    ax_d.axhline(0.0, color=GRID, lw=0.7, zorder=1)

    xg_d = np.linspace(3.25, 7.88, 120)
    mu_d, lo_d, hi_d = pgls_slope_band(xg_d, xor_mt, xsz_mt_med, b_mt, cov_mt, C_mt, lam_mt)
    ax_d.fill_between(xg_d, lo_d, hi_d, color=tint(TEAL, 0.20), lw=0, zorder=2)
    ax_d.plot(xg_d, mu_d, color=TEAL, lw=1.7, zorder=3)

    xg_dp = np.linspace(4.75, 7.88, 80)
    mu_dp = b_mt_pos[0] + b_mt_pos[1] * xsz_mt_med + b_mt_pos[2] * xg_dp
    ax_d.plot(xg_dp, mu_dp, color=DIM, lw=1.25, ls="--", zorder=3)

    ax_d.scatter(
        xor_mt[pos_mt], y_adj_mt[pos_mt],
        s=20, marker="o", color=TEAL, alpha=0.85, edgecolor=WHITE, lw=0.45, zorder=4,
    )
    ax_d.scatter(
        xor_mt[~pos_mt], y_adj_mt[~pos_mt],
        s=22, marker="s", facecolors=PEACH, edgecolors=RUST, lw=0.95, zorder=5,
    )

    flag_d = [
        ("Monodon_monoceros", "M. monoceros", (4.55, -0.34), "left", RUST),
        ("Trichechus_manatus_latirostris", "T. manatus", (5.88, 0.96), "center", INK),
        ("Loxodonta_africana", "L. africana", (7.38, 1.98), "center", INK),
    ]
    panel.assert_flagship_quality([f[0] for f in flag_d], min_busco=0.90, require_in_tree=True)
    for sp, lbl_s, (tx, ty), ha_s, c_s in flag_d:
        i_s = int(np.flatnonzero(sub_mt["species"] == sp)[0])
        ax_d.annotate(
            lbl_s,
            xy=(xor_mt[i_s], y_adj_mt[i_s]),
            xytext=(tx, ty),
            fontsize=6.25, style="italic",
            fontweight="bold" if c_s == RUST else "normal",
            color=c_s, ha=ha_s, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.55, color=c_s, shrinkA=1.2, shrinkB=2.5),
            zorder=7,
        )

    ax_d.text(
        3.54, 2.84, "9 toothed\nwhales\n0 turbinals\n28–50 ORs",
        ha="center", va="center", fontsize=6.2, color=RUST, fontweight="bold",
        linespacing=1.14, zorder=6,
    )
    r_mt, _ = pearsonr(xor_mt, y_adj_mt)
    r_mt_pos, _ = pearsonr(xor_mt[pos_mt], y_adj_mt[pos_mt])
    canvas.text(
        2.0 + 4.8, y_row3_head + 7.75, f"Pearson $r$ = {r_mt:.2f}",
        fontsize=6.5, color=DIM, ha="left", va="top", zorder=20,
    )

    ax_d.set_xlim(xlim_d)
    ax_d.set_ylim(ylim_d)
    ax_d.set_xticks([np.log1p(30), np.log1p(100), np.log1p(300), np.log1p(1000), np.log1p(2500)])
    ax_d.set_xticklabels(["30", "100", "300", "1k", "2.5k"], fontsize=6.45)
    ax_d.set_yticks([np.log1p(0), np.log1p(3), np.log1p(10), np.log1p(30), np.log1p(60)])
    ax_d.set_yticklabels(["0", "3", "10", "30", "60"], fontsize=6.45)
    ax_d.set_xlabel("Intact OR genes (log scale)", fontsize=6.7, labelpad=1.8)
    ax_d.set_ylabel("Size-adjusted turbinals", fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 2.2, 165.4,
        f"— All 54   -- Excl. whales (45, $r$ = {r_mt_pos:.2f}, P = 1.8×$10^{{-6}}$)",
        color=DIM, fontsize=6.2,
    )

    # --- Panel e: Olfactory bulb endocast (mammals; n = 48, 24 orders) ---
    panel_head(
        canvas, 62.0, y_row3_head, "e",
        "Olfactory bulb endocast (mammals)",
        r"48 species, 24 orders; $\beta$ = +0.65, P = 4.1×$10^{-10}$",
    )

    sub_me = lev[lev["endpoint"] == "mammal_endocast"].copy().reset_index(drop=True)
    assert len(sub_me) == 48 and sub_me["in_tree"].all()
    idx_me = panel.species_indices(sub_me["species"].tolist())
    C_me = panel.get_tree_submatrix(idx_me, require_in_tree=True)
    y_me = sub_me["y_obs"].to_numpy(float)
    xsz_me = sub_me["x_cov"].to_numpy(float)
    xor_me = np.log1p(sub_me["OR"].to_numpy(float))
    xsz_me_med = float(np.median(xsz_me))
    t3_me = np.array([panel.ecology_traits["T3_mammal_foraging"][i] for i in idx_me])
    is_aq_me = t3_me == 0

    lam_me, b_me, cov_me = fit_reml_pgls(
        C_me, y_me, np.column_stack([np.ones(len(y_me)), xsz_me, xor_me])
    )
    y_adj_me = y_me - b_me[1] * (xsz_me - xsz_me_med)

    keep_me = ~sub_me["species"].isin(["Phoca_vitulina", "Loxodonta_africana"]).to_numpy()
    _, b_me_drop, _ = fit_reml_pgls(
        C_me[np.ix_(keep_me, keep_me)],
        y_me[keep_me],
        np.column_stack([np.ones(keep_me.sum()), xsz_me[keep_me], xor_me[keep_me]]),
    )

    ax_e = mm_ax(fig, 73.5, y_row3_ax, 44.0, h_row3_ax, W_MM, H_MM)
    style_ax(ax_e, grid_axis="y")
    xlim_e = (5.78, 8.00)
    ylim_e = (1.42, 3.34)

    xg_e = np.linspace(5.86, 7.88, 120)
    mu_e, lo_e, hi_e = pgls_slope_band(xg_e, xor_me, xsz_me_med, b_me, cov_me, C_me, lam_me)
    ax_e.fill_between(xg_e, lo_e, hi_e, color=tint(PURPLE, 0.20), lw=0, zorder=2)
    ax_e.plot(xg_e, mu_e, color=PURPLE, lw=1.7, zorder=3)

    mu_ed = b_me_drop[0] + b_me_drop[1] * xsz_me_med + b_me_drop[2] * xg_e
    ax_e.plot(xg_e, mu_ed, color=DIM, lw=1.25, ls="--", zorder=3)

    ax_e.scatter(
        xor_me[~is_aq_me], y_adj_me[~is_aq_me],
        s=20, marker="o", color=PURPLE, alpha=0.84, edgecolor=WHITE, lw=0.45, zorder=4,
    )
    ax_e.scatter(
        xor_me[is_aq_me], y_adj_me[is_aq_me],
        s=30, marker="D", color=BLUE, edgecolor=INK, lw=0.75, zorder=5,
    )

    flag_e = [
        ("Loxodonta_africana", "L. africana", (7.28, 3.22), "right", PURPLE),
        ("Trichechus_manatus_latirostris", "T. manatus", (6.72, 1.88), "left", BLUE),
        ("Phoca_vitulina", "P. vitulina", (6.48, 1.56), "left", BLUE),
    ]
    panel.assert_flagship_quality([f[0] for f in flag_e], min_busco=0.90, require_in_tree=True)
    for sp, lbl_s, (tx, ty), ha_s, c_s in flag_e:
        i_s = int(np.flatnonzero(sub_me["species"] == sp)[0])
        ax_e.annotate(
            lbl_s,
            xy=(xor_me[i_s], y_adj_me[i_s]),
            xytext=(tx, ty),
            fontsize=6.25, style="italic",
            fontweight="bold" if c_s == BLUE else "normal",
            color=c_s, ha=ha_s, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.55, color=c_s, shrinkA=1.2, shrinkB=2.5),
            zorder=7,
        )

    ax_e.scatter(5.90, 3.17, s=20, marker="o", color=PURPLE, edgecolor=WHITE, lw=0.4, zorder=6)
    ax_e.text(6.00, 3.17, "Land (45)", fontsize=6.25, color=INK, va="center", ha="left")
    ax_e.scatter(5.90, 2.94, s=24, marker="D", color=BLUE, edgecolor=INK, lw=0.65, zorder=6)
    ax_e.text(6.00, 2.94, "Aquatic (3)", fontsize=6.25, color=BLUE, fontweight="bold", va="center", ha="left")
    r_me, _ = pearsonr(xor_me, y_adj_me)
    canvas.text(
        62.0 + 4.8, y_row3_head + 7.75, f"Pearson $r$ = {r_me:.2f}",
        fontsize=6.5, color=DIM, ha="left", va="top", zorder=20,
    )

    ax_e.set_xlim(xlim_e)
    ax_e.set_ylim(ylim_e)
    ax_e.set_xticks([np.log1p(400), np.log1p(800), np.log1p(1500), np.log1p(2500)])
    ax_e.set_xticklabels(["400", "800", "1.5k", "2.5k"], fontsize=6.45)
    ax_e.set_yticks([np.log10(30), np.log10(100), np.log10(300), np.log10(1000)])
    ax_e.set_yticklabels(["30", "100", "300", "1,000"], fontsize=6.45)
    ax_e.set_xlabel("Intact OR genes (log scale)", fontsize=6.7, labelpad=1.8)
    ax_e.set_ylabel("Size-adjusted volume (mm³)", fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 62.2, 165.4,
        r"-- Excl. Phoca & Loxodonta: $\beta$ = +0.54, P = 2.1×$10^{-6}$",
        color=DIM, fontsize=6.2,
    )

    # --- Panel f: Olfactory bulb volume (birds; n = 38, null control) ---
    panel_head(
        canvas, 122.0, y_row3_head, "f",
        "Olfactory bulb volume (birds)",
        r"38 birds, 12 orders; $\beta$ = +0.02, P = 0.66",
    )

    sub_bb = lev[lev["endpoint"] == "bird_bulb"].copy().reset_index(drop=True)
    assert len(sub_bb) == 38 and sub_bb["in_tree"].all()
    idx_bb = panel.species_indices(sub_bb["species"].tolist())
    C_bb = panel.get_tree_submatrix(idx_bb, require_in_tree=True)
    y_bb = sub_bb["y_obs"].to_numpy(float)
    xsz_bb = sub_bb["x_cov"].to_numpy(float)
    xor_bb = np.log1p(sub_bb["OR"].to_numpy(float))
    xsz_bb_med = float(np.median(xsz_bb))

    lam_bb, b_bb, cov_bb = fit_reml_pgls(
        C_bb, y_bb, np.column_stack([np.ones(len(y_bb)), xsz_bb, xor_bb])
    )
    y_adj_bb = y_bb - b_bb[1] * (xsz_bb - xsz_bb_med)

    ax_f = mm_ax(fig, 133.5, y_row3_ax, 44.0, h_row3_ax, W_MM, H_MM)
    style_ax(ax_f, grid_axis="y")
    xlim_f = (1.95, 6.80)
    ylim_f = (-0.85, 1.78)

    xg_f = np.linspace(2.15, 6.55, 120)
    mu_f, lo_f, hi_f = pgls_slope_band(xg_f, xor_bb, xsz_bb_med, b_bb, cov_bb, C_bb, lam_bb)
    ax_f.fill_between(xg_f, lo_f, hi_f, color=tint(DIM, 0.14), lw=0, zorder=2)
    ax_f.plot(xg_f, mu_f, color=DIM, lw=1.5, ls="--", zorder=3)

    ax_f.scatter(
        xor_bb, y_adj_bb,
        s=20, marker="o", color=AIR_OR, alpha=0.84, edgecolor=WHITE, lw=0.45, zorder=4,
    )

    flag_f = [
        ("Dromaius_novaehollandiae", "D. novaehollandiae", (4.80, 1.56), "right", INK),
        ("Archilochus_colubris", "A. colubris", (6.58, -0.26), "right", INK),
    ]
    panel.assert_flagship_quality([f[0] for f in flag_f], min_busco=0.90, require_in_tree=True)
    for sp, lbl_s, (tx, ty), ha_s, c_s in flag_f:
        i_s = int(np.flatnonzero(sub_bb["species"] == sp)[0])
        ax_f.annotate(
            lbl_s,
            xy=(xor_bb[i_s], y_adj_bb[i_s]),
            xytext=(tx, ty),
            fontsize=6.25, style="italic", color=c_s, ha=ha_s, va="center",
            arrowprops=dict(arrowstyle="-", lw=0.55, color=DIM, shrinkA=1.2, shrinkB=2.5),
            zorder=7,
        )

    r_bb, _ = pearsonr(xor_bb, y_adj_bb)
    canvas.text(
        122.0 + 4.8, y_row3_head + 7.75, f"Pearson $r$ = {r_bb:.2f}",
        fontsize=6.5, color=DIM, ha="left", va="top", zorder=20,
    )

    ax_f.set_xlim(xlim_f)
    ax_f.set_ylim(ylim_f)
    ax_f.set_xticks([np.log1p(10), np.log1p(30), np.log1p(100), np.log1p(300), np.log1p(650)])
    ax_f.set_xticklabels(["10", "30", "100", "300", "650"], fontsize=6.45)
    ax_f.set_yticks([np.log10(0.3), np.log10(1), np.log10(3), np.log10(10), np.log10(30)])
    ax_f.set_yticklabels(["0.3", "1", "3", "10", "30"], fontsize=6.45)
    ax_f.set_xlabel("Intact OR genes (log scale)", fontsize=6.7, labelpad=1.8)
    ax_f.set_ylabel("Size-adjusted volume (mm³)", fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 122.2, 165.4,
        "No OR–bulb scaling across 8–650 avian OR genes",
        color=DIM, fontsize=6.2,
    )

    hrule(canvas, 170.6)

    # ROW 4 (y = 173.2..244.0): Panel g (fish 2-lane split) + Panel h (ecology)
    panel_head(
        canvas, 2.0, 173.2, "g",
        "Smooth zero-fold fishes split into two groups",
        "OR counts separate smooth-epithelium pipefishes from amphibious fishes",
    )

    sub_ff = fhp[
        (fhp["endpoint"] == "fish_folds")
        & (fhp["eval_regime"] == "LOGO")
        & (fhp["model"] == "L1_Hurdle_PGLS_OR")
    ].copy().reset_index(drop=True)
    assert len(sub_ff) == 98
    xor_ff = np.log1p(sub_ff["OR"].to_numpy(float))
    is_pos_ff = sub_ff["is_positive"].to_numpy() == 1
    assert int((~is_pos_ff).sum()) == 11 and int(is_pos_ff.sum()) == 87

    # Top exemplar summary table
    y_ft_hdr = 183.4
    canvas.text(2.5, y_ft_hdr, "Representative group", fontsize=6.45, fontweight="bold", color=INK, ha="left", va="center")
    canvas.text(50.2, y_ft_hdr, "Epithelium", fontsize=6.45, fontweight="bold", color=INK, ha="left", va="center")
    canvas.text(77.0, y_ft_hdr, "Intact ORs", fontsize=6.45, fontweight="bold", color=INK, ha="right", va="center")
    canvas.text(88.0, y_ft_hdr, "Folds", fontsize=6.45, fontweight="bold", color=INK, ha="right", va="center")
    canvas.plot([2.2, 88.2], [185.4, 185.4], color=GRID, lw=0.75)

    fish_ex = [
        ("Pipefishes (Syngnathus, 4 spp.)", "Smooth", "18–35", "0", RUST, PEACH),
        ("Amphibious (Periophth., Monopterus)", "Smooth", "169–178", "0", RUST, PEACH),
        ("Polypterids (Polypterus, Erpetoichthys)", "Multilamellar", "618–655", "150–300", BLUE, STRIPE),
    ]
    for i_ex, (g_lbl, ep_lbl, or_lbl, fd_lbl, col_ex, bg_ex) in enumerate(fish_ex):
        yc = 188.1 + i_ex * 4.35
        canvas.add_patch(Rectangle((2.2, yc - 1.95), 86.0, 3.9, fc=bg_ex, ec="none", zorder=2))
        canvas.text(2.8, yc, g_lbl, fontsize=6.25, color=INK, ha="left", va="center", zorder=10)
        canvas.text(50.2, yc, ep_lbl, fontsize=6.25, color=DIM, ha="left", va="center", zorder=10)
        canvas.text(77.0, yc, or_lbl, fontsize=6.35, fontweight="bold", color=col_ex, ha="right", va="center", zorder=10)
        canvas.text(88.0, yc, fd_lbl, fontsize=6.25, color=INK, ha="right", va="center", zorder=10)

    canvas.text(
        2.5, 201.3,
        "All 98 ray-finned fishes   (vertical black ticks mark group medians)",
        fontsize=6.3, fontweight="bold", color=INK, ha="left", va="center",
    )

    # Bottom 2-lane horizontal dot-strip
    y_ax_g_top, h_ax_g = 204.2, 26.2
    ax_g = mm_ax(fig, 25.5, y_ax_g_top, 62.5, h_ax_g, W_MM, H_MM, zorder=5)
    ax_g.patch.set_alpha(0.0)
    style_ax(ax_g, grid_axis="x")
    ax_g.spines["left"].set_visible(False)

    xlim_g = (2.68, 6.72)
    ylim_g = (-1.04, 1.92)

    def data_y_to_mm_g(yv: float) -> float:
        return y_ax_g_top + (ylim_g[1] - yv) / (ylim_g[1] - ylim_g[0]) * h_ax_g

    y_top_hi, y_top_lo = data_y_to_mm_g(1.62), data_y_to_mm_g(0.54)
    canvas.add_patch(Rectangle((2.2, y_top_hi), 86.0, y_top_lo - y_top_hi, fc=STRIPE, ec="none", zorder=2))
    y_bot_hi, y_bot_lo = data_y_to_mm_g(0.46), data_y_to_mm_g(-0.94)
    canvas.add_patch(Rectangle((2.2, y_bot_hi), 86.0, y_bot_lo - y_bot_hi, fc=PEACH, ec="none", zorder=2))

    med_pos = float(np.median(sub_ff.loc[is_pos_ff, "OR"]))
    med_zer = float(np.median(sub_ff.loc[~is_pos_ff, "OR"]))
    canvas.text(
        24.2, data_y_to_mm_g(1.08), f"Multilamellar\n(n = 87; med {med_pos:.0f})",
        ha="right", va="center", fontsize=6.35, fontweight="bold", color=BLUE, linespacing=1.12, zorder=10,
    )
    canvas.text(
        24.2, data_y_to_mm_g(-0.10), f"Smooth 0-fold\n(n = 11; med {med_zer:.0f})",
        ha="right", va="center", fontsize=6.35, fontweight="bold", color=RUST, linespacing=1.12, zorder=10,
    )

    x_pos = xor_ff[is_pos_ff]
    off_pos = deterministic_swarm(x_pos, radius=0.075, max_off=0.30)
    ax_g.scatter(
        x_pos, 1.08 + off_pos,
        s=16, marker="o", color=BLUE, alpha=0.72, edgecolor=WHITE, lw=0.35, zorder=4,
    )
    ax_g.plot([np.log1p(med_pos), np.log1p(med_pos)], [0.72, 1.44], color=INK, lw=1.65, zorder=6)

    x_zer = xor_ff[~is_pos_ff]
    off_zer = deterministic_swarm(x_zer, radius=0.095, max_off=0.14)
    ax_g.scatter(
        x_zer, 0.02 + off_zer,
        s=25, marker="s", color=RUST, edgecolor=WHITE, lw=0.5, zorder=5,
    )
    ax_g.plot([np.log1p(med_zer), np.log1p(med_zer)], [-0.22, 0.26], color=INK, lw=1.65, zorder=6)

    ax_g.annotate(
        "Pipefishes\n(18–35 ORs)",
        xy=(np.log1p(26.0), -0.06), xytext=(3.18, -0.62),
        ha="center", va="center", fontsize=6.2, fontweight="bold", color=RUST,
        linespacing=1.06,
        arrowprops=dict(arrowstyle="-", lw=0.55, color=RUST), zorder=7,
    )
    ax_g.annotate(
        "Amphibious fishes\n(169–178 ORs)",
        xy=(np.log1p(174.0), -0.04), xytext=(5.58, -0.62),
        ha="center", va="center", fontsize=6.2, fontweight="bold", color=RUST,
        linespacing=1.06,
        arrowprops=dict(arrowstyle="-", lw=0.55, color=RUST), zorder=7,
    )
    ax_g.annotate(
        "Polypterus & Erpetoichthys (618–655)",
        xy=(np.log1p(636.0), 1.15), xytext=(4.80, 1.75),
        ha="center", va="center", fontsize=6.2, style="italic", color=BLUE,
        arrowprops=dict(arrowstyle="-", lw=0.55, color=BLUE), zorder=7,
    )

    ax_g.set_xlim(xlim_g)
    ax_g.set_ylim(ylim_g)
    ax_g.set_yticks([])
    ax_g.set_xticks([np.log1p(20), np.log1p(50), np.log1p(100), np.log1p(200), np.log1p(400), np.log1p(650)])
    ax_g.set_xticklabels(["20", "50", "100", "200", "400", "650"], fontsize=6.45)
    ax_g.set_xlabel("Intact OR genes (log scale)", fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 2.2, 239.4,
        "Pipefishes lost most OR genes, whereas smooth-epithelium mudskippers\n"
        "and swamp eels retain large OR repertoires.",
        color=DIM, fontsize=6.2,
    )

    # PANEL h: Observed ecological shifts (3 real mammalian shifts + 3 nulls)
    panel_head(
        canvas, 92.2, 173.2, "h",
        "Size-adjusted organ shifts across ecological groups",
        "Measured species only; no imputed anatomy",
    )

    y_hleg = 183.4
    canvas.scatter(94.6, y_hleg, s=20, marker="o", color=INK, zorder=10)
    canvas.text(96.8, y_hleg, "Phylogenetic (PGLS)", fontsize=6.25, color=INK, ha="left", va="center")
    canvas.scatter(124.8, y_hleg, s=20, marker="D", facecolors=WHITE, edgecolors=INK, lw=0.9, zorder=10)
    canvas.text(127.0, y_hleg, "Within-order", fontsize=6.25, color=INK, ha="left", va="center")
    canvas.plot([146.8, 150.8], [y_hleg, y_hleg], color=DIM, lw=0.9, ls="--")
    canvas.text(152.2, y_hleg, "1× (no shift)", fontsize=6.25, color=DIM, ha="left", va="center")

    eco_specs = [
        (
            "Aquatic vs. land\n(mammal endocast)",
            "mammal_endocast", "in_tree", "Aquatic_vs_Ground (T3)", 10.0,
            BLUE, "9.6× smaller", r"P = 2.8×$10^{-6}$", True, False,
        ),
        (
            "Aquatic vs. land\n(non-odont. turb.)",
            "mammal_turbinals_bm", "positive_nonOdontocete_in_tree", "Aquatic_vs_Ground (T3)", np.e,
            TEAL, "3.2–4.1× smaller", r"P = 1.7×$10^{-3}$", True, False,
        ),
        (
            "Nocturnal vs. diurnal\n(mammal bulb)",
            "mammal_bulb", "in_tree", "Nocturnal_vs_Diurnal (T4)", 10.0,
            OCHRE, "4.4× larger", r"P = 5.2×$10^{-4}$*", True, True,
        ),
        (
            "Marine vs. freshwater\n(fish folds)",
            "fish_folds", "in_tree", "Marine_Brackish_vs_Fresh (T5)", np.e,
            DIM, "No difference", "P = 0.96", False, False,
        ),
        (
            "Arboreal vs. ground\n(mammal endocast)",
            "mammal_endocast", "in_tree", "Arboreal_vs_Ground (T3)", 10.0,
            DIM, "No within-order", "P = 0.82", False, False,
        ),
        (
            "Perching vs. ground\n(avian bulb)",
            "bird_bulb", "in_tree", "Perching_Aerial_vs_Terr_Aq_Gen", 10.0,
            DIM, "No difference", "P = 0.33", False, False,
        ),
    ]

    y_ax_h_top, h_ax_h = 186.6, 43.8
    ax_h = mm_ax(fig, 120.2, y_ax_h_top, 36.8, h_ax_h, W_MM, H_MM, zorder=5)
    ax_h.patch.set_alpha(0.0)
    style_ax(ax_h, grid_axis="x")
    ax_h.spines["left"].set_visible(False)

    y_pos_h = [0.0, 1.0, 2.0, 3.68, 4.68, 5.68]
    y_min_h, y_max_h = -0.56, 6.24

    def data_y_to_mm_h(yv: float) -> float:
        return y_ax_h_top + (yv - y_min_h) / (y_max_h - y_min_h) * h_ax_h

    for i_h, yp in enumerate(y_pos_h):
        yt = data_y_to_mm_h(yp - 0.45)
        yb = data_y_to_mm_h(yp + 0.45)
        if i_h < 3:
            fc = PALE_TEAL if i_h % 2 == 0 else tint(PALE_TEAL, 0.45)
        else:
            fc = STRIPE if i_h % 2 == 1 else WHITE
        if fc != WHITE:
            canvas.add_patch(Rectangle((93.0, yt), 85.0, yb - yt, fc=fc, ec="none", zorder=2))

    y_hdiv = data_y_to_mm_h(2.62)
    canvas.plot([93.0, 178.0], [y_hdiv, y_hdiv], color=GRID, lw=0.8, zorder=3)
    canvas.text(
        93.6, data_y_to_mm_h(2.94), "Null ecological controls",
        fontsize=6.2, style="italic", color=MUTED, ha="left", va="center", zorder=10,
    )

    ax_h.axvline(0.0, color=DIM, ls="--", lw=0.9, zorder=3)

    r_noct_b85 = oec[
        (oec["endpoint"] == "mammal_bulb")
        & (oec["subset"] == "BUSCO85_in_tree")
        & (oec["contrast"] == "Nocturnal_vs_Diurnal (T4)")
    ].iloc[0]

    for (lbl, ep, sub_nm, con_nm, base, col, res_main, res_p, is_sig, use_b85_win), yp in zip(eco_specs, y_pos_h):
        r = oec[(oec["endpoint"] == ep) & (oec["subset"] == sub_nm) & (oec["contrast"] == con_nm)].iloc[0]
        assert r["provenance"] == "observed"
        scale = 1.0 if base == 10.0 else 1.0 / np.log(10.0)
        bp, sep = float(r["pgls_beta"]) * scale, float(r["pgls_se"]) * scale
        if use_b85_win:
            bw = float(r_noct_b85["within_order_beta"]) * scale
            sew = float(r_noct_b85["within_order_se"]) * scale
        else:
            bw, sew = float(r["within_order_beta"]) * scale, float(r["within_order_se"]) * scale

        ax_h.plot([bp - 1.96 * sep, bp + 1.96 * sep], [yp - 0.14, yp - 0.14], color=col, lw=1.4, zorder=4)
        ax_h.scatter(bp, yp - 0.14, s=22, marker="o", color=col, edgecolor=WHITE, lw=0.4, zorder=5)
        ax_h.plot([bw - 1.96 * sew, bw + 1.96 * sew], [yp + 0.16, yp + 0.16], color=col, lw=0.95, alpha=0.80, zorder=4)
        ax_h.scatter(bw, yp + 0.16, s=18, marker="D", facecolors=WHITE, edgecolors=col, lw=0.85, zorder=5)

        ym_mm = data_y_to_mm_h(yp)
        canvas.text(
            93.6, ym_mm, lbl,
            ha="left", va="center", fontsize=6.25,
            fontweight="bold" if is_sig else "normal",
            color=INK if is_sig else DIM, linespacing=1.08, zorder=10,
        )
        canvas.text(
            177.6, ym_mm - 1.25, res_main,
            ha="right", va="center", fontsize=6.25,
            fontweight="bold" if is_sig else "normal",
            color=col if is_sig else DIM, zorder=10,
        )
        canvas.text(
            177.6, ym_mm + 1.30, res_p,
            ha="right", va="center", fontsize=6.2,
            color=DIM if is_sig else MUTED, zorder=10,
        )

    ax_h.set_xlim(-1.44, 1.44)
    ax_h.set_ylim(y_max_h, y_min_h)
    ax_h.set_yticks([])
    ax_h.set_xticks([-1.0, -0.5229, 0.0, 0.4771, 1.0])
    ax_h.set_xticklabels(["0.1×", "0.3×", "1×", "3×", "10×"], fontsize=6.3)
    ax_h.set_xlabel("Size-adjusted organ ratio (95% CI)", fontsize=6.7, labelpad=1.8)

    panel_note(
        canvas, 93.0, 239.4,
        "*Within-order nocturnal shift in BUSCO ≥ 85% mammals (n = 18);\n"
        "full-sample PGLS (n = 23): 4.4× larger, P = 0.033.",
        color=DIM, fontsize=6.2,
    )

    audit_and_save(
        fig,
        "Fig2",
        checks={
            "n_panels": 8,
            "n_turbinals": int(len(sub_mt)),
            "n_endocast": int(len(sub_me)),
            "n_birds": int(len(sub_bb)),
            "n_fish": int(len(sub_ff)),
            "n_fish_zero": int((~is_pos_ff).sum()),
            "eco_all_gain_pct": round(float(e_all["gain_vs_tree_pct"]), 3),
            "eco_b85_gain_pct": round(float(e_b85["gain_vs_tree_pct"]), 3),
            "turb_looo_red_pct": round(v_turb, 2),
            "endo_looo_red_pct": round(v_endo, 2),
            "fish_b85_red_pct": round(v_fish, 2),
            "bird_looo_red_pct": round(v_bird, 2),
        },
        min_pt=6.2,
        strict=True,
    )


if __name__ == "__main__":
    main()
