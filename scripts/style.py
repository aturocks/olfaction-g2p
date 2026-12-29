"""Shared plotting style, color definitions, layout helpers, and overlap checks."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "figures"
FONTS_DIR = ASSETS_DIR / "fonts"

# Core figure colors
INK = "#122B39"
DIM = "#435865"
MUTED = "#6E818C"
GRID = "#D5E0E5"
STRIPE = "#F4F6F8"
PEACH = "#FEF1DB"
PALE_TEAL = "#E9F2F4"
WHITE = "#FFFFFF"

TEAL = "#007E72"
RUST = "#BC4724"
BLUE = "#336F96"
PURPLE = "#7856A2"
GOLD = "#E7A433"

# Seven chemoreceptor family colors
AIR_OR = "#D55E00"
AQ_OR = "#0072B2"
V2R_COL = "#007E72"
TAAR_COL = "#CC79A7"
V1R_COL = "#7856A2"
T1R_COL = "#56B4E9"
T2R_COL = "#4E6272"

# Four olfactory family colors
FAM4 = {
    "OR": RUST,
    "TAAR": GOLD,
    "V1R": PURPLE,
    "V2R": TEAL,
}

PROB_CMAP = LinearSegmentedColormap.from_list(
    "prob_teal", ["#F2F6F7", "#ABDDD2", "#318D85", "#00534E"]
)

_BAD_LABEL_RE = re.compile(r"\b(?:NaN|TODO|TBD)\b")


def tint(hex_col: str, frac: float = 0.20) -> tuple[float, float, float]:
    """Blend hex color toward white (frac=0 -> white, frac=1 -> full color)."""
    r, g, b = to_rgb(hex_col)
    return (1.0 - frac * (1.0 - r), 1.0 - frac * (1.0 - g), 1.0 - frac * (1.0 - b))


def init_style(hashsalt: str = "olfaction-g2p") -> None:
    """Load bundled Liberation Sans fonts and set matplotlib defaults."""
    fm.fontManager.ttflist[:] = [
        f for f in fm.fontManager.ttflist if f.name != "Liberation Sans"
    ]
    for ttf in sorted(FONTS_DIR.glob("*.ttf")):
        fm.fontManager.addfont(str(ttf))
    fm.findfont("Liberation Sans", fallback_to_default=False)

    mpl.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "font.sans-serif": ["Liberation Sans"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": hashsalt,
            "axes.unicode_minus": True,
            "figure.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "figure.autolayout": False,
            "figure.constrained_layout.use": False,
            "axes.edgecolor": DIM,
            "axes.linewidth": 0.65,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "xtick.color": DIM,
            "ytick.color": DIM,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.4,
            "ytick.major.size": 2.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.labelsize": 7.2,
            "font.size": 7.0,
        }
    )


def new_figure(w_mm: float = 180.0, h_mm: float = 229.0, dpi: int = 300) -> tuple[plt.Figure, plt.Axes]:
    """Create a 180-mm figure with a full-page millimetre coordinate overlay."""
    fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4), dpi=dpi, facecolor=WHITE)
    canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    canvas.set_xlim(0.0, w_mm)
    canvas.set_ylim(h_mm, 0.0)
    canvas.axis("off")
    canvas.set_zorder(1)
    return fig, canvas


def mm_ax(
    fig: plt.Figure,
    x_mm: float,
    y_top_mm: float,
    w_mm: float,
    h_mm: float,
    w_total_mm: float = 180.0,
    h_total_mm: float = 229.0,
    zorder: int = 5,
    **kwargs,
) -> plt.Axes:
    """Add an axes box positioned in millimetres from the upper-left corner."""
    ax = fig.add_axes(
        [
            x_mm / w_total_mm,
            (h_total_mm - y_top_mm - h_mm) / h_total_mm,
            w_mm / w_total_mm,
            h_mm / h_total_mm,
        ],
        **kwargs,
    )
    ax.set_zorder(zorder)
    return ax


def style_ax(ax: plt.Axes, grid_axis: str | None = None) -> None:
    """Apply standard axis spine, tick, and grid formatting."""
    ax.set_facecolor(WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DIM)
    ax.spines["bottom"].set_color(DIM)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    ax.tick_params(colors=DIM, labelsize=6.8, length=2.4, width=0.6, pad=2.0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.45, linestyle="-", alpha=0.85)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def panel_head(
    canvas: plt.Axes,
    x_mm: float,
    y_mm: float,
    letter: str,
    title: str,
    subtitle: str | None = None,
) -> None:
    """Draw bold panel letter, title, and optional subtitle in mm coordinates."""
    canvas.text(
        x_mm, y_mm, letter,
        fontsize=10.4, fontweight="bold", color=INK, ha="left", va="top", zorder=20,
    )
    canvas.text(
        x_mm + 4.8, y_mm + 0.35, title,
        fontsize=8.35, fontweight="bold", color=INK, ha="left", va="top", zorder=20,
    )
    if subtitle:
        canvas.text(
            x_mm + 4.8, y_mm + 4.35, subtitle,
            fontsize=6.65, color=DIM, ha="left", va="top", zorder=20,
        )


def panel_note(
    canvas: plt.Axes,
    x_mm: float,
    y_mm: float,
    text: str,
    color: str = DIM,
    ha: str = "left",
    fontsize: float = 6.55,
    bold: bool = False,
) -> None:
    """Place a single-line footer or annotation in mm coordinates."""
    canvas.text(
        x_mm, y_mm, text,
        fontsize=fontsize, color=color, ha=ha, va="top",
        fontweight="bold" if bold else "normal", zorder=20,
    )


def hrule(
    canvas: plt.Axes,
    y_mm: float,
    x0: float = 2.0,
    x1: float = 178.0,
    color: str = GRID,
    lw: float = 0.65,
) -> None:
    """Draw a horizontal row divider."""
    canvas.plot([x0, x1], [y_mm, y_mm], color=color, lw=lw, zorder=2, solid_capstyle="butt")


def prob_cell(
    canvas: plt.Axes,
    x_mm: float,
    y_center_mm: float,
    w_mm: float,
    h_mm: float,
    val: float,
    label_txt: str | None = None,
    fontsize: float = 6.9,
) -> None:
    """Draw a shaded probability cell with value label."""
    v = max(0.0, min(1.0, float(val)))
    canvas.add_patch(
        Rectangle((x_mm, y_center_mm - h_mm / 2.0), w_mm, h_mm, fc=PROB_CMAP(v), ec=WHITE, lw=0.5, zorder=4)
    )
    txt = label_txt if label_txt is not None else f"{v:.2f}"
    canvas.text(
        x_mm + w_mm / 2.0, y_center_mm, txt,
        fontsize=fontsize, fontweight="bold",
        color=WHITE if v > 0.56 else INK,
        ha="center", va="center", zorder=12,
    )


def place_asset(
    fig: plt.Figure,
    img_path: Path | str,
    x_mm: float,
    y_top_mm: float,
    w_mm: float,
    h_mm: float,
    w_total_mm: float = 180.0,
    h_total_mm: float = 229.0,
    zorder: int = 3,
) -> plt.Axes:
    """Place a PNG schematic inside an axes box while preserving aspect ratio."""
    im = Image.open(img_path).convert("RGBA")
    ax = mm_ax(fig, x_mm, y_top_mm, w_mm, h_mm, w_total_mm=w_total_mm, h_total_mm=h_total_mm, zorder=zorder)
    ax.imshow(im, interpolation="lanczos", aspect="equal")
    ax.axis("off")
    ax.patch.set_alpha(0.0)
    return ax


def _collect_texts(fig: plt.Figure) -> list[mpl.text.Text]:
    texts: list[mpl.text.Text] = []
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            texts.append(t)
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for t in ax.texts:
            if t.get_visible() and t.get_text().strip():
                texts.append(t)
        if ax.axison:
            for t in (ax.title, ax.xaxis.label, ax.yaxis.label):
                if t.get_visible() and t.get_text().strip():
                    texts.append(t)
            for t in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
                if t.get_visible() and t.get_text().strip():
                    texts.append(t)
            leg = ax.get_legend()
            if leg is not None and leg.get_visible():
                for t in leg.get_texts():
                    if t.get_visible() and t.get_text().strip():
                        texts.append(t)
    return texts


def _check_layout(fig: plt.Figure, dpi: int, min_pt: float) -> dict:
    orig_dpi = fig.dpi
    fig.set_dpi(dpi)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px, fig_h_px = fig.get_size_inches() * dpi
    pad = max(1.0, 0.002 * fig_w_px)

    boxes = []
    clips = []
    bad_labels = []
    tiny = []

    for t in _collect_texts(fig):
        s = t.get_text().strip()
        if _BAD_LABEL_RE.search(s):
            bad_labels.append(s)
        fs = float(t.get_fontsize())
        if fs < min_pt - 1e-6:
            tiny.append((s[:30], round(fs, 2)))
        bb = t.get_window_extent(renderer=renderer)
        if bb.width < 1.0 or bb.height < 1.0:
            continue
        if bb.x0 < pad or bb.y0 < pad or bb.x1 > fig_w_px - pad or bb.y1 > fig_h_px - pad:
            clips.append((s[:36], [round(bb.x0, 1), round(bb.y0, 1), round(bb.x1, 1), round(bb.y1, 1)]))
        boxes.append((bb.x0, bb.y0, bb.x1, bb.y1, s[:36]))

    overlaps = []
    n = len(boxes)
    for i in range(n):
        x0, y0, x1, y1, s1 = boxes[i]
        for j in range(i + 1, n):
            a0, b0, a1, b1, s2 = boxes[j]
            ix = min(x1, a1) - max(x0, a0)
            iy = min(y1, b1) - max(y0, b0)
            if ix > 1.8 and iy > 1.8:
                min_h = min(y1 - y0, b1 - b0)
                min_w = min(x1 - x0, a1 - a0)
                if ix / max(min_w, 1.0) > 0.14 and iy / max(min_h, 1.0) > 0.22:
                    overlaps.append((s1, s2, round(ix, 1), round(iy, 1)))

    fig.set_dpi(orig_dpi)
    return {
        "dpi": dpi,
        "texts": len(boxes),
        "clips": len(clips),
        "clip_details": clips[:10],
        "overlaps": len(overlaps),
        "overlap_details": overlaps[:15],
        "bad_labels": len(bad_labels),
        "bad_label_details": bad_labels[:10],
        "tiny": len(tiny),
        "tiny_details": tiny[:10],
    }


def audit_and_save(
    fig: plt.Figure,
    stem: str,
    checks: dict | None = None,
    min_pt: float = 6.2,
    strict: bool = True,
) -> dict:
    """Check text layout at 300 and 600 DPI, then save PNG, PDF, and SVG."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    a300 = _check_layout(fig, 300, min_pt=min_pt)
    a600 = _check_layout(fig, 600, min_pt=min_pt)
    for rep in (a300, a600):
        print(
            f"[{stem} @ {rep['dpi']}dpi] texts={rep['texts']} | "
            f"clips={rep['clips']} | overlaps={rep['overlaps']} | "
            f"tiny(<{min_pt}pt)={rep['tiny']}"
        )
        if rep["clips"]:
            print("  CLIPS:", rep["clip_details"])
        if rep["overlaps"]:
            print("  OVERLAPS:", rep["overlap_details"])
        if rep["bad_labels"]:
            print("  BAD LABELS:", rep["bad_label_details"])
        if rep["tiny"]:
            print("  TINY:", rep["tiny_details"])

    png_path = OUT_DIR / f"{stem}.png"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    svg_path = OUT_DIR / f"{stem}.svg"

    fig.savefig(png_path, dpi=600, facecolor=WHITE)
    fig.savefig(pdf_path, dpi=600, facecolor=WHITE)
    fig.savefig(svg_path, facecolor=WHITE)

    im = Image.open(png_path).convert("RGB")
    payload = {
        "stem": stem,
        "layout": {"300dpi": a300, "600dpi": a600},
        "png_pixels": list(im.size),
        "checks": checks or {},
    }

    if strict:
        errs = []
        for tag, rep in (("300dpi", a300), ("600dpi", a600)):
            if rep["clips"] > 0:
                errs.append(f"{tag}: {rep['clips']} clips {rep['clip_details']}")
            if rep["overlaps"] > 0:
                errs.append(f"{tag}: {rep['overlaps']} overlaps {rep['overlap_details']}")
            if rep["bad_labels"] > 0:
                errs.append(f"{tag}: {rep['bad_labels']} bad labels {rep['bad_label_details']}")
            if rep["tiny"] > 0:
                errs.append(f"{tag}: {rep['tiny']} tiny {rep['tiny_details']}")
        if errs:
            raise AssertionError(f"{stem} layout check failed:\n" + "\n".join(errs))
    return payload
