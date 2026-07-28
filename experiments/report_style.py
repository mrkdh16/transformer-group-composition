"""Shared plotting style + SVG plumbing for the HTML report.

Figures are rendered by matplotlib straight to inline SVG rather than to PNG, so
the report is one self-contained file that still scales cleanly. Every colour
matplotlib writes is a *sentinel* from the palette below; after rendering, the
sentinels are rewritten to CSS custom properties, which is what makes a baked
raster-style figure follow the page's light/dark theme.

Palette values are the dataviz reference palette, used unchanged in its
documented slot order (that order is the pre-validated one; the bundled
`validate_palette.js` could not be re-run here -- no JS runtime in this
environment -- so nothing was re-stepped).
"""

from __future__ import annotations

import io
import os
import re

import matplotlib

PNG_DUMP = os.environ.get("REPORT_PNG_DUMP")   # set to a dir to also dump rasters

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- sentinels -> CSS roles ------------------------------------------------
# Light-mode hex is the sentinel matplotlib actually writes; the CSS var carries
# the dark step. Categorical slots are in fixed order and never cycled.
ROLES = {
    "#0b0b0b": ("--text-primary", "#0b0b0b", "#ffffff"),
    "#52514e": ("--text-secondary", "#52514e", "#c3c2b7"),
    "#898781": ("--text-muted", "#898781", "#898781"),
    "#e1e0d9": ("--grid", "#e1e0d9", "#2c2c2a"),
    "#c3c2b7": ("--axis", "#c3c2b7", "#383835"),
    "#2a78d6": ("--series-1", "#2a78d6", "#3987e5"),
    "#eb6834": ("--series-2", "#eb6834", "#d95926"),
    "#1baf7a": ("--series-3", "#1baf7a", "#199e70"),
    "#eda100": ("--series-4", "#eda100", "#c98500"),
    "#e87ba4": ("--series-5", "#e87ba4", "#d55181"),
    "#008300": ("--series-6", "#008300", "#008300"),
    "#d03b3b": ("--status-critical", "#d03b3b", "#d03b3b"),
    "#0ca30c": ("--status-good", "#0ca30c", "#0ca30c"),
}

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CRITICAL, GOOD = "#d03b3b", "#0ca30c"

# Blue sequential ramp, 100 -> 700, for magnitude encodings (heatmaps).
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]


def css_vars() -> tuple[str, str]:
    """(light block, dark block) of custom-property declarations."""
    light = "\n".join(f"  {v[0]}: {v[1]};" for v in ROLES.values())
    dark = "\n".join(f"  {v[0]}: {v[2]};" for v in ROLES.values())
    return light, dark


def apply_rc():
    plt.rcParams.update({
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "savefig.transparent": True,
        "svg.fonttype": "path",          # faithful metrics; still recolourable
        "font.size": 10.5,
        "font.family": "DejaVu Sans",
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.9,           # recessive axes
        "axes.titlecolor": INK,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.titlepad": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,           # hairline grid
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "lines.linewidth": 2.0,          # 2px lines
        "lines.markersize": 5.0,         # >=8px marker diameter
        "lines.solid_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK2,
        "legend.handlelength": 1.6,
        "figure.constrained_layout.use": True,
    })


def despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def logticks(ax, ticks):
    """Explicit major ticks on a log axis, with the minor decade labels off --
    otherwise matplotlib's 2x10^1 / 3x10^1 minors collide with the real ones."""
    ax.set_xscale("log")
    ax.minorticks_off()
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])


_ID = re.compile(r'(\bid="|href="#|url\(#)([^")]+)')


def fig_to_svg(fig, uid: str) -> str:
    """Render to inline SVG: strip the XML preamble, namespace the internal ids
    (several SVGs share one document), and swap sentinel hex for CSS vars."""
    if PNG_DUMP:
        fig.savefig(f"{PNG_DUMP}/{uid}.png", dpi=130, bbox_inches="tight",
                    facecolor="#fcfcfb")
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    svg = buf.getvalue()

    svg = svg[svg.index("<svg"):]
    svg = re.sub(r"<!--.*?-->", "", svg, flags=re.S)
    svg = _ID.sub(lambda m: m.group(1) + uid + "-" + m.group(2), svg)
    svg = re.sub(r'(width|height)="[\d.]+pt"', "", svg, count=2)
    svg = svg.replace("<svg ", '<svg class="fig" ', 1)

    for hexv, (var, _, _) in ROLES.items():
        svg = re.sub(hexv, f"var({var})", svg, flags=re.I)
    return svg
