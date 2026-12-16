"""Shared look of the report's data figures: one seaborn theme, one palette, two small helpers.

    from figstyle import theme, BLUE, ORANGE
    with theme():
        fig, ax = plt.subplots(figsize=(COLW, 1.6))
        ...

The theme is applied inside a context, so figures drawn elsewhere (the poster figures) keep their own settings.
Colours: blue for compression, orange for fine-tuning, aqua for a third series, a neutral grey for the original
model. They are the first three hues of the palette used on the poster, which stay apart for colour-blind readers.
"""
from __future__ import annotations

from contextlib import contextmanager

import matplotlib.pyplot as plt
import seaborn as sns

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#00a383"
INK, MUTED, GRID, NEUTRAL, EDGE = "#1c1c1a", "#6b6b66", "#e9e8e3", "#b4b3ad", "#c9c8c2"
COLW = 3.35   # width of one column of the report, inches


@contextmanager
def theme(size: float = 7.5):
    """seaborn 'whitegrid' at paper size: horizontal hairlines, no top or right spine, markers ringed in white."""
    with plt.rc_context():
        sns.set_theme(context="paper", style="whitegrid", palette=[BLUE, ORANGE, AQUA], rc={
            "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": size, "axes.titlesize": size, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 4,
            "axes.labelsize": size, "xtick.labelsize": size - 0.7, "ytick.labelsize": size - 0.7, "legend.fontsize": size - 1.3,
            "axes.edgecolor": EDGE, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
            "grid.color": GRID, "grid.linewidth": 0.45, "axes.grid.axis": "y", "axes.spines.top": False, "axes.spines.right": False,
            "axes.spines.left": False, "xtick.major.pad": 2, "ytick.major.pad": 1,
            "lines.linewidth": 1.0, "lines.markersize": 3.0, "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.5,
            "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False, "legend.handlelength": 1.6,
            "pdf.fonttype": 42, "savefig.transparent": True})
        yield


def save(fig, path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
