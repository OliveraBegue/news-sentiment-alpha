"""One small, consistent matplotlib style for report figures.

Colorblind-safe categorical slots (fixed order, never cycled), recessive grid and axes, and a
deterministic PNG writer (no software/date metadata) so figures only change when data changes.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# Categorical slots, assigned in this order (validated light-mode palette: blue, orange).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK = "#1f1f1e"
MUTED = "#6b6a64"
GRID = "#e4e3dd"
REFERENCE = "#3d3d3a"  # threshold and boundary lines

_RC = {
    "figure.figsize": (8.0, 4.2),
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "svg.hashsalt": "nsa",
}


def style_context():
    """Context manager applying the report style (use around all plotting calls)."""
    return plt.rc_context(_RC)


def save_figure(fig: Figure, path: Path) -> None:
    """Write ``fig`` as PNG without volatile metadata, then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="png", metadata={"Software": None})
    plt.close(fig)
