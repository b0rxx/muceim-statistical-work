"""Shared matplotlib styling for clean, publication-grade figures (300 DPI)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shared.core.io import ensure_dir

PALETTE = [
    "#1f4e79",
    "#c0392b",
    "#2e7d32",
    "#d97706",
    "#6d28d9",
    "#0e7490",
    "#be185d",
    "#475569",
    "#65a30d",
    "#b45309",
]


def configure_plot_style() -> None:
    """Apply consistent typography, gridlines, and spine styling."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Save figure tightly at 300 DPI and release memory."""
    ensure_dir(path.parent)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
