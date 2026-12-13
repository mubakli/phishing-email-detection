"""One consistent matplotlib style for every figure in the project (slides + report)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical palette (fixed order, never cycled)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY, TEXT, TEXT2 = "#b8b8b8", "#191919", "#666666"
CLASS_COLORS = {0: BLUE, 1: ORANGE}            # legitimate, phishing
CLASS_NAMES_TR = {0: "Meşru", 1: "Phishing / dolandırıcılık"}
MODEL_COLORS = {"tfidf_lr": BLUE, "bilstm": AQUA, "distilbert": VIOLET}


def apply() -> None:
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.labelsize": 11,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2,
    })
