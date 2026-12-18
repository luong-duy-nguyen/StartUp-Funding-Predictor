"""Shared chart style so every figure in the project looks the same."""
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED = "#191919", "#666666"


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 10,
    })


def money(x, _pos=None):
    """Format dollars as $1.2M / $350K for axis labels."""
    if x >= 1e9:
        return f"${x/1e9:.1f}B"
    if x >= 1e6:
        return f"${x/1e6:.1f}M"
    if x >= 1e3:
        return f"${x/1e3:.0f}K"
    return f"${x:.0f}"


def hbar(ax, series, title, xlabel, color=BLUE, fmt=money, highlight=None):
    """Sorted horizontal bar chart with a value label at the end of each bar."""
    s = series.sort_values()
    colors = [ORANGE if highlight is not None and i == highlight else color for i in s.index]
    ax.barh(s.index.astype(str), s.values, color=colors, height=0.6)
    for y, v in enumerate(s.values):
        ax.text(v, y, " " + fmt(v), va="center", fontsize=8, color=TEXT)
    ax.set_title(title, loc="left")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(fmt))
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)
    return ax
