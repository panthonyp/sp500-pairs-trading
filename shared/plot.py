"""Shared: plotting style (consistent with the Phase 0 figures).

Axis ticks always use plain numbers (1,000 / 0.5 / $20 / 200M), never scientific notation (10^3, 1e8):
  - linear axes: the rcParams below stop matplotlib from switching to 1e6 notation and "+1e3" offsets
  - log / symlog axes: call no_sci(ax) after plotting
"""
import matplotlib as mpl
import numpy as np
from matplotlib.ticker import (FuncFormatter, LogLocator, MaxNLocator, NullFormatter, NullLocator,
                               ScalarFormatter)

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GRAY, GREEN, PURPLE, RED = "#2a78d6", "#eb6834", "#898781", "#2f9e6b", "#7a5bd6", "#c83a3a"
SERIES = [BLUE, ORANGE, GREEN, PURPLE, RED, GRAY]

mpl.rcParams["axes.formatter.limits"] = (-12, 15)   # linear axes never use 1e6 notation
mpl.rcParams["axes.formatter.useoffset"] = False     # nor offsets like "+1e3"
MINUS = "−"


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plain(x, pos=None):
    """Plain numbers: 1,000,000 / 25 / 2.5 / 0.001."""
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1000:
        s = f"{a:,.0f}"
    elif a >= 1:
        s = f"{a:,.2f}"
    else:
        s = f"{a:.{int(np.ceil(-np.log10(a))) + 1}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return (MINUS if x < 0 else "") + s


def dollars(x, pos=None):
    """Dollar prices: $9.5 / $20 / $1,200."""
    return (MINUS if x < 0 else "") + "$" + plain(abs(x))


def compact(x, pos=None):
    """Large numbers with K / M / B: 200M, 1.5B (for volume)."""
    a = abs(x)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return (MINUS if x < 0 else "") + f"{a / div:,.4g}{suf}"
    return plain(x)


def no_sci(ax, axis="both", fmt=plain):
    """Replace 10^x-style ticks on an axis with plain numbers. Call after the data are plotted and the limits are set.

    Log axes: for a span under 1 order of magnitude, evenly spaced round ticks (0.7, 0.8, 0.9, 1.0);
            1 to 2.5 orders of magnitude, 1-2-(3)-5 ticks (10, 20, 30, 50, 100); wider than that, only powers of 10.
    symlog axes: keep the original tick positions, change only the labels (-0.1, 0, 0.01, 1).
    Linear axes: turn off scientific notation and offsets.
    """
    for name in ("x", "y") if axis == "both" else (axis,):
        ax_ = getattr(ax, f"{name}axis")
        scale = ax_.get_scale()
        use = fmt
        if scale == "log":
            lo, hi = sorted(getattr(ax, f"get_{name}lim")())
            decades = np.log10(hi / lo) if lo > 0 else 9.0
            if decades < 1.0:
                loc = MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10])
                ax_.set_major_locator(loc)
                if use is plain:                      # same number of decimals on every tick: 0.9, 1.0, 1.1
                    t = loc.tick_values(lo, hi)
                    step = np.min(np.diff(t)) if len(t) > 1 else 1.0
                    nd = max(0, int(np.ceil(-np.log10(step) - 1e-9))) if step < 1 else 0
                    use = (lambda v, pos=None, nd=nd: (MINUS if v < 0 else "") + f"{abs(v):,.{nd}f}")
            elif decades < 1.8:
                ax_.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
            elif decades < 2.5:
                ax_.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            else:
                ax_.set_major_locator(LogLocator(base=10, subs=(1,), numticks=7))
            ax_.set_minor_locator(NullLocator())
            ax_.set_major_formatter(FuncFormatter(use))
            ax_.set_minor_formatter(NullFormatter())
        elif scale == "symlog":
            ax_.set_major_formatter(FuncFormatter(fmt))
            ax_.set_minor_formatter(NullFormatter())
        else:
            f = ax_.get_major_formatter()
            if isinstance(f, ScalarFormatter):
                f.set_scientific(False)
                f.set_useOffset(False)
            if fmt is not plain:
                ax_.set_major_formatter(FuncFormatter(fmt))
