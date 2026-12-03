# Shared plot style: one fixed colour and marker per method, used in every figure.

import matplotlib.pyplot as plt

PINK, NAVY, BLUE, GREEN, YELLOW = "#CC76A1", "#3E517A", "#A1CDF4", "#87B38D", "#FAC748"
INK = "#2B2B33"
GREY = "#8C8C96"

METHOD = {
    "Bicubic": {"color": GREY, "marker": "s"},
    "DIP": {"color": NAVY, "marker": "o"},
    "Diffusion": {"color": PINK, "marker": "^"},
    "SwinIR": {"color": BLUE, "marker": "D"},
    "SwinIR (noise-trained)": {"color": GREEN, "marker": "v"},
}

# Training figures colour each run by its setting, so the same setting has the same colour in both.
RUN_COLOUR = {"x8": NAVY, "x16": PINK, "x8 noise": GREEN}


def setup():
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


# Text size for figures drawn at the report's column width, so it prints at its real size.
SMALL = {"font.size": 6.5, "legend.fontsize": 6}


# Iteration ticks written in thousands, to keep narrow panels uncluttered.
def kilo(ax):
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:g}k"))


def method_kw(name, ms=3):
    s = METHOD[name]
    return {"color": s["color"], "marker": s["marker"], "ls": "-", "lw": 1.3, "ms": ms, "label": name}
