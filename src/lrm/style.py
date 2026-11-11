"""Shared figure style: one fixed color per language, recessive grid."""
import matplotlib.pyplot as plt

LANG_ORDER = ["en", "zh", "ja", "th", "bn", "te", "sw", "km",
              "fr", "de", "es", "ru", "ko", "ar", "el"]  # second row: fixed-48 seed-variability languages
# Fixed categorical order (one color per language, never re-assigned).
COLORS = dict(zip(LANG_ORDER, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#52514e",
                               "#00a3b4", "#a8323e", "#8c5a2b", "#6b8e23", "#c23fb5", "#0f4c81", "#9b9bf0"]))
INK, MUTED = "#0b0b0b", "#8a8984"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 10, "lines.linewidth": 2})


def ordered(langs):
    return [l for l in LANG_ORDER if l in set(langs)]
