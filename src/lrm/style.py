"""Shared figure style: one fixed color per language, recessive grid."""
from colorsys import hls_to_rgb
from hashlib import sha256

import matplotlib.pyplot as plt
from matplotlib.colors import to_hex


class _LanguageColors(dict):
    def __missing__(self, lang):
        # Unlike hash(), SHA-256 is stable across processes and independent of input order.
        hue = int.from_bytes(sha256(lang.encode("utf-8")).digest()[:4], "big") / 2**32
        return to_hex(hls_to_rgb(hue, 0.45, 0.65))


# Keep existing assignments explicit so adding a language cannot shift other colors.
COLORS = _LanguageColors({
    "en": "#2a78d6", "zh": "#eb6834", "ja": "#1baf7a", "th": "#eda100",
    "bn": "#e87ba4", "te": "#008300", "sw": "#4a3aa7", "km": "#52514e",
    "fr": "#00a3b4", "de": "#a8323e", "es": "#8c5a2b", "ru": "#6b8e23",
    "ko": "#c23fb5", "ar": "#0f4c81", "el": "#9b9bf0",
})
LANG_ORDER = list(COLORS)
INK, MUTED = "#0b0b0b", "#8a8984"

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 10, "lines.linewidth": 2})


def ordered(langs):
    langs = set(langs)
    return [l for l in LANG_ORDER if l in langs] + sorted(langs.difference(LANG_ORDER))
