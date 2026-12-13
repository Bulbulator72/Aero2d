"""Recolour embedded Matplotlib figures without changing the plotted data."""
from __future__ import annotations

from weakref import WeakKeyDictionary

import matplotlib as mpl
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_hex, to_rgba
from matplotlib.text import Text

from .gui_theme import DARK


_SERIES = {
    "#1f77b4": "#88baf5",
    "#d62728": "#f49b92",
    "#2ca02c": "#8ecf9e",
    "#9467bd": "#c5a5f1",
    "#ff7f0e": "#f3af7b",
    "#17becf": "#80d9e4",
    "#8c564b": "#d3a28f",
    "#e377c2": "#f2a9df",
    "#1f5fa8": "#8ab8f5",
    "#c92a2a": "#f49b92",
    "#d9480f": "#f3af7b",
    "#0050ff": "#8eb9ff",
    "#2255bb": "#8ab8f5",
}


def _text_colour(colour):
    key = to_hex(colour)
    if key in ("#555555", "#666666", "#999999"):
        return DARK["muted"]
    if key == "#000000":
        return DARK["text"]
    return _SERIES.get(key, colour)


def _line_colour(colour):
    key = to_hex(colour)
    if key in _SERIES:
        return _SERIES[key]
    if key == "#333333":
        return DARK["muted"]
    # Residual curves can be sampled from continuous colormaps. Brighten
    # dark curves for legibility while retaining their hue and transparency.
    r, g, b, alpha = to_rgba(colour)
    light = .2126 * r + .7152 * g + .0722 * b
    if alpha == 0 or light >= .48:
        return colour
    blend = (.48 - light) / (1 - light)
    return (r + blend * (1 - r), g + blend * (1 - g), b + blend * (1 - b), alpha)


def _same_colour(first, second):
    return to_rgba(first) == to_rgba(second)


def _axis_tick_colours(axis, which):
    params = axis.get_tick_params(which)
    tick_colour = params.get("color", mpl.rcParams[f"{axis.axis_name}tick.color"])
    label_colour = params.get("labelcolor", mpl.rcParams[f"{axis.axis_name}tick.labelcolor"])
    return {
        "color": tick_colour,
        "labelcolor": tick_colour if label_colour == "inherit" else label_colour,
        "grid_color": params.get("grid_color", mpl.rcParams["grid.color"]),
    }


class PlotTheme:
    """Track only changed colours, including artists recreated by live plots."""

    def __init__(self):
        self._artists = WeakKeyDictionary()
        self._ticks = WeakKeyDictionary()

    @staticmethod
    def _colour_value(artist, name):
        colour = getattr(artist, f"get_{name}")()
        # Collections keep fixed line colours in a one-element array. Do
        # not iterate colour arrays associated with mesh or field values.
        if hasattr(colour, "ndim") and colour.ndim == 2:
            return tuple(colour[0]) if len(colour) == 1 else None
        return colour

    def _paint(self, artist, name, shade):
        current = self._colour_value(artist, name)
        if current is None:
            return
        previous = self._artists.get(artist, {}).get(name)
        if previous is not None and _same_colour(current, previous[1]):
            return
        target = shade(current) if callable(shade) else shade
        if not _same_colour(current, target):
            getattr(artist, f"set_{name}")(target)
            self._artists.setdefault(artist, {})[name] = (
                current, self._colour_value(artist, name))

    def _paint_ticks(self, axis):
        for which in ("major", "minor"):
            current = _axis_tick_colours(axis, which)
            previous = self._ticks.get(axis, {}).get(which)
            dark = {}
            for name, colour in current.items():
                if previous is not None and _same_colour(colour, previous[1][name]):
                    colour = previous[0][name]
                dark[name] = DARK["grid"] if name == "grid_color" else _text_colour(colour)
            if any(not _same_colour(current[name], colour) for name, colour in dark.items()):
                light = {
                    name: previous[0][name]
                    if previous is not None and _same_colour(colour, previous[1][name]) else colour
                    for name, colour in current.items()
                }
                axis.set_tick_params(which=which, **dark)
                self._ticks.setdefault(axis, {})[which] = (light, dark)

    def _paint_line(self, line):
        self._paint(line, "color", _line_colour)
        if to_hex(line.get_markeredgecolor()) == "#0050ff":
            self._paint(line, "markeredgecolor", _SERIES["#0050ff"])

    def apply_dark(self, figure):
        self._paint(figure, "facecolor", DARK["background"])
        for ax in figure.axes:
            self._paint(ax, "facecolor", DARK["field"])
            for spine in ax.spines.values():
                self._paint(spine, "edgecolor", DARK["border"])
            self._paint_ticks(ax.xaxis)
            self._paint_ticks(ax.yaxis)
            for line in ax.lines:
                self._paint_line(line)
            for collection in ax.collections:
                if isinstance(collection, (LineCollection, PolyCollection)) and collection.get_array() is None:
                    self._paint(collection, "edgecolor", _mesh_edge_colour)
            legend = ax.get_legend()
            if legend is not None:
                self._paint(legend.get_frame(), "facecolor", DARK["surface"])
                self._paint(legend.get_frame(), "edgecolor", DARK["border"])
                for line in legend.get_lines():
                    self._paint_line(line)
        for text in figure.findobj(match=Text):
            self._paint(text, "color", _text_colour)

    def restore(self):
        for artist, properties in list(self._artists.items()):
            for name, (original, applied) in properties.items():
                current = self._colour_value(artist, name)
                if current is not None and _same_colour(current, applied):
                    getattr(artist, f"set_{name}")(original)
        self._artists.clear()
        for axis, groups in list(self._ticks.items()):
            for which, (original, applied) in groups.items():
                current = _axis_tick_colours(axis, which)
                restore = {name: original[name] for name, colour in current.items()
                           if _same_colour(colour, applied[name])}
                if restore:
                    axis.set_tick_params(which=which, **restore)
        self._ticks.clear()


def _mesh_edge_colour(colour):
    key = to_hex(colour)
    if key == "#333333":
        return "#697580"
    return _SERIES.get(key, colour)


class ThemedCanvas(FigureCanvasTkAgg):
    """Set the local palette before the Tk backend renders newly drawn axes."""

    def __init__(self, figure, master=None):
        self._dark = False
        self._plot_theme = PlotTheme()
        super().__init__(figure, master=master)
        self._light_background = self.get_tk_widget().cget("background")

    def set_dark(self, dark):
        if self._dark == bool(dark):
            return
        self._dark = bool(dark)
        self.get_tk_widget().configure(background=DARK["background"] if dark else self._light_background)
        if self.toolbar is not None:
            refresh_icon = getattr(self.toolbar, "_set_image_for_button", None)
            if refresh_icon is not None:
                for button in getattr(self.toolbar, "_buttons", {}).values():
                    refresh_icon(button)
        self.draw_idle()

    def draw(self):
        if self._dark:
            self._plot_theme.apply_dark(self.figure)
        else:
            self._plot_theme.restore()
        super().draw()
