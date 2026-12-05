"""Dark colours for the Tk interface, independent of the plot style."""

from weakref import WeakKeyDictionary
import tkinter as tk
from tkinter import ttk


DARK = {
    "background": "#282b30",
    "surface": "#22252a",
    "field": "#1b1e22",
    "text": "#dce1e7",
    "muted": "#aeb8c4",
    "border": "#4a535e",
    "accent": "#8ab8f5",
    "accent_text": "#f1f6fd",
    "danger": "#f49b92",
    "warning": "#e9bd7a",
    "success": "#8ecf9e",
    "grid": "#414953",
}

_SELECTION = "#355477"
_HOVER = "#353d47"
_DISABLED = "#89939e"
_SEMANTIC_COLORS = {
    "#555": DARK["muted"],
    "#666": DARK["muted"],
    "#999": _DISABLED,
    "#1a4f8a": DARK["accent"],
    "#b03a2e": DARK["danger"],
    "#9a5b00": DARK["warning"],
    "#1e7b34": DARK["success"],
}
_LIGHT_SEMANTIC_COLORS = {dark: light for light, dark in reversed(tuple(_SEMANTIC_COLORS.items()))}


def _style_settings():
    bg, surface, field, text, border, accent = (
        DARK[name] for name in ("background", "surface", "field", "text", "border", "accent")
    )
    button_map = {
        "background": [("disabled", bg), ("pressed", _SELECTION), ("active", _HOVER)],
        "foreground": [("disabled", _DISABLED)],
    }
    entry_map = {
        "fieldbackground": [("disabled", bg), ("readonly", field)],
        "foreground": [("disabled", _DISABLED), ("readonly", text)],
        "bordercolor": [("focus", accent)],
    }
    indicator_map = {
        "background": [("active", _HOVER)],
        "foreground": [("disabled", _DISABLED)],
        "indicatorbackground": [("disabled", bg), ("selected", accent)],
        "indicatorforeground": [("disabled", _DISABLED), ("selected", field)],
    }
    indicator = {"configure": {"indicatorbackground": field, "indicatorforeground": text,
                               "upperbordercolor": border, "lowerbordercolor": border},
                 "map": indicator_map}
    return {
        ".": {"configure": {
            "background": bg, "foreground": text, "fieldbackground": field,
            "bordercolor": border, "lightcolor": bg, "darkcolor": bg,
            "troughcolor": field, "selectbackground": _SELECTION,
            "selectforeground": DARK["accent_text"], "insertcolor": text, "arrowcolor": text,
            "focuscolor": accent,
        }},
        "TFrame": {"configure": {"background": bg}},
        "TLabel": {"configure": {"background": bg, "foreground": text}},
        "TLabelframe": {"configure": {"background": bg, "bordercolor": border}},
        "TLabelframe.Label": {"configure": {"background": bg, "foreground": text}},
        "TButton": {"configure": {"background": surface, "bordercolor": border}, "map": button_map},
        "TMenubutton": {"configure": {"background": surface}, "map": button_map},
        "TCheckbutton": indicator,
        "TRadiobutton": indicator,
        "TEntry": {"configure": {"fieldbackground": field}, "map": entry_map},
        "Bad.TEntry": {"configure": {"fieldbackground": "#593131"}},
        "TCombobox": {"configure": {"fieldbackground": field}, "map": {
            **entry_map,
            "background": [("disabled", bg), ("active", _HOVER), ("pressed", _SELECTION)],
            "arrowcolor": [("disabled", _DISABLED)],
        }},
        "TNotebook": {"configure": {"background": bg, "bordercolor": border}},
        "TNotebook.Tab": {"configure": {"background": surface, "padding": (7, 4)}, "map": {
            "background": [("selected", _SELECTION), ("active", _HOVER)],
            "foreground": [("selected", DARK["accent_text"]), ("disabled", _DISABLED)],
        }},
        "Treeview": {"configure": {"background": field, "fieldbackground": field, "foreground": text}, "map": {
            "background": [("selected", _SELECTION)],
            "foreground": [("selected", DARK["accent_text"])],
        }},
        "Treeview.Heading": {"configure": {"background": surface, "foreground": text}, "map": {
            "background": [("active", _HOVER)],
        }},
        "Horizontal.TProgressbar": {"configure": {
            "background": accent, "lightcolor": accent, "darkcolor": accent, "troughcolor": field,
        }},
        "Horizontal.TScrollbar": {"configure": {"background": border}},
        "Vertical.TScrollbar": {"configure": {"background": border}},
    }


class GuiTheme:
    """Keep the original ttk theme and restore explicit Tk widget colours."""

    ttk_name = "aero2d-dark"

    def __init__(self, root):
        self.root = root
        self.style = ttk.Style(root)
        self.light_name = self.style.theme_use()
        self.dark = False
        self._options = WeakKeyDictionary()
        self._popup_options = WeakKeyDictionary()
        self._tags = WeakKeyDictionary()
        if self.ttk_name not in self.style.theme_names():
            self.style.theme_create(self.ttk_name, parent="clam", settings=_style_settings())
        root.bind_all("<Map>", self._on_widget_mapped, add="+")

    def color(self, light):
        """Return the dark equivalent of an application status colour."""
        return _SEMANTIC_COLORS.get(light, light) if self.dark else light

    def set_foreground(self, widget, light):
        """Set a status colour and remember its light-theme equivalent."""
        dark = self.color(light)
        if dark != light:
            self._options.setdefault(widget, {})["foreground"] = (light, dark)
        elif widget in self._options:
            self._options[widget].pop("foreground", None)
        widget.configure(foreground=dark)

    def apply(self, dark):
        """Switch the ttk theme and apply colours to existing Tk widgets."""
        self.dark = bool(dark)
        target = self.ttk_name if self.dark else self.light_name
        if self.style.theme_use() != target:
            rowheight = self.style.lookup("Treeview", "rowheight")
            self.style.theme_use(target)
            if rowheight:
                self.style.configure("Treeview", rowheight=rowheight)
        self.apply_subtree(self.root)

    def apply_subtree(self, widget):
        """Update a window or a widget with descendants."""
        self._apply_widget(widget)
        for child in widget.winfo_children():
            self.apply_subtree(child)

    def _on_widget_mapped(self, event):
        if self.dark and isinstance(event.widget, tk.Misc):
            self._apply_widget(event.widget)

    def _widget_colors(self, widget, colors):
        saved = self._options.setdefault(widget, {})
        for key, dark_color in colors.items():
            if key not in widget.keys():
                continue
            current = str(widget.cget(key))
            if key not in saved or current != saved[key][1]:
                saved[key] = (current, dark_color)
            widget.configure(**{key: dark_color})

    def _status_colors(self, widget):
        original = str(widget.cget("foreground"))
        mapped = self.color(original)
        if mapped != original:
            self._widget_colors(widget, {"foreground": mapped})
        elif original in _LIGHT_SEMANTIC_COLORS:
            saved = self._options.setdefault(widget, {})
            if saved.get("foreground", (None, None))[1] != original:
                saved["foreground"] = (_LIGHT_SEMANTIC_COLORS[original], original)

    def _combobox_colors(self, widget):
        call = widget.tk.call
        # The popdown list belongs to Tcl, so it has no Python widget object.
        if self.dark:
            popdown = call("ttk::combobox::PopdownWindow", str(widget))
            listbox = f"{popdown}.f.l"
            colors = {
                "-background": DARK["field"], "-foreground": DARK["text"],
                "-selectbackground": _SELECTION, "-selectforeground": DARK["accent_text"],
            }
            if widget not in self._popup_options:
                self._popup_options[widget] = (listbox, {name: call(listbox, "cget", name) for name in colors})
            call(listbox, "configure", *(value for item in colors.items() for value in item))
        else:
            state = self._popup_options.pop(widget, None)
            if state is not None:
                listbox, colors = state
                call(listbox, "configure", *(value for item in colors.items() for value in item))

    def _tree_tags(self, widget):
        if self.dark:
            for tag in ("bad", "warn", "ok"):
                old = str(widget.tag_configure(tag, "foreground"))
                new = self.color(old)
                if new != old:
                    self._tags.setdefault(widget, {})[tag] = old
                    widget.tag_configure(tag, foreground=new)
        else:
            for tag, old in self._tags.pop(widget, {}).items():
                widget.tag_configure(tag, foreground=old)

    def _apply_widget(self, widget):
        if isinstance(widget, ttk.Combobox):
            self._combobox_colors(widget)
        elif isinstance(widget, ttk.Treeview):
            self._tree_tags(widget)
        if not self.dark:
            saved = self._options.pop(widget, {})
            for key, (original, applied) in saved.items():
                current = str(widget.cget(key))
                if current == applied:
                    widget.configure(**{key: original})
                elif isinstance(widget, ttk.Label) and key == "foreground" and current in _LIGHT_SEMANTIC_COLORS:
                    widget.configure(foreground=_LIGHT_SEMANTIC_COLORS[current])
            return
        if isinstance(widget, ttk.Label):
            self._status_colors(widget)
            return
        if isinstance(widget, ttk.Widget):
            return
        colors = {"background": DARK["background"], "highlightbackground": DARK["background"]}
        if isinstance(widget, (tk.Menu, tk.Button, tk.Checkbutton, tk.Radiobutton)):
            colors.update(foreground=DARK["text"], activebackground=_HOVER,
                          activeforeground=DARK["accent_text"], disabledforeground=_DISABLED)
        if isinstance(widget, (tk.Checkbutton, tk.Radiobutton)):
            colors["selectcolor"] = _SELECTION
        if isinstance(widget, (tk.Label, tk.Message)):
            colors["foreground"] = DARK["text"]
        if isinstance(widget, (tk.Text, tk.Entry, tk.Listbox)):
            colors.update(background=DARK["field"], foreground=DARK["text"], insertbackground=DARK["text"],
                          selectbackground=_SELECTION, selectforeground=DARK["accent_text"],
                          highlightcolor=DARK["accent"])
        self._widget_colors(widget, colors)
