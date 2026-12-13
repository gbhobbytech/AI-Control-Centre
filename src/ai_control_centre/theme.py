"""AI Control Centre appearance, built on the shared Enlighten UI design system.

Enlighten UI (vendored in _vendor/enlighten_ui, see tools/vendor_enlighten_ui.py)
provides the semantic palette roles, font selection, the shared ttk styles
(buttons, inputs, selection controls, notebook, separator) and detection of
the desktop's light/dark preference.

This module only adds what is specific to AI Control Centre:
- the gbhobbytech identity: a deep blue primary and copper accent that the
  user can change, applied through Enlighten's Palette roles;
- named Tk fonts, so a text-size change reaches every existing widget;
- application styles (task buttons, service states, panels, tooltips) and
  colours for classic Tk widgets (Text, Listbox, Menu) that ttk styles do
  not reach.
Appearance is stored in settings.toml with the rest of the configuration,
not in Enlighten UI's own settings file.
"""
from __future__ import annotations

import re

from ._vendor.enlighten_ui.palette import Palette
from ._vendor.enlighten_ui.platform import get_system_appearance
from ._vendor.enlighten_ui.styles import configure_styles
from ._vendor.enlighten_ui.typography import Typography, choose_font_family

DEFAULT_APPEARANCE = {
    'mode': 'light',
    'primary': '#16324F',
    'accent': '#B8734F',
    'font_size': 10,
}
APPEARANCE_MODES = ('light', 'dark', 'system')

# Surface and state colours of the gbhobbytech identity, per resolved mode.
_SURFACES = {
    'light': {
        'background': '#EDF1F5', 'panel': '#FFFFFF', 'field': '#F7F9FB', 'text': '#293440',
        'muted': '#546577', 'border': '#CCD6DF', 'ready': '#19683B', 'warning': '#82540B', 'error': '#A32940',
    },
    'dark': {
        'background': '#141D27', 'panel': '#202D3B', 'field': '#16212D', 'text': '#EEF2F6',
        'muted': '#B7C4D0', 'border': '#435367', 'ready': '#8CE0AC', 'warning': '#F2CB7D', 'error': '#FFABB4',
    },
}


def validate_appearance(raw) -> dict:
    if not isinstance(raw, dict):
        raise ValueError('Appearance settings must be a table')
    values = {**DEFAULT_APPEARANCE, **raw}
    if values['mode'] not in APPEARANCE_MODES:
        raise ValueError('Appearance mode must be light, dark or system')
    for key in ('primary', 'accent'):
        if not isinstance(values[key], str) or not re.fullmatch(r'#[0-9a-fA-F]{6}', values[key]):
            raise ValueError(f'{key.title()} colour must be a six-digit hex colour, such as #16324F')
    if isinstance(values['font_size'], bool) or not isinstance(values['font_size'], int) or not 9 <= values['font_size'] <= 14:
        raise ValueError('Text size must be a whole number from 9 to 14')
    return {key: values[key] for key in DEFAULT_APPEARANCE}


def resolve_mode(mode: str) -> str:
    """light or dark; "system" follows the desktop through Enlighten UI."""
    if mode == 'system':
        return 'dark' if get_system_appearance() == 'dark' else 'light'
    return mode


def contrast_text(colour: str) -> str:
    values = [int(colour[i:i+2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4 for v in values]
    luminance = .2126*r + .7152*g + .0722*b
    return '#111111' if (luminance + .05) / .055 >= 1.05 / (luminance + .05) else '#FFFFFF'


def _shade(colour: str, amount: float) -> str:
    """Darken (amount < 0) or lighten (amount > 0) a hex colour for hover/pressed states."""
    channels = [int(colour[i:i+2], 16) for i in (1, 3, 5)]
    if amount < 0:
        channels = [round(c * (1 + amount)) for c in channels]
    else:
        channels = [round(c + (255 - c) * amount) for c in channels]
    return '#' + ''.join(f'{max(0, min(255, c)):02X}' for c in channels)


def build_palette(values: dict, mode: str) -> tuple[Palette, dict]:
    """The Enlighten palette for the user's colours, and the app's flat colour table."""
    surfaces = _SURFACES[mode]
    dark = mode == 'dark'
    primary, accent = values['primary'], values['accent']
    hover = 0.12 if dark else -0.12
    palette = Palette(
        name=mode,
        background=surfaces['background'],
        surface=surfaces['panel'],
        surface_alt=surfaces['field'],
        border=surfaces['border'],
        text=surfaces['text'],
        text_muted=surfaces['muted'],
        text_inverse=contrast_text(primary),
        primary=primary,
        primary_hover=_shade(primary, hover),
        primary_pressed=_shade(primary, hover * 2),
        accent=accent,
        accent_hover=_shade(accent, hover),
        success=surfaces['ready'],
        warning=surfaces['warning'],
        danger=surfaces['error'],
        disabled_bg=surfaces['border'],
        disabled_fg=surfaces['muted'],
        focus=accent,
    )
    flat = dict(values, mode_resolved=mode, **surfaces)
    return palette, flat


def apply_theme(root, values=None) -> dict:
    from tkinter import font, ttk
    values = validate_appearance(values or {})
    mode = resolve_mode(values['mode'])
    palette, colours = build_palette(values, mode)
    root._theme = colours
    style = ttk.Style(root)

    family = choose_font_family(root)
    if family == 'TkDefaultFont':
        family = font.nametofont('TkDefaultFont').cget('family')
    size = values['font_size']
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont'):
        font.nametofont(name).configure(family=family, size=size)
    # Retain named font objects: deleting Python Font objects deletes the Tcl fonts.
    if not hasattr(root, '_app_fonts'):
        root._app_fonts = {name: font.Font(root=root, name=name) for name in ('AppTitle', 'AppHeading')}
    root._app_fonts['AppTitle'].configure(family=family, size=size+8, weight='bold')
    root._app_fonts['AppHeading'].configure(family=family, size=size+1, weight='bold')

    # Shared Enlighten UI styles first, then the application's own.
    configure_styles(style, palette, Typography(family=family, base_size=size))
    _configure_application_styles(style, palette, colours)
    root.configure(background=colours['background'])
    style_classic(root)
    return colours


def _configure_application_styles(style, palette: Palette, p: dict) -> None:
    """Styles specific to AI Control Centre, layered over Enlighten UI's."""
    panel = palette.surface
    # Content sits on white (or dark) panels inside a tinted window background.
    style.configure('.', background=panel, foreground=palette.text, font='TkDefaultFont', bordercolor=palette.border)
    style.configure('TFrame', background=panel)
    style.configure('Background.TFrame', background=palette.background)
    style.configure('TLabel', background=panel, foreground=palette.text, font='TkDefaultFont')
    style.configure('Muted.TLabel', background=panel, foreground=palette.text_muted, font='TkDefaultFont')
    style.configure('Accent.TLabel', foreground=palette.accent, font='AppHeading')
    style.configure('Tooltip.TLabel', background=palette.surface_alt, foreground=palette.text,
                    bordercolor=palette.accent, relief='solid', borderwidth=1)
    style.configure('Title.TLabel', font='AppTitle', foreground=palette.text)
    style.configure('TLabelframe', background=panel, bordercolor=palette.border, relief='solid', borderwidth=1)
    style.configure('TLabelframe.Label', font='AppHeading', foreground=palette.text, background=panel)
    for name in ('TCheckbutton', 'TRadiobutton'):
        # Indicator colours follow the palette so an unselected option never
        # looks selected on a dark surface (clam draws a white indicator).
        style.configure(name, background=panel, font='TkDefaultFont',
                        indicatorbackground=palette.surface_alt, indicatorforeground=palette.text,
                        upperbordercolor=palette.border, lowerbordercolor=palette.border)
        style.map(name, background=[('active', panel)],
                  indicatorbackground=[('disabled', palette.disabled_bg), ('pressed', palette.border),
                                       ('selected', palette.surface_alt)],
                  indicatorforeground=[('disabled', palette.disabled_fg), ('selected', palette.accent)])

    style.configure('TButton', padding=(12, 7), relief='flat', background=palette.surface_alt, bordercolor=palette.border)
    style.map('TButton', background=[('pressed', palette.border), ('active', palette.background)],
              foreground=[('disabled', palette.text_muted)])
    # Keep the heading-size text on emphasised buttons (Enlighten uses body bold),
    # and give each filled colour readable text: Enlighten has one text_inverse
    # for every fill, which only suits its own fixed palettes.
    for name, fill in (('Primary.TButton', palette.primary), ('Accent.TButton', palette.accent)):
        style.configure(name, font='AppHeading', foreground=contrast_text(fill))
        style.map(name, foreground=[('disabled', palette.disabled_fg), ('!disabled', contrast_text(fill))])
    # Destructive actions keep the quiet gbhobbytech style: red text on a field
    # surface. Enlighten fills Danger with `danger`, which here is a text colour
    # (it is pale in dark mode), so a filled button would be glaring.
    style.configure('Danger.TButton', background=palette.surface_alt, foreground=palette.danger,
                    font='TkDefaultFont', padding=(12, 7), borderwidth=0)
    style.map('Danger.TButton', background=[('pressed', palette.border), ('active', palette.background),
                                            ('disabled', palette.surface_alt)],
              foreground=[('disabled', palette.disabled_fg), ('!disabled', palette.danger)])
    style.configure('Quiet.TButton', background=panel, borderwidth=0, foreground=palette.text_muted)
    style.configure('Task.TButton', padding=(14, 11), font='AppHeading')
    style.configure('Active.Task.TButton', background=palette.primary, foreground=palette.text_inverse)
    style.map('Active.Task.TButton', background=[('active', palette.primary)],
              foreground=[('!disabled', palette.text_inverse)])
    for state, colour in (('Ready', palette.success), ('Starting', palette.warning), ('Error', palette.danger),
                          ('Stopped', palette.text_muted), ('External', palette.text_muted)):
        style.configure(state + '.TLabel', foreground=colour)

    style.configure('TMenubutton', background=palette.surface_alt, foreground=palette.text, padding=(10, 7), relief='flat')
    style.configure('Horizontal.TProgressbar', background=palette.accent, troughcolor=palette.background,
                    borderwidth=0, thickness=7)
    style.configure('TScrollbar', background=palette.border, troughcolor=palette.surface_alt, borderwidth=0, arrowsize=12)
    style.configure('TNotebook', background=palette.background)


def style_classic(widget) -> None:
    """Theme Text, Listbox and Menu widgets, including newly opened dialogs."""
    import tkinter as tk
    root = widget._root()
    p = getattr(root, '_theme', None)
    if not p:
        return
    if isinstance(widget, (tk.Tk, tk.Toplevel)):
        widget.configure(background=p['background'])
    if isinstance(widget, (tk.Text, tk.Listbox)):
        widget.configure(background=p['field'], foreground=p['text'],
                         selectbackground=p['primary'], selectforeground=contrast_text(p['primary']),
                         highlightbackground=p['border'], highlightcolor=p['accent'],
                         highlightthickness=1, borderwidth=0, relief='flat', font='TkTextFont')
        if isinstance(widget, tk.Text):
            widget.configure(insertbackground=p['text'], padx=10, pady=9)
    elif isinstance(widget, tk.Menu):
        widget.configure(background=p['panel'], foreground=p['text'],
                         activebackground=p['primary'], activeforeground=contrast_text(p['primary']),
                         borderwidth=0, font='TkMenuFont')
    for child in widget.winfo_children():
        style_classic(child)
