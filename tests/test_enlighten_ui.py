"""AI Control Centre consumes the shared Enlighten UI design system."""

from __future__ import annotations

import ast
import hashlib
import subprocess
import sys
import tomllib
import tkinter as tk
from pathlib import Path

import pytest

from ai_control_centre import theme
from ai_control_centre._vendor.enlighten_ui import __version__ as enlighten_version
from ai_control_centre._vendor.enlighten_ui.palette import Palette

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "src" / "ai_control_centre" / "_vendor"
MANIFEST = tomllib.loads((VENDOR / "enlighten_ui.toml").read_text(encoding="utf-8"))


# --- The pinned, unmodified dependency ---------------------------------------


def test_vendored_enlighten_ui_is_an_unmodified_pinned_release():
    assert MANIFEST["version"] == enlighten_version == "0.1.0"
    assert len(MANIFEST["commit"]) == 40  # a full commit id, never a branch name
    package = VENDOR / "enlighten_ui"
    present = {path.relative_to(package).as_posix() for path in package.rglob("*.py")}
    assert present == set(MANIFEST["files"]), "vendored files differ from the manifest"
    for relative, digest in MANIFEST["files"].items():
        actual = hashlib.sha256((package / relative).read_bytes()).hexdigest()
        assert actual == digest, f"{relative} was edited locally; change Enlighten UI upstream and re-vendor"


def test_enlighten_ui_never_imports_ai_control_centre():
    for path in (VENDOR / "enlighten_ui").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            assert not any(name.startswith("ai_control_centre") for name in names), path


def test_application_uses_the_bundled_copy_not_a_local_checkout():
    for path in (ROOT / "src" / "ai_control_centre").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import enlighten_ui" not in text and "from enlighten_ui" not in text, path
    for path in (ROOT / "tools" / "vendor_enlighten_ui.py", ROOT / "installer" / "install.sh"):
        text = path.read_text(encoding="utf-8")
        assert "/home/" not in text and "Documents/Git" not in text


def test_installed_layout_imports_offline(tmp_path):
    """The installer copies src/ and runs with PYTHONPATH=src: the library must come with it."""
    code = "import ai_control_centre.theme as t; print(t.Palette.__module__)"
    result = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r}); {code}"],
        capture_output=True, text=True, check=True, cwd=tmp_path,
    )
    assert result.stdout.strip() == "ai_control_centre._vendor.enlighten_ui.palette"


def test_installer_checks_for_the_bundled_library():
    installer = (ROOT / "installer" / "install.sh").read_text(encoding="utf-8")
    assert "_vendor/enlighten_ui/__init__.py" in installer
    assert "pip install" not in installer


# --- Theme built on Enlighten UI ------------------------------------------------------


def test_identity_colours_become_enlighten_palette_roles():
    palette, colours = theme.build_palette(theme.validate_appearance({}), "light")
    assert isinstance(palette, Palette)
    assert (palette.primary, palette.accent) == ("#16324F", "#B8734F")
    assert palette.surface == colours["panel"] == "#FFFFFF"
    assert palette.danger == colours["error"]
    custom, _ = theme.build_palette(theme.validate_appearance({"primary": "#336699", "accent": "#AA5500"}), "dark")
    assert (custom.primary, custom.accent, custom.name) == ("#336699", "#AA5500", "dark")
    assert custom.primary_hover != custom.primary


def test_system_appearance_follows_the_desktop_through_enlighten(monkeypatch):
    assert theme.validate_appearance({"mode": "system"})["mode"] == "system"
    monkeypatch.setattr(theme, "get_system_appearance", lambda: "dark")
    assert theme.resolve_mode("system") == "dark"
    monkeypatch.setattr(theme, "get_system_appearance", lambda: "light")
    assert theme.resolve_mode("system") == "light"
    assert theme.resolve_mode("dark") == "dark"
    with pytest.raises(ValueError):
        theme.validate_appearance({"mode": "sepia"})


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    window.withdraw()
    yield window
    window.destroy()


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_theme_applies_shared_and_application_styles(root, mode):
    from tkinter import ttk

    colours = theme.apply_theme(root, {"mode": mode})
    style = ttk.Style(root)
    # Shared Enlighten UI style, with the user's primary colour.
    assert style.lookup("Primary.TButton", "background") == colours["primary"]
    assert style.lookup("TNotebook.Tab", "background") == colours["field"]
    # Application styles layered on top.
    assert style.lookup("TFrame", "background") == colours["panel"]
    assert style.lookup("Ready.TLabel", "foreground") == colours["ready"]
    assert style.lookup("Danger.TButton", "foreground") == colours["error"]
    assert root.cget("background") == colours["background"]


def test_filled_buttons_have_readable_text_for_any_colour(root):
    from tkinter import ttk

    theme.apply_theme(root, {"primary": "#F5F5F5", "accent": "#202020"})
    style = ttk.Style(root)
    assert style.lookup("Primary.TButton", "foreground", ("!disabled",)) == "#111111"
    assert style.lookup("Accent.TButton", "foreground", ("!disabled",)) == "#FFFFFF"


def test_font_size_change_reaches_named_fonts(root):
    from tkinter import font

    theme.apply_theme(root, {"font_size": 13})
    assert font.nametofont("TkDefaultFont").cget("size") == 13
    assert font.nametofont("AppHeading").cget("size") == 14
