"""The main window's Agent launch choice (Harness only / Harness + local inference).

Opens a real, hidden main window, so it is skipped where there is no display.
"""

from __future__ import annotations

import shutil
import tkinter as tk
from pathlib import Path

import pytest

from ai_control_centre.config import load_app_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", folder)
    settings = folder / "settings.toml"
    text = settings.read_text(encoding="utf-8").replace("completed = false", "completed = true")
    text = text.replace("schema_version = 2", "schema_version = 3")
    settings.write_text(
        text + '\n[environments]\ncoding = true\nchat = true\nagent = true\nimage = false\n', encoding="utf-8"
    )
    with (folder / "services.toml").open("a", encoding="utf-8") as fh:
        fh.write(
            '\n[services.opencode]\ndisplay_name = "OpenCode"\ntype = "terminal"\n'
            f'executable = "/bin/true"\ncwd = "{tmp_path}"\nargs = []\n'
        )
    profiles = (folder / "profiles.toml").read_text(encoding="utf-8")
    profiles = profiles.replace('harness = "computer_dmz"', 'harness = "opencode"')
    profiles += '\n[harnesses.opencode]\ndisplay_name = "OpenCode"\nservices = ["opencode"]\nuses_local_model = false\n'
    (folder / "profiles.toml").write_text(profiles, encoding="utf-8")
    return folder


@pytest.fixture
def window(config_dir, monkeypatch):
    from ai_control_centre import gui

    monkeypatch.setattr(gui.ControlCentreWindow, "_open_setup_wizard", lambda self, *a, **k: None)
    try:
        app = gui.ControlCentreWindow(config_dir)
    except tk.TclError:
        pytest.skip("no display available")
    app.withdraw()
    app.update()
    yield app
    app.destroy()


def test_agent_row_shows_the_saved_choice_and_switching_persists_it(window, config_dir):
    assert window.agent_row.winfo_manager() == "grid"
    assert window.agent_name_var.get() == "OpenCode"
    assert window.agent_mode_var.get() == "harness"
    assert "Starts OpenCode only" in window.agent_hint_var.get()
    assert str(window.agent_only_radio.cget("state")) == "normal"

    window.agent_mode_var.set("local")
    window._agent_mode_changed()
    assert load_app_config(config_dir).harnesses["opencode"].uses_local_model is True
    assert window.config_data.harnesses["opencode"].uses_local_model is True
    assert "/v1" in window.agent_hint_var.get()  # the local endpoint to use inside the agent

    window.agent_mode_var.set("harness")
    window._agent_mode_changed()
    assert load_app_config(config_dir).harnesses["opencode"].uses_local_model is False


def test_harness_that_needs_the_local_model_cannot_be_harness_only(window, config_dir):
    profiles = config_dir / "profiles.toml"
    profiles.write_text(profiles.read_text().replace('harness = "opencode"', 'harness = "computer_dmz"'))
    window._reload_configuration()
    assert window.agent_name_var.get() == "Computer DMZ"
    assert window.agent_mode_var.get() == "local"
    assert str(window.agent_only_radio.cget("state")) == "disabled"


def test_agent_row_is_hidden_when_agent_is_turned_off(window, config_dir):
    settings = config_dir / "settings.toml"
    settings.write_text(settings.read_text().replace("agent = true", "agent = false"))
    window._reload_configuration()
    assert window.agent_row.winfo_manager() == ""
