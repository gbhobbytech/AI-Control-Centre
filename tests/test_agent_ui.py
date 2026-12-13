"""The Add an Agent window and where it plugs into Setup and Settings.

These open real (hidden) Tk windows, so they are skipped where there is no display.
"""

from __future__ import annotations

import shutil
import sys
import time
import tkinter as tk
from pathlib import Path

import pytest

from ai_control_centre import agent_discovery
from ai_control_centre.agent_flow import AddAgentSession
from ai_control_centre.agent_trial import TrialResult
from ai_control_centre.agent_ui import PAGE_CHOOSE, PAGE_DETAILS, PAGE_TRY, AddAgentDialog
from ai_control_centre.config import load_app_config
from ai_control_centre.domain import HarnessConfig, ProcessServiceConfig

ROOT = Path(__file__).resolve().parents[1]
ELF = b"\x7fELF\x02\x01\x01"

LLAMA = ProcessServiceConfig(
    id="llama", display_name="llama.cpp", executable=Path("/bin/true"), args=("-m", "{model.path}"), cwd=Path("/")
)


@pytest.fixture
def root():
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("no display available")
    window.withdraw()
    yield window
    window.destroy()


@pytest.fixture
def home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(agent_discovery, "RUNTIME_FOLDERS", ("~/.local/bin",))
    folder = tmp_path / "home"
    program = folder / ".opencode/bin/opencode"
    program.parent.mkdir(parents=True)
    program.write_bytes(ELF + b"\0" * 32)
    program.chmod(0o755)
    (folder / "work").mkdir()
    return folder


def _dialog(root, home: Path, harnesses=None, services=None):
    added: list = []
    used: list = []
    dialog = AddAgentDialog(
        root, services or {"llama": LLAMA}, harnesses or {}, [],
        on_added=added.append, on_use_existing=used.append, home=home, path_env="",
    )
    dialog.update()
    return dialog, added, used


def _pick(dialog: AddAgentDialog, title: str) -> None:
    titles = [c.title for c in dialog._choices]
    dialog.choice_list.selection_clear(0, "end")
    dialog.choice_list.selection_set(titles.index(title))
    dialog._update_choice()
    dialog.update()


def _all_text(widget) -> list[str]:
    found = []
    for child in widget.winfo_children():
        try:
            found.append(str(child.cget("text")))
        except tk.TclError:
            pass
        found.extend(_all_text(child))
    return found


# --- The window ----------------------------------------------------------------------


def test_first_page_lists_agents_with_what_to_do_about_each(root, home):
    dialog, _, _ = _dialog(root, home)
    rows = [dialog.choice_list.get(i) for i in range(dialog.choice_list.size())]
    assert rows[0].startswith("OpenCode  -  Found at ~/.opencode/bin/opencode")
    assert rows[1].startswith("DeepSeek Harness  -  Not installed yet.")
    assert rows[2].startswith("Something else…")
    assert str(dialog.next_button.cget("state")) == "normal"  # OpenCode is selected first

    _pick(dialog, "DeepSeek Harness")
    assert str(dialog.next_button.cget("state")) == "disabled"  # nothing to continue with yet
    text = _all_text(dialog.install_frame)
    assert any("npm install --prefix" in str(t) or t == "Copy" for t in text) and "Check again" in text
    dialog.destroy()


def test_choosing_an_installed_agent_asks_for_a_folder_then_offers_a_try(root, home):
    dialog, added, _ = _dialog(root, home)
    dialog._next()
    assert dialog.page == PAGE_DETAILS

    dialog._next()  # no folder chosen yet
    assert dialog.page == PAGE_DETAILS
    assert dialog.message_var.get() == "Choose the folder the agent should work in."

    dialog.folder_var.set(str(home / "work"))
    dialog._next()
    assert dialog.page == PAGE_TRY
    assert str(dialog.next_button.cget("state")) == "disabled"  # nothing is added before a try
    assert "terminal window" in " ".join(_all_text(dialog.body))

    dialog._finish_trial(TrialResult(True, "OpenCode opened in a terminal window and kept running."))
    assert dialog.next_button.cget("text") == "Add agent" and str(dialog.next_button.cget("state")) == "normal"
    dialog._add()

    assert [agent.service_id for agent in added] == ["opencode"]
    assert not dialog.winfo_exists()


def test_a_failed_try_can_still_be_added_only_after_confirming(root, home, monkeypatch):
    from tkinter import messagebox

    dialog, added, _ = _dialog(root, home)
    dialog._next()
    dialog.folder_var.set(str(home / "work"))
    dialog._next()
    dialog._finish_trial(TrialResult(False, "OpenCode could not be started.", ("it broke",)))
    assert dialog.next_button.cget("text") == "Add anyway"

    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: False)
    dialog._add()
    assert added == [] and dialog.winfo_exists()

    monkeypatch.setattr(messagebox, "askyesno", lambda *a, **k: True)
    dialog._add()
    assert [a.service_id for a in added] == ["opencode"]


def test_an_agent_already_set_up_is_simply_chosen(root, home):
    service = ProcessServiceConfig(id="opencode", display_name="OpenCode", executable=Path("/bin/true"), args=(), cwd=Path("/"))
    harness = HarnessConfig("opencode", "OpenCode", ("opencode",), uses_local_model=False)
    dialog, added, used = _dialog(root, home, {"opencode": harness}, {"llama": LLAMA, "opencode": service})
    assert dialog.next_button.cget("text") == "Use this agent"
    dialog._next()
    assert used == [harness] and added == []


def test_back_returns_to_the_previous_page(root, home):
    dialog, _, _ = _dialog(root, home)
    dialog._next()
    dialog.folder_var.set(str(home / "work"))
    dialog._next()
    dialog._back()
    assert dialog.page == PAGE_DETAILS
    dialog._back()
    assert dialog.page == PAGE_CHOOSE
    dialog.destroy()


def test_something_else_is_tried_for_real_and_then_added(root, home):
    dialog, added, _ = _dialog(root, home)
    _pick(dialog, "Something else…")
    dialog._next()
    dialog.name_var.set("Sleeper")
    dialog.program_var.set(sys.executable)
    dialog.options_var.set("-c 'import time; time.sleep(30)'")
    dialog.folder_var.set(str(home / "work"))
    dialog.launch_var.set("background")
    dialog.model_var.set("own")
    dialog._next()
    assert dialog.page == PAGE_TRY

    dialog._start_trial()
    assert dialog.running
    assert str(dialog.cancel_button.cget("state")) == "disabled"  # the test must finish first
    dialog._cancel()
    assert dialog.winfo_exists()
    end = time.monotonic() + 30
    while dialog.running and time.monotonic() < end:
        dialog.update()
        time.sleep(0.05)

    assert dialog.result is not None and dialog.result.ok
    dialog._add()
    assert [(a.service_id, a.harness.uses_local_model) for a in added] == [("sleeper", False)]


def test_something_else_explains_what_is_missing(root, home):
    dialog, _, _ = _dialog(root, home)
    _pick(dialog, "Something else…")
    dialog._next()
    dialog._next()
    assert "Give the agent a name." in dialog.message_var.get()
    assert dialog.page == PAGE_DETAILS
    dialog.destroy()


# --- Where it plugs in -----------------------------------------------------------------


def _pending(home: Path, config):
    flow = AddAgentSession(config.services, config.harnesses, home=home, path_env="")
    flow.select("opencode")
    flow.workspace = str(home / "work")
    return flow.build()


def _reference_config(tmp_path: Path) -> Path:
    target = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", target)
    return target


def test_settings_shows_selects_and_saves_a_new_agent(root, home, tmp_path):
    from ai_control_centre import settings_ui

    config_dir = _reference_config(tmp_path)
    config = load_app_config(config_dir)
    pending = _pending(home, config)
    window = settings_ui.SettingsWindow(root, config_dir, config, lambda: None)
    window.update()

    window._store_pending_agent(pending)
    window.update()

    labels = [window.harness_list.get(i) for i in range(window.harness_list.size())]
    assert any(label.startswith("OpenCode") for label in labels)
    assert window.harness_menu.selected_id() == "opencode"
    assert str(window.model_menus["agent"].cget("state")) == "disabled"  # it brings its own model
    before = (config_dir / "services.toml").read_bytes()
    assert before == (config_dir / "services.toml").read_bytes() and "opencode" not in before.decode()

    window.state_data.save()

    saved = load_app_config(config_dir)
    assert "opencode" in saved.services and saved.harnesses["opencode"].uses_local_model is False
    assert saved.profiles["agent"].harness == "opencode"
    window.destroy()


def test_setup_wizard_offers_the_new_buttons_and_stages_the_agent(root, home, tmp_path):
    from ai_control_centre import settings_ui

    config_dir = _reference_config(tmp_path)
    config = load_app_config(config_dir)
    pending = _pending(home, config)
    wizard = settings_ui.SetupWizard(root, config_dir, config, lambda: None, start_page="models")
    wizard.update()
    assert {"Add an Agent…", "Scan Existing Services", "Group Services…"} <= set(_all_text(wizard))

    wizard._store_pending_agent(pending)
    wizard.update()

    assert [a.service_id for a in wizard.session.draft.pending_agents] == ["opencode"]
    assert wizard.harness_menu.selected_id() == "opencode"
    assert str(wizard.task_menus["agent"].listbox.cget("state")) == "disabled"
    # The staged agent's service is not "missing" even though it is not saved yet.
    # (Other issues, such as llama.cpp or models absent from the test home, are unrelated.)
    assert not any("harness has missing" in issue.message for issue in wizard.session.issues())
    assert "opencode" not in (config_dir / "services.toml").read_text(encoding="utf-8")  # nothing saved yet
    wizard.destroy()


# --- Polish: friendly lists and a clear warning before removing an agent --------------------


def _settings_with_new_agent(root, home, tmp_path):
    from ai_control_centre import settings_ui

    config_dir = _reference_config(tmp_path)
    config = load_app_config(config_dir)
    window = settings_ui.SettingsWindow(root, config_dir, config, lambda: None)
    window.update()
    window._store_pending_agent(_pending(home, config))
    window.update()
    return window


def _select_agent(window, harness_id: str) -> None:
    window.harness_list.selection_clear(0, "end")
    window.harness_list.selection_set(window._harness_ids.index(harness_id))


def test_settings_describes_each_agent_in_plain_words(root, home, tmp_path):
    window = _settings_with_new_agent(root, home, tmp_path)
    labels = {hid: window.harness_list.get(i) for i, hid in enumerate(window._harness_ids)}
    assert labels["opencode"] == "OpenCode  -  opens in a terminal window, uses its own model (not saved yet)"
    assert labels["computer_dmz"].startswith("Computer DMZ  -  opens in your web browser")
    assert "[" not in labels["opencode"]  # no raw ids
    window.destroy()


def test_the_wizard_describes_each_agent_in_plain_words(root, home, tmp_path):
    from ai_control_centre import settings_ui

    config_dir = _reference_config(tmp_path)
    config = load_app_config(config_dir)
    wizard = settings_ui.SetupWizard(root, config_dir, config, lambda: None, start_page="models")
    wizard.update()
    wizard._store_pending_agent(_pending(home, config))
    wizard.update()
    rows = [wizard.harness_menu.listbox.get(i) for i in range(wizard.harness_menu.listbox.size())]
    assert "OpenCode  -  opens in a terminal window, uses its own model (not saved yet)" in rows
    assert wizard.harness_menu.selected_id() == "opencode"
    wizard.destroy()


def _ask(monkeypatch, answer: bool) -> list[str]:
    from tkinter import messagebox

    shown: list[str] = []

    def fake(title, message, **kwargs):
        shown.append(message)
        return answer

    monkeypatch.setattr(messagebox, "askyesno", fake)
    return shown


def test_removing_the_chosen_agent_warns_that_agent_will_be_unavailable(root, home, tmp_path, monkeypatch):
    window = _settings_with_new_agent(root, home, tmp_path)
    shown = _ask(monkeypatch, False)
    _select_agent(window, "opencode")  # it is the one chosen for Agent
    window._remove_selected_harness()
    assert "currently chosen for Agent" in shown[0]
    assert "has not been saved yet" in shown[0]
    assert "opencode" in window.state_data.harnesses  # declining keeps it
    window.destroy()


def test_removing_an_agent_that_is_not_chosen_does_not_warn_about_agent(root, home, tmp_path, monkeypatch):
    window = _settings_with_new_agent(root, home, tmp_path)
    shown = _ask(monkeypatch, True)
    _select_agent(window, "computer_dmz")  # saved, and not the chosen one
    window._remove_selected_harness()
    assert "currently chosen for Agent" not in shown[0]
    assert "not uninstalled" in shown[0]
    assert "computer_dmz" not in window.state_data.harnesses
    assert window.harness_menu.selected_id() == "opencode"  # the choice is untouched
    window.destroy()


def test_removing_the_chosen_agent_clears_the_choice(root, home, tmp_path, monkeypatch):
    window = _settings_with_new_agent(root, home, tmp_path)
    _ask(monkeypatch, True)
    _select_agent(window, "opencode")
    window._remove_selected_harness()
    window.update()
    assert "opencode" not in window.state_data.harnesses
    assert window.harness_menu.selected_id() is None
    # A removed, unsaved agent is never written.
    window.state_data.save()
    assert "opencode" not in load_app_config(window.config_dir).services
    window.destroy()
