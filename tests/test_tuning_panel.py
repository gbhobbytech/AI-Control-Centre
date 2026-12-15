"""The v1.3 controls of the model tuning panel (opens hidden Tk windows; skipped without a display)."""

from __future__ import annotations

import shutil
import sys
import tkinter as tk
from pathlib import Path

import pytest

from ai_control_centre.config import load_app_config

sys.path.insert(0, str(Path(__file__).parent))
import fake_llama_server  # noqa: E402
from conftest import write_gguf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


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
def setup(tmp_path: Path, monkeypatch):
    home = Path.home()  # the isolated test home
    default = fake_llama_server.install(home / "ai/apps/llama.cpp")
    other = fake_llama_server.install(home / "ai/apps/llama.cpp-qwen4")
    models = home / "ai/models/llm"
    folder = models / "Qwen4-35B-A3B"
    write_gguf(folder / "Qwen4-35B-A3B-Q4_K_M.gguf",
               {"general.architecture": "qwen4exp", "general.type": "model", "general.name": "Qwen4-35B-A3B",
                "qwen4exp.block_count": 40})
    write_gguf(folder / "mmproj-Qwen4-35B-A3B-Q8_0.gguf",
               {"general.architecture": "clip", "general.type": "mmproj", "general.name": "Qwen4-35B-A3B"})
    config_dir = tmp_path / "config"
    shutil.copytree(ROOT / "examples" / "reference", config_dir)
    return config_dir, default, other


def _panel(root, config_dir):
    from ai_control_centre.tuning_ui import ModelTuningPanel

    config = load_app_config(config_dir)
    panel = ModelTuningPanel(root, config_dir, config, lambda: None, initial_model="qwen4_35b_a3b_q4_k_m")
    panel.update()
    return panel


def test_projector_found_with_the_model_turns_vision_on(root, setup):
    config_dir, default, other = setup
    panel = _panel(root, config_dir)
    assert panel.vision_var.get() is True
    assert "mmproj-Qwen4-35B-A3B-Q8_0.gguf (found with the model)" in panel.projector_text.get()
    assert "This model has 40 layers" in panel.gpu_help.cget("text")
    # Both installations are offered; the service's own program is the default.
    executables = {str(engine.executable) for engine in panel.engine_options.values()}
    assert {str(default), str(other)} <= executables
    assert panel.engine_choice == "default"


def test_saving_records_fit_threads_engine_and_vision(root, setup):
    config_dir, _default, other = setup
    panel = _panel(root, config_dir)
    found = next(eid for eid, engine in panel.engine_options.items() if engine.executable == other)
    panel._select_engine(found)
    panel.strategy_var.set("fit")
    panel._strategy_changed()
    panel.fit_target_var.set("1024")
    panel.threads_var.set("8")
    panel.threads_batch_var.set("16")
    panel.extra_args_var.set('--jinja --chat-template-kwargs \'{"enable_thinking": false}\'')
    assert panel.save()

    config = load_app_config(config_dir)
    model = config.models["qwen4_35b_a3b_q4_k_m"]
    assert (model.gpu_strategy, model.fit_target_mib, model.threads, model.threads_batch) == ("fit", 1024, 8, 16)
    assert model.extra_args == ("--jinja", "--chat-template-kwargs", '{"enable_thinking": false}')
    assert model.vision and model.projector_auto  # the projector found with the model is not pinned
    assert config.settings.engines[model.engine].executable == other  # the found engine was remembered


def test_unsafe_advanced_arguments_are_refused(root, setup, monkeypatch):
    from tkinter import messagebox

    config_dir, *_ = setup
    shown = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, text, **kw: shown.append(text))
    panel = _panel(root, config_dir)
    panel.extra_args_var.set("--port 9999")
    assert not panel.save()
    assert "--port is set by its own control" in shown[0]
    panel.extra_args_var.set("--jinja 'unterminated")
    assert not panel.save()
    assert "Advanced arguments" in shown[1]
