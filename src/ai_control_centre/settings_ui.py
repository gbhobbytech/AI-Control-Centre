from __future__ import annotations

from pathlib import Path
import tkinter as tk
from tkinter import colorchooser, filedialog, messagebox, ttk

from dataclasses import replace as dc_replace

from .agent_flow import PendingAgent, apply_pending_agents
from .agent_ui import AddAgentDialog
from .config import AppConfig, load_app_config
from .discovery import COMFYUI, LLAMA_CPP, Installation
from .domain import HarnessConfig, TASK_IDS
from .harnesses import (
    available_custom_harness_services,
    discover_agent_harnesses,
    harness_requires_local_inference,
    harness_summary,
    starts_local_inference,
)
from .models import model_total_size_bytes
from .monitoring import create_gpu_monitor
from .preferences import rescan_models, save_preferences, save_appearance
from .setup_flow import (
    ENVIRONMENT_DESCRIPTIONS,
    ENVIRONMENT_NAMES,
    STEP_ENVIRONMENTS,
    STEP_LAUNCH,
    STEP_MODELS,
    STEP_PROMPT,
    STEP_SOFTWARE,
    SetupError,
    SetupSession,
)
from .theme import APPEARANCE_MODES, DEFAULT_APPEARANCE, style_classic, validate_appearance
from .tuning_ui import ModelTuningPanel, ModelTuningWindow
from .ui_utils import HoverTip, ScrollableFrame, fit_window_to_screen

_TASKS = ("coding", "chat", "agent")
_CACHE_CHOICES = ("q8_0", "q4_0", "f16")


class _PreferenceState:
    def __init__(self, config_dir: Path, config: AppConfig):
        self.config_dir = config_dir
        self.config = config
        self.models = dict(config.models)
        self.roots = list(config.settings.llm_model_roots)

        self.task_models = {
            task: config.profiles.get(task).default_model if config.profiles.get(task) else None
            for task in _TASKS
        }
        agent_profile = config.profiles.get("agent")
        self.agent_harness = agent_profile.harness if agent_profile else None
        self.agent_base_services = tuple(
            sid for sid in (agent_profile.services if agent_profile else ())
            if sid in config.services
            and getattr(config.services[sid], "uses_model", False)
        )
        self.harnesses = dict(config.harnesses)
        # Agents added with "Add an Agent"; their services are written on save.
        self.pending_agents: list[PendingAgent] = []
        prompt = config.settings.prompt_workshop
        self.prompt_enabled = prompt.enabled
        self.prompt_model = prompt.preferred_model
        self.auto_lightest = prompt.model_strategy == "smallest"
        self.processing_mode = prompt.processing_mode
        self.keep_loaded = prompt.keep_loaded
        self.gpu_layers = prompt.gpu_layers
        self.context_length = prompt.context_length
        self.port = prompt.port
        self.startup_timeout = prompt.startup_timeout_seconds
        self.cache_type_k = prompt.cache_type_k
        self.cache_type_v = prompt.cache_type_v

    def scan(self, roots: tuple[Path, ...]) -> None:
        self.roots = list(roots)
        self.models = rescan_models(self.config_dir, roots)

    def save(self) -> None:
        apply_pending_agents(
            self.config_dir, [a for a in self.pending_agents if a.harness.id in self.harnesses]
        )
        save_preferences(
            self.config_dir,
            model_roots=tuple(self.roots),
            task_models=self.task_models,
            agent_harness=self.agent_harness,
            agent_base_services=self.agent_base_services,
            harnesses=self.harnesses,
            prompt_model=self.prompt_model,
            prompt_enabled=self.prompt_enabled,
            prompt_auto_lightest=self.auto_lightest,
            prompt_processing_mode=self.processing_mode,
            prompt_keep_loaded=self.keep_loaded,
            prompt_gpu_layers=self.gpu_layers,
            prompt_context_length=self.context_length,
            prompt_port=self.port,
            prompt_startup_timeout=self.startup_timeout,
            prompt_cache_type_k=self.cache_type_k,
            prompt_cache_type_v=self.cache_type_v,
            setup_completed=True,
        )


def _model_label(model) -> str:
    size = model_total_size_bytes(model)
    size_text = f"{size / (1024 ** 3):.1f} GB" if size is not None else "size unknown"
    suffix = "" if model.complete else " - incomplete"
    return f"{model.display_name} [{model.id}] - {size_text}{suffix}"


def _append_model_root(parent, text_widget: tk.Text) -> bool:
    """Append a model-root directory chosen by the user, avoiding duplicates."""
    existing = [
        line.strip()
        for line in text_widget.get("1.0", "end-1c").splitlines()
        if line.strip()
    ]
    initial_dir = None
    for value in existing:
        candidate = Path(value).expanduser()
        if candidate.is_dir():
            initial_dir = str(candidate)
            break

    options = {
        "parent": parent,
        "title": "Choose LLM model root",
        "mustexist": True,
    }
    if initial_dir is not None:
        options["initialdir"] = initial_dir

    selected = filedialog.askdirectory(**options)
    if not selected:
        return False

    chosen = str(Path(selected).expanduser())
    if chosen in existing:
        return False

    current = text_widget.get("1.0", "end-1c")
    if current and not current.endswith("\n"):
        text_widget.insert("end", "\n")
    text_widget.insert("end", chosen)
    return True


class ModelMenu(ttk.Menubutton):
    def __init__(self, parent, variable: tk.StringVar, **kwargs):
        super().__init__(parent, textvariable=variable, direction="below", **kwargs)
        self.variable = variable
        self.menu = tk.Menu(self, tearoff=False)
        self.configure(menu=self.menu)
        self.label_to_id: dict[str, str] = {}
        self.id_to_label: dict[str, str] = {}

    def set_models(self, models, selected_id: str | None, *, allow_none: bool = False) -> None:
        self.menu.delete(0, "end")
        self.label_to_id.clear()
        self.id_to_label.clear()
        if allow_none:
            self.menu.add_command(label="None", command=lambda: self.variable.set("None"))
        for model_id, model in models.items():
            if not model.complete:
                continue
            label = _model_label(model)
            self.label_to_id[label] = model_id
            self.id_to_label[model_id] = label
            self.menu.add_command(label=label, command=lambda value=label: self.variable.set(value))
        if selected_id in self.id_to_label:
            self.variable.set(self.id_to_label[selected_id])
        elif allow_none:
            self.variable.set("None")
        elif self.id_to_label:
            self.variable.set(next(iter(self.id_to_label.values())))
        else:
            self.variable.set("No complete models found")

    def selected_id(self) -> str | None:
        return self.label_to_id.get(self.variable.get())


class HarnessMenu(ttk.Menubutton):
    def __init__(self, parent, variable: tk.StringVar, **kwargs):
        super().__init__(parent, textvariable=variable, direction="below", **kwargs)
        self.variable = variable
        self.menu = tk.Menu(self, tearoff=False)
        self.configure(menu=self.menu)
        self.label_to_id: dict[str, str] = {}
        self.id_to_label: dict[str, str] = {}

    def set_harnesses(self, harnesses, selected_id: str | None, *, allow_none: bool = False) -> None:
        self.menu.delete(0, "end")
        self.label_to_id.clear()
        self.id_to_label.clear()
        if allow_none:
            self.menu.add_command(label="Not configured", command=lambda: self.variable.set("Not configured"))
        for harness_id, harness in harnesses.items():
            label = harness.display_name
            self.label_to_id[label] = harness_id
            self.id_to_label[harness_id] = label
            self.menu.add_command(label=label, command=lambda value=label: self.variable.set(value))
        if selected_id in self.id_to_label:
            self.variable.set(self.id_to_label[selected_id])
        elif allow_none:
            self.variable.set("Not configured")
        elif self.id_to_label:
            self.variable.set(next(iter(self.id_to_label.values())))
        else:
            self.variable.set("No harnesses configured")

    def selected_id(self) -> str | None:
        return self.label_to_id.get(self.variable.get())


def _harness_slug(text: str) -> str:
    import re
    value = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return value or "agent_harness"


NO_LOCAL_MODEL_NOTE = (
    "Harness only: no local model is started for Agent. The model chosen here is kept "
    "for when you switch to Harness + local inference."
)
LAUNCH_CHOICES = (
    ("Harness + local inference", True),
    ("Harness only", False),
)
LAUNCH_HELP = (
    "Harness only starts just the agent, which uses the providers set up inside it. "
    "Harness + local inference starts the local llama.cpp server with the Agent model first. "
    "You can also switch this on the main window."
)


class CustomHarnessDialog(tk.Toplevel):
    """Create or edit a harness from already configured services."""

    def __init__(self, parent, config: AppConfig, harnesses, on_saved, existing: HarnessConfig | None = None):
        super().__init__(parent)
        self.title("Edit Agent Harness" if existing else "Add Custom Agent Harness")
        self.transient(parent)
        self.grab_set()
        self.config_data = config
        self.existing = existing
        self.existing_ids = set(harnesses)
        self.on_saved = on_saved
        prompt_service = config.settings.prompt_workshop.service
        self.services = available_custom_harness_services(config.services, prompt_helper_service=prompt_service)
        self.name_var = tk.StringVar(value=existing.display_name if existing else "")
        self.service_vars = {
            sid: tk.BooleanVar(value=bool(existing and sid in existing.services))
            for sid in self.services
        }
        self.open_var = tk.StringVar(value="None")
        self.open_label_to_id: dict[str, str] = {}
        self.uses_model_var = tk.BooleanVar(value=existing.uses_local_model if existing else True)

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(1, weight=1)
        ttk.Label(outer, text="Harness name").grid(row=0, column=0, sticky="w", padx=(0, 12), pady=6)
        ttk.Entry(outer, textvariable=self.name_var).grid(row=0, column=1, sticky="ew", pady=6)
        ttk.Label(outer, text="Services", font="AppHeading").grid(row=1, column=0, columnspan=2, sticky="w", pady=(12, 6))

        services_scroll = ScrollableFrame(outer)
        services_scroll.grid(row=2, column=0, columnspan=2, sticky="nsew")
        services_frame = services_scroll.body
        outer.rowconfigure(2, weight=1)
        if not self.services:
            ttk.Label(
                services_frame,
                text="No suitable services are set up yet. Use Add an Agent to set one up first.",
                style="Muted.TLabel",
                wraplength=600,
            ).pack(anchor="w", pady=10)
        else:
            for sid, service in self.services.items():
                ttk.Checkbutton(
                    services_frame,
                    text=f"{service.display_name}  [{sid}]",
                    variable=self.service_vars[sid],
                    command=self._refresh_open_menu,
                ).pack(anchor="w", pady=3)

        ttk.Label(outer, text="Open when ready").grid(row=3, column=0, sticky="w", padx=(0, 12), pady=(12, 6))
        self.open_button = ttk.Menubutton(outer, textvariable=self.open_var, direction="below")
        self.open_menu = tk.Menu(self.open_button, tearoff=False)
        self.open_button.configure(menu=self.open_menu)
        self.open_button.grid(row=3, column=1, sticky="ew", pady=(12, 6))
        self._refresh_open_menu(existing.open_service if existing else None)

        ttk.Checkbutton(
            outer, text="Start with local inference (Harness + local inference)",
            variable=self.uses_model_var,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Label(
            outer,
            text="Untick to start only the agent (Harness only). Online providers and keys are set up inside the agent, not here.",
            style="Muted.TLabel", wraplength=620,
        ).grid(row=5, column=0, columnspan=2, sticky="w", pady=(2, 0))

        actions = ttk.Frame(outer)
        actions.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(16, 0))
        actions.columnconfigure(0, weight=1)
        ttk.Button(actions, text="Cancel", command=self.destroy).grid(row=0, column=1, padx=4)
        ttk.Button(actions, text="Save harness", style="Primary.TButton", command=self._save).grid(row=0, column=2, padx=(4, 0))
        style_classic(self)
        fit_window_to_screen(self, preferred_width=720, preferred_height=560, min_width=620, min_height=420)

    def _selected_services(self) -> tuple[str, ...]:
        return tuple(sid for sid, var in self.service_vars.items() if var.get())

    def _refresh_open_menu(self, selected_id: str | None = None):
        selected_id = selected_id or self.open_label_to_id.get(self.open_var.get())
        self.open_menu.delete(0, "end")
        self.open_label_to_id = {"None": ""}
        self.open_menu.add_command(label="None", command=lambda: self.open_var.set("None"))
        for sid in self._selected_services():
            service = self.services[sid]
            label = service.display_name
            self.open_label_to_id[label] = sid
            self.open_menu.add_command(label=label, command=lambda v=label: self.open_var.set(v))
        if selected_id:
            service = self.services.get(selected_id)
            if service and selected_id in self._selected_services():
                self.open_var.set(service.display_name)
                return
        self.open_var.set("None")

    def _save(self):
        name = self.name_var.get().strip()
        services = self._selected_services()
        if not name:
            messagebox.showerror("Agent Harness", "Enter a harness name.", parent=self)
            return
        if not services:
            messagebox.showerror("Agent Harness", "Select at least one service.", parent=self)
            return
        if self.existing:
            harness_id = self.existing.id
        else:
            base = _harness_slug(name)
            harness_id = base
            suffix = 2
            while harness_id in self.existing_ids:
                harness_id = f"{base}_{suffix}"
                suffix += 1
        open_service = self.open_label_to_id.get(self.open_var.get()) or None
        harness = HarnessConfig(
            id=harness_id,
            display_name=name,
            services=services,
            open_service=open_service,
            uses_local_model=self.uses_model_var.get(),
        )
        self.on_saved(harness)
        self.destroy()


class SettingsWindow(tk.Toplevel):
    def __init__(self, parent, config_dir: Path, config: AppConfig, on_saved, *, initial_tab=None, model_id=None):
        super().__init__(parent)
        self.title("AI Control Centre Settings")
        self.transient(parent)
        self.config_dir = config_dir
        self.state_data = _PreferenceState(config_dir, config)
        self.on_saved = on_saved
        self.model_vars: dict[str, tk.StringVar] = {}
        self.model_menus: dict[str, ModelMenu] = {}
        self.model_warning_labels: dict[str, ttk.Label] = {}
        self.tuning_return_tab = None
        self.harness_var = tk.StringVar()
        self.harness_menu: HarnessMenu | None = None
        self.prompt_model_var = tk.StringVar()
        self.root_var = tk.StringVar(value="\n".join(str(p) for p in self.state_data.roots))
        self.scan_status = tk.StringVar(value=f"{len(self.state_data.models)} model(s) discovered")
        self.prompt_enabled_var = tk.BooleanVar(value=self.state_data.prompt_enabled)
        self.auto_var = tk.BooleanVar(value=self.state_data.auto_lightest)
        self.mode_var = tk.StringVar(value=self.state_data.processing_mode)
        self.keep_var = tk.BooleanVar(value=self.state_data.keep_loaded)
        self.gpu_layers_var = tk.StringVar(value="Auto" if self.state_data.gpu_layers is None else str(self.state_data.gpu_layers))
        self.context_var = tk.StringVar(value=str(self.state_data.context_length))
        self.port_var = tk.StringVar(value=str(self.state_data.port))
        self.timeout_var = tk.StringVar(value=str(self.state_data.startup_timeout))
        self.cache_k_var = tk.StringVar(value=self.state_data.cache_type_k)
        self.cache_v_var = tk.StringVar(value=self.state_data.cache_type_v)
        self.advanced_visible = False
        self.appearance_vars = {key: tk.StringVar(self, value=str(value))
                                for key, value in {**DEFAULT_APPEARANCE, **config.settings.appearance}.items()}
        self._build()
        if model_id in self.tuning.models:
            self.tuning.select_model(model_id, force=True)
        if initial_tab == 'tuning':
            self.notebook.select(self.tuning_scroll)
        style_classic(self)
        fit_window_to_screen(self, preferred_width=1040, preferred_height=940, min_width=820, min_height=620, margin_y=110)
        self.protocol('WM_DELETE_WINDOW', self._cancel)

    def _build(self) -> None:
        outer = ttk.Frame(self, padding=12)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)
        self.notebook = ttk.Notebook(outer)
        self.notebook.grid(row=0, column=0, sticky="nsew")
        models = ttk.Frame(self.notebook, padding=12)
        tasks = ttk.Frame(self.notebook, padding=12)
        harnesses = ttk.Frame(self.notebook, padding=12)
        prompt = ttk.Frame(self.notebook, padding=12)
        self.models_tab = models
        self.tasks_tab = tasks
        self.notebook.add(models, text="Models")
        self.notebook.add(tasks, text="Task Defaults")
        self.notebook.add(harnesses, text="Agent Harnesses")
        self.notebook.add(prompt, text="Prompt Helper")
        self.tuning_scroll = ScrollableFrame(self.notebook)
        self.tuning = ModelTuningPanel(self.tuning_scroll.body, self.config_dir, self.state_data.config,
                                      self._model_tuning_saved, self._launch_tuned)
        self.tuning.pack(fill='both', expand=True)
        self.notebook.add(self.tuning_scroll, text='Model tuning')
        appearance = ttk.Frame(self.notebook, padding=16)
        self.notebook.add(appearance, text='Appearance')
        self._build_appearance(appearance)
        self._build_models(models)
        self._build_tasks(tasks)
        self._build_harnesses(harnesses)
        self._build_prompt(prompt)

        buttons = ttk.Frame(outer)
        buttons.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        buttons.columnconfigure(0, weight=1)
        self.close_button = ttk.Button(buttons, text="Close", command=self._footer_close)
        self.close_button.grid(row=0, column=1, padx=4)
        self.save_button = ttk.Button(buttons, text="Save settings", style="Primary.TButton", command=self._footer_save)
        self.save_button.grid(row=0, column=2, padx=(4, 0))
        self.notebook.bind("<<NotebookTabChanged>>", self._update_footer_actions, add="+")
        self.after_idle(self._update_footer_actions)

    def _build_models(self, parent) -> None:
        parent.columnconfigure(0, weight=1)
        ttk.Label(parent, text="LLM model roots", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(parent, text="One directory per line. Model discovery is recursive.").grid(row=1, column=0, sticky="w", pady=(2, 6))
        self.root_text = tk.Text(parent, height=5, wrap="none")
        self.root_text.grid(row=2, column=0, sticky="ew")
        self.root_text.insert("1.0", self.root_var.get())
        row = ttk.Frame(parent)
        row.grid(row=3, column=0, sticky="ew", pady=8)
        ttk.Button(row, text="Browse…", command=self._browse_model_root).pack(side="left")
        ttk.Button(row, text="Rescan Models", command=self._rescan).pack(side="left", padx=(8, 0))
        ttk.Label(row, textvariable=self.scan_status).pack(side="left", padx=10)
        self.model_list = tk.Listbox(parent, height=16, exportselection=False)
        self.model_list.grid(row=4, column=0, sticky="nsew", pady=(4, 0))
        model_actions = ttk.Frame(parent)
        model_actions.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(
            model_actions,
            text="Tune selected model…",
            style="Primary.TButton",
            command=self._tune_selected_model,
        ).pack(side="left")
        ttk.Label(
            model_actions,
            text="Models marked TUNING REQUIRED must be reviewed before they can be used as task defaults.",
            style="Muted.TLabel",
        ).pack(side="left", padx=(10, 0))
        parent.rowconfigure(4, weight=1)
        self._refresh_model_list()

    def _build_tasks(self, parent) -> None:
        parent.columnconfigure(2, weight=1)
        ttk.Label(parent, text="Default model for each task", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 12))
        labels = {"coding": "Coding", "chat": "Chat", "agent": "Agent"}
        for row, task in enumerate(_TASKS, start=1):
            ttk.Label(parent, text=labels[task]).grid(row=row, column=0, sticky="w", pady=6, padx=(0, 12))
            warning = ttk.Label(parent, text="!", style="Accent.TLabel", cursor="hand2")
            warning.grid(row=row, column=1, sticky="e", padx=(0, 8))
            warning.bind("<Button-1>", lambda _event, task_id=task: self._offer_tune_task_model(task_id))
            HoverTip(warning, "Selected model is not tuned. Click to tune now.")
            self.model_warning_labels[task] = warning
            variable = tk.StringVar()
            variable.trace_add("write", lambda *_args, task_id=task: self._update_task_tuning_warning(task_id))
            menu = ModelMenu(parent, variable)
            menu.grid(row=row, column=2, sticky="ew", pady=6)
            self.model_vars[task] = variable
            self.model_menus[task] = menu
            warning.grid_remove()
        ttk.Separator(parent).grid(row=4, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(parent, text="Agent harness").grid(row=5, column=0, sticky="w", pady=6, padx=(0, 12))
        self.harness_menu = HarnessMenu(parent, self.harness_var)
        self.harness_menu.grid(row=5, column=1, columnspan=2, sticky="ew", pady=6)
        self.harness_menu.set_harnesses(self.state_data.harnesses, self.state_data.agent_harness, allow_none=True)
        ttk.Label(parent, text="The harness supplies the agent's runtime and interface. With local inference, Agent uses the model chosen above.", style="Muted.TLabel", wraplength=620).grid(row=6, column=0, columnspan=3, sticky="w", pady=(2, 0))
        self.agent_model_note = ttk.Label(parent, text=NO_LOCAL_MODEL_NOTE, style="Muted.TLabel", wraplength=620)
        self.agent_model_note.grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 0))
        ttk.Label(parent, text="Agent starts as").grid(row=8, column=0, sticky="nw", pady=(10, 6), padx=(0, 12))
        launch = ttk.Frame(parent)
        launch.grid(row=8, column=1, columnspan=2, sticky="w", pady=(10, 6))
        self.agent_launch_var = tk.BooleanVar(value=True)
        self.agent_launch_radios = []
        for column, (label, value) in enumerate(LAUNCH_CHOICES):
            radio = ttk.Radiobutton(launch, text=label, value=value, variable=self.agent_launch_var,
                                    command=self._agent_launch_changed)
            radio.grid(row=0, column=column, sticky="w", padx=(0, 16))
            self.agent_launch_radios.append(radio)
        ttk.Label(parent, text=LAUNCH_HELP, style="Muted.TLabel", wraplength=620).grid(
            row=9, column=0, columnspan=3, sticky="w"
        )
        self.harness_var.trace_add("write", lambda *_args: self._harness_choice_changed())
        self._refresh_model_menus()
        self._harness_choice_changed()

    def _build_harnesses(self, parent) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(2, weight=1)
        ttk.Label(parent, text="Agent Harnesses", font=("TkDefaultFont", 11, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            parent,
            text="Add an agent that is installed on this computer, or group services you have already set up. Changes are saved when you save Settings.",
            style="Muted.TLabel",
            wraplength=720,
        ).grid(row=1, column=0, sticky="w", pady=(4, 10))
        self.harness_list = tk.Listbox(parent, height=12, exportselection=False)
        self.harness_list.grid(row=2, column=0, sticky="nsew")
        controls = ttk.Frame(parent)
        controls.grid(row=3, column=0, sticky="ew", pady=10)
        ttk.Button(controls, text="Add an Agent…", style="Primary.TButton", command=self._add_agent).pack(side="left")
        ttk.Button(controls, text="Scan Existing Services", command=self._scan_harnesses).pack(side="left", padx=8)
        ttk.Button(controls, text="Group Services…", command=self._add_custom_harness).pack(side="left")
        ttk.Button(controls, text="Edit", command=self._edit_selected_harness).pack(side="left")
        ttk.Button(controls, text="Remove", command=self._remove_selected_harness).pack(side="left", padx=8)
        self._refresh_harness_list()

    def _refresh_harness_list(self) -> None:
        if not hasattr(self, "harness_list"):
            return
        self.harness_list.delete(0, "end")
        self._harness_ids = []
        state = self.state_data
        pending = {a.service_id: a.preset.agent.launch for a in state.pending_agents if a.preset.agent}
        for harness_id, harness in state.harnesses.items():
            summary = harness_summary(harness, state.config.services, pending)
            self.harness_list.insert("end", f"{harness.display_name}  -  {summary}")
            self._harness_ids.append(harness_id)
        if self._harness_ids:
            self.harness_list.selection_set(0)

    def _refresh_harness_menu(self) -> None:
        if self.harness_menu is None:
            return
        selected = self.harness_menu.selected_id() or self.state_data.agent_harness
        self.harness_menu.set_harnesses(self.state_data.harnesses, selected, allow_none=True)

    def _scan_harnesses(self) -> None:
        discovered = discover_agent_harnesses(self.state_data.config.services, self.state_data.harnesses)
        added = [hid for hid in discovered if hid not in self.state_data.harnesses]
        self.state_data.harnesses = discovered
        self._refresh_harness_list()
        self._refresh_harness_menu()
        if added:
            messagebox.showinfo("Agent Harnesses", f"Found {len(added)} new harness suggestion(s). Review and save settings to keep them.", parent=self)
        else:
            messagebox.showinfo("Agent Harnesses", "No new recognised harnesses were found. You can add a custom harness from configured services.", parent=self)

    def _store_harness(self, harness: HarnessConfig) -> None:
        self.state_data.harnesses[harness.id] = harness
        if self.state_data.agent_harness is None:
            self.state_data.agent_harness = harness.id
        self._refresh_harness_list()
        self._refresh_harness_menu()

    def _add_custom_harness(self) -> None:
        CustomHarnessDialog(self, self.state_data.config, self.state_data.harnesses, self._store_harness)

    def _add_agent(self) -> None:
        state = self.state_data
        AddAgentDialog(
            self, state.config.services, state.harnesses, state.pending_agents,
            on_added=self._store_pending_agent, on_use_existing=self._use_harness,
            prompt_service=state.config.settings.prompt_workshop.service,
        )

    def _choose_harness(self, harness: HarnessConfig) -> None:
        """Offer the harness and select it for the Agent task."""
        state = self.state_data
        state.harnesses[harness.id] = harness
        state.agent_harness = harness.id
        self._refresh_harness_list()
        if self.harness_menu is not None:
            self.harness_menu.set_harnesses(state.harnesses, harness.id, allow_none=True)

    def _use_harness(self, harness: HarnessConfig) -> None:
        self._choose_harness(harness)

    def _store_pending_agent(self, agent: PendingAgent) -> None:
        state = self.state_data
        state.pending_agents = [a for a in state.pending_agents if a.service_id != agent.service_id]
        state.pending_agents.append(agent)
        self._choose_harness(agent.harness)

    def _selected_harness_id(self) -> str | None:
        if not hasattr(self, "harness_list"):
            return None
        selection = self.harness_list.curselection()
        if not selection:
            return None
        index = selection[0]
        return self._harness_ids[index] if index < len(self._harness_ids) else None

    def _edit_selected_harness(self) -> None:
        harness_id = self._selected_harness_id()
        if harness_id is None:
            return
        CustomHarnessDialog(
            self, self.state_data.config, self.state_data.harnesses,
            self._store_harness, self.state_data.harnesses[harness_id],
        )

    def _remove_selected_harness(self) -> None:
        harness_id = self._selected_harness_id()
        if harness_id is None:
            return
        harness = self.state_data.harnesses[harness_id]
        active = self.harness_menu.selected_id() if self.harness_menu is not None else self.state_data.agent_harness
        unsaved = any(a.harness.id == harness_id for a in self.state_data.pending_agents)
        lines = [f"Remove '{harness.display_name}' from the list of agents?"]
        if harness_id == active:
            lines.append(
                "It is the agent currently chosen for Agent, so Agent will be unavailable "
                "until you choose another."
            )
        if unsaved:
            lines.append("It has not been saved yet, so removing it simply discards it.")
        else:
            lines.append("Its program is not uninstalled and its service stays in your configuration.")
        if not messagebox.askyesno("Remove Agent", "\n\n".join(lines), parent=self):
            return
        self.state_data.harnesses.pop(harness_id, None)
        if self.state_data.agent_harness == harness_id:
            self.state_data.agent_harness = None
        self._refresh_harness_list()
        self._refresh_harness_menu()

    def _build_prompt(self, parent) -> None:
        parent.columnconfigure(1, weight=1)
        row = 0
        ttk.Label(parent, text="Prompt Helper", font=("TkDefaultFont", 11, "bold")).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 12)); row += 1
        ttk.Checkbutton(parent, text="Enable Prompt Helper", variable=self.prompt_enabled_var, command=self._update_prompt_controls).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 8)); row += 1
        ttk.Label(parent, text="Model").grid(row=row, column=0, sticky="w", pady=5)
        self.prompt_model_menu = ModelMenu(parent, self.prompt_model_var)
        self.prompt_model_menu.grid(row=row, column=1, sticky="ew", pady=5); row += 1
        ttk.Checkbutton(parent, text="Automatically use lightest suitable model", variable=self.auto_var).grid(row=row, column=0, columnspan=2, sticky="w", pady=5); row += 1
        ttk.Label(parent, text="Processing").grid(row=row, column=0, sticky="nw", pady=5)
        modes = ttk.Frame(parent); modes.grid(row=row, column=1, sticky="w", pady=5)
        for text, value in (("CPU - lowest VRAM use", "cpu"), ("GPU - faster response", "gpu"), ("Auto - balance performance and VRAM", "auto")):
            ttk.Radiobutton(modes, text=text, value=value, variable=self.mode_var).pack(anchor="w")
        row += 1
        ttk.Checkbutton(parent, text="Keep Prompt Helper loaded after use", variable=self.keep_var).grid(row=row, column=0, columnspan=2, sticky="w", pady=5); row += 1
        self.advanced_button = ttk.Button(parent, text="Advanced >", command=self._toggle_advanced)
        self.advanced_button.grid(row=row, column=0, columnspan=2, sticky="w", pady=(10, 5)); row += 1
        self.advanced = ttk.LabelFrame(parent, text="Advanced Prompt Helper", padding=10)
        self.advanced.grid(row=row, column=0, columnspan=2, sticky="ew")
        self.advanced.columnconfigure(1, weight=1)
        fields = (
            ("GPU layers", self.gpu_layers_var),
            ("Context length", self.context_var),
            ("Port", self.port_var),
            ("Startup timeout (s)", self.timeout_var),
        )
        for i, (label, var) in enumerate(fields):
            ttk.Label(self.advanced, text=label).grid(row=i, column=0, sticky="w", pady=4, padx=(0, 10))
            ttk.Entry(self.advanced, textvariable=var).grid(row=i, column=1, sticky="ew", pady=4)
        ttk.Label(self.advanced, text="KV cache K").grid(row=4, column=0, sticky="w", pady=4)
        ttk.OptionMenu(self.advanced, self.cache_k_var, self.cache_k_var.get(), *_CACHE_CHOICES).grid(row=4, column=1, sticky="ew", pady=4)
        ttk.Label(self.advanced, text="KV cache V").grid(row=5, column=0, sticky="w", pady=4)
        ttk.OptionMenu(self.advanced, self.cache_v_var, self.cache_v_var.get(), *_CACHE_CHOICES).grid(row=5, column=1, sticky="ew", pady=4)
        ttk.Button(self.advanced, text="Restore recommended defaults", command=self._restore_prompt_defaults).grid(row=6, column=0, columnspan=2, sticky="w", pady=(8, 0))
        self.advanced.grid_remove()
        self._refresh_prompt_menu()
        self._update_prompt_controls()

    def _update_prompt_controls(self) -> None:
        state = "normal" if self.prompt_enabled_var.get() else "disabled"
        self.prompt_model_menu.configure(state=state)
        self.advanced_button.configure(state=state)
        if not self.prompt_enabled_var.get():
            self.advanced.grid_remove()
            self.advanced_visible = False
            self.advanced_button.configure(text="Advanced >")

    def _toggle_advanced(self) -> None:
        self.advanced_visible = not self.advanced_visible
        if self.advanced_visible:
            self.advanced.grid()
            self.advanced_button.configure(text="Advanced v")
        else:
            self.advanced.grid_remove()
            self.advanced_button.configure(text="Advanced >")

    def _restore_prompt_defaults(self) -> None:
        self.gpu_layers_var.set("Auto")
        self.context_var.set("4096")
        self.port_var.set("8081")
        self.timeout_var.set("60")
        self.cache_k_var.set("q8_0")
        self.cache_v_var.set("q8_0")

    def _browse_model_root(self) -> None:
        _append_model_root(self, self.root_text)

    def _roots_from_text(self) -> tuple[Path, ...]:
        values = [line.strip() for line in self.root_text.get("1.0", "end-1c").splitlines() if line.strip()]
        if not values:
            raise ValueError("At least one model root is required")
        return tuple(Path(value).expanduser() for value in values)

    def _rescan(self) -> None:
        if self.tuning.dirty and not messagebox.askyesno('Unsaved model settings', 'Rescanning will discard unsaved model changes. Continue?', parent=self):
            return
        try:
            roots = self._roots_from_text()
            self.state_data.scan(roots)
        except Exception as exc:
            messagebox.showerror("Rescan Models", str(exc), parent=self)
            return
        self.scan_status.set(f"{len(self.state_data.models)} model(s) discovered")
        self._refresh_model_list()
        self._refresh_model_menus()
        self._refresh_prompt_menu()
        self.tuning.set_models(self.state_data.models)

    def _refresh_model_list(self) -> None:
        self.model_list.delete(0, "end")
        self._model_list_ids: list[str] = []
        for model_id, model in self.state_data.models.items():
            if not model.complete:
                status = "MISSING" if not model.discovered else "INCOMPLETE"
            elif model.tuning_reviewed:
                status = "TUNED"
            else:
                status = "TUNING REQUIRED"
            self.model_list.insert("end", f"[{status}] {_model_label(model)}")
            self._model_list_ids.append(model_id)
        if self.model_list.size():
            self.model_list.selection_set(0)

    def _tune_selected_model(self) -> None:
        selection = self.model_list.curselection()
        if not selection:
            messagebox.showinfo("Model tuning", "Select a model first.", parent=self)
            return
        index = selection[0]
        if index >= len(self._model_list_ids):
            return
        model_id = self._model_list_ids[index]
        model = self.state_data.models.get(model_id)
        if model is None or not model.complete:
            messagebox.showinfo(
                "Model tuning",
                "Only complete local GGUF models can be tuned. Check the model path or finish copying/downloading the model, then rescan.",
                parent=self,
            )
            return
        self.tuning_return_tab = self.models_tab
        self.notebook.select(self.tuning_scroll)
        self.tuning.select_model(model_id)

    def _agent_uses_local_model(self) -> bool:
        harness_id = self.harness_menu.selected_id() if self.harness_menu is not None else None
        harness = self.state_data.harnesses.get(harness_id) if harness_id else None
        return harness is None or starts_local_inference(harness, self.state_data.config.services)

    def _harness_choice_changed(self) -> None:
        """Show the chosen harness's own launch configuration."""
        harness_id = self.harness_menu.selected_id() if self.harness_menu is not None else None
        harness = self.state_data.harnesses.get(harness_id) if harness_id else None
        if hasattr(self, "agent_launch_var"):
            required = harness is not None and harness_requires_local_inference(harness, self.state_data.config.services)
            self.agent_launch_var.set(self._agent_uses_local_model())
            for radio, (_label, value) in zip(self.agent_launch_radios, LAUNCH_CHOICES):
                disabled = harness is None or (required and not value)
                radio.configure(state="disabled" if disabled else "normal")
        self._update_agent_model_state()

    def _agent_launch_changed(self) -> None:
        harness_id = self.harness_menu.selected_id() if self.harness_menu is not None else None
        harness = self.state_data.harnesses.get(harness_id) if harness_id else None
        if harness is not None:
            self.state_data.harnesses[harness_id] = dc_replace(harness, uses_local_model=bool(self.agent_launch_var.get()))
        self._update_agent_model_state()

    def _update_agent_model_state(self) -> None:
        menu = self.model_menus.get("agent")
        note = getattr(self, "agent_model_note", None)
        if menu is None or note is None:
            return
        uses_model = self._agent_uses_local_model()
        menu.configure(state="normal" if uses_model else "disabled")
        if uses_model:
            note.grid_remove()
        else:
            note.grid()
        self._update_task_tuning_warning("agent")

    def _refresh_model_menus(self) -> None:
        for task, menu in self.model_menus.items():
            selected = menu.selected_id() or self.state_data.task_models.get(task)
            menu.set_models(self.state_data.models, selected, allow_none=(task == "agent"))
            self._update_task_tuning_warning(task)

    def _update_task_tuning_warning(self, task: str) -> None:
        warning = self.model_warning_labels.get(task)
        menu = self.model_menus.get(task)
        if warning is None or menu is None:
            return
        model_id = menu.selected_id()
        model = self.state_data.models.get(model_id) if model_id else None
        if task == "agent" and not self._agent_uses_local_model():
            warning.grid_remove()
        elif model is not None and model.complete and not model.tuning_reviewed:
            warning.grid()
        else:
            warning.grid_remove()

    def _offer_tune_task_model(self, task: str) -> None:
        menu = self.model_menus.get(task)
        model_id = menu.selected_id() if menu is not None else None
        model = self.state_data.models.get(model_id) if model_id else None
        if model is None or not model.complete or model.tuning_reviewed:
            self._update_task_tuning_warning(task)
            return
        if not messagebox.askyesno(
            "Model tuning",
            f"{model.display_name} is not tuned for this computer.\n\nTune it now?",
            parent=self,
        ):
            return
        self.tuning_return_tab = self.tasks_tab
        self.notebook.select(self.tuning_scroll)
        self.tuning.select_model(model_id)

    def _model_tuning_saved(self) -> None:
        try:
            fresh = load_app_config(self.config_dir)
            self.state_data.config = fresh
            self.state_data.models = dict(fresh.models)
        except Exception:
            pass
        self._refresh_model_list()
        self._refresh_model_menus()
        self._refresh_prompt_menu()
        self.on_saved()

    def _refresh_prompt_menu(self) -> None:
        selected = self.prompt_model_menu.selected_id() if hasattr(self, "prompt_model_menu") else None
        if selected is None:
            selected = self.state_data.prompt_model
        self.prompt_model_menu.set_models(self.state_data.models, selected, allow_none=True)

    def _collect(self) -> None:
        self.state_data.roots = list(self._roots_from_text())
        harness_id = self.harness_menu.selected_id() if self.harness_menu is not None else None
        self.state_data.agent_harness = harness_id
        selected_task_models = {}
        for task, menu in self.model_menus.items():
            model_id = menu.selected_id()
            if task == "agent" and harness_id is None:
                self.state_data.task_models[task] = None
                continue
            if task == "agent" and not self._agent_uses_local_model():
                # Kept for if the user switches back, but not required to be tuned.
                self.state_data.task_models[task] = model_id
                continue
            if model_id is not None:
                selected_task_models[task] = model_id
                self.state_data.task_models[task] = model_id
            else:
                self.state_data.task_models[task] = None
        fresh = load_app_config(self.config_dir)
        unconfigured = [
            fresh.models[mid].display_name if mid in fresh.models else mid
            for mid in dict.fromkeys(selected_task_models.values())
            if mid not in fresh.models or not fresh.models[mid].tuning_reviewed
        ]
        if unconfigured:
            raise ValueError(
                "Configure selected task model(s) under Model tuning before saving: "
                + ", ".join(unconfigured)
            )
        self.state_data.prompt_enabled = self.prompt_enabled_var.get()
        self.state_data.prompt_model = self.prompt_model_menu.selected_id()
        self.state_data.auto_lightest = self.auto_var.get()
        if self.state_data.prompt_enabled and not self.state_data.auto_lightest and self.state_data.prompt_model is None:
            raise ValueError("Choose a Prompt Helper model or enable automatic lightest-model selection")
        self.state_data.processing_mode = self.mode_var.get()
        self.state_data.keep_loaded = self.keep_var.get()
        layers_text = self.gpu_layers_var.get().strip().lower()
        self.state_data.gpu_layers = None if layers_text in {"", "auto"} else int(layers_text)
        if self.state_data.gpu_layers is not None and self.state_data.gpu_layers < 0:
            raise ValueError("GPU layers must be Auto or zero/greater")
        self.state_data.context_length = int(self.context_var.get())
        self.state_data.port = int(self.port_var.get())
        self.state_data.startup_timeout = float(self.timeout_var.get())
        self.state_data.cache_type_k = self.cache_k_var.get().strip()
        self.state_data.cache_type_v = self.cache_v_var.get().strip()
        if self.state_data.context_length < 512:
            raise ValueError("Context length must be at least 512")
        if not 1 <= self.state_data.port <= 65535:
            raise ValueError("Port must be between 1 and 65535")
        if self.state_data.startup_timeout <= 0:
            raise ValueError("Startup timeout must be positive")

    def _tuning_tab_active(self) -> bool:
        try:
            return self.notebook.select() == str(self.tuning_scroll)
        except tk.TclError:
            return False

    def _update_footer_actions(self, _event=None) -> None:
        if not hasattr(self, "save_button"):
            return
        if self._tuning_tab_active():
            self.save_button.configure(text="Save model tuning", command=self._footer_save)
            if self.tuning_return_tab is self.tasks_tab:
                self.close_button.configure(text="Back to Task Defaults", command=self._footer_close)
            elif self.tuning_return_tab is self.models_tab:
                self.close_button.configure(text="Back to Models", command=self._footer_close)
            else:
                self.close_button.configure(text="Close", command=self._footer_close)
        else:
            self.save_button.configure(text="Save settings", command=self._footer_save)
            self.close_button.configure(text="Close", command=self._footer_close)

    def _footer_save(self) -> None:
        if not self._tuning_tab_active():
            self._save()
            return
        if not self.tuning.save(launch=False):
            return
        destination = self.tuning_return_tab
        self.tuning_return_tab = None
        if destination is not None:
            self.notebook.select(destination)
        self._update_footer_actions()

    def _footer_close(self) -> None:
        if self._tuning_tab_active() and self.tuning_return_tab is not None:
            if self.tuning.dirty and not messagebox.askyesno(
                "Unsaved model settings",
                "Return without saving these model settings?",
                parent=self,
            ):
                return
            destination = self.tuning_return_tab
            self.tuning_return_tab = None
            self.tuning.dirty = False
            self.notebook.select(destination)
            self._update_footer_actions()
            return
        self._cancel()

    def _save(self) -> None:
        if getattr(self._root(), 'operation_busy', False) or getattr(self._root(), 'prompt_busy', False):
            messagebox.showinfo('Settings', 'Wait for the current operation to finish before saving.', parent=self)
            return
        try:
            appearance = self._appearance_values()
            self._collect()
            if self.tuning.dirty and not self.tuning.save():
                return
            self.state_data.save()
            save_appearance(self.config_dir, appearance)
        except Exception as exc:
            messagebox.showerror("Settings", str(exc), parent=self)
            return
        self.on_saved()
        self.destroy()


    def _cancel(self):
        if self.tuning.dirty and not messagebox.askyesno('Unsaved model settings', 'Discard unsaved model changes and close?', parent=self):
            return
        self.destroy()

    def _launch_tuned(self, model_id):
        root = self._root()
        self.destroy()
        root.after_idle(lambda: root._launch_tuned_model(model_id))

    def _appearance_values(self):
        values = {key: var.get() for key, var in self.appearance_vars.items()}
        values['font_size'] = int(values['font_size'])
        return validate_appearance(values)

    def _save_appearance(self):
        if getattr(self._root(), 'operation_busy', False) or getattr(self._root(), 'prompt_busy', False):
            messagebox.showinfo('Appearance', 'Wait for the current operation to finish before saving.', parent=self)
            return
        try:
            save_appearance(self.config_dir, self._appearance_values())
            self.on_saved()
        except Exception as exc:
            messagebox.showerror('Appearance', str(exc), parent=self)

    def _build_appearance(self, frame):
        frame.columnconfigure(1, weight=1)
        ttk.Label(frame, text='gbhobbytech', font='AppHeading').grid(row=0, column=0, columnspan=3, sticky='w')
        ttk.Label(frame, text='Default deep blue and copper palette with graphite text and clean panel surfaces.', style='Muted.TLabel').grid(row=1, column=0, columnspan=3, sticky='w', pady=(4, 18))
        ttk.Label(frame, text='Appearance').grid(row=2, column=0, sticky='w', padx=(0, 16))
        ttk.OptionMenu(frame, self.appearance_vars['mode'], self.appearance_vars['mode'].get(), *APPEARANCE_MODES).grid(row=2, column=1, sticky='w', pady=8)
        for row, key, title in ((3, 'primary', 'Primary colour'), (4, 'accent', 'Accent colour')):
            ttk.Label(frame, text=title).grid(row=row, column=0, sticky='w')
            ttk.Entry(frame, textvariable=self.appearance_vars[key]).grid(row=row, column=1, sticky='ew', pady=8)
            ttk.Button(frame, text='Choose…', command=lambda k=key: self._pick_colour(k)).grid(row=row, column=2, padx=10)
        ttk.Label(frame, text='Text size (points)').grid(row=5, column=0, sticky='w')
        ttk.Spinbox(frame, from_=9, to=14, textvariable=self.appearance_vars['font_size'], width=8).grid(row=5, column=1, sticky='w', pady=8)
        ttk.Label(frame, text='Uses the Enlighten UI design system. "system" follows your desktop\'s light or dark setting. '
                 'The font is chosen by Enlighten UI from those installed (Aptos, Noto Sans or DejaVu Sans on most Linux desktops).\n'
                 'Colour changes apply across the main window, settings and text editors.', wraplength=720, style='Muted.TLabel').grid(row=6, column=0, columnspan=3, sticky='w', pady=18)
        controls = ttk.Frame(frame)
        controls.grid(row=7, column=0, columnspan=3, sticky='w')
        ttk.Button(controls, text='Apply and save appearance', style='Primary.TButton', command=self._save_appearance).pack(side='left')
        ttk.Button(controls, text='Restore defaults', command=self._reset_appearance).pack(side='left', padx=10)

    def _pick_colour(self, key):
        try:
            current = self.appearance_vars[key].get()
            chosen = colorchooser.askcolor(current, parent=self, title='Choose colour')[1]
        except tk.TclError:
            chosen = colorchooser.askcolor(parent=self, title='Choose colour')[1]
        if chosen:
            self.appearance_vars[key].set(chosen)

    def _reset_appearance(self):
        for key, value in DEFAULT_APPEARANCE.items():
            self.appearance_vars[key].set(str(value))

class ChoiceList(ttk.Frame):
    """A short in-window list for choosing one item.

    Used by the Setup Wizard instead of drop-down menus: on some Linux
    desktops (seen on Pop!_OS 24.04) Tk pop-up menus open detached from the
    window, at the corner of the screen. A list inside the window cannot.
    """

    def __init__(self, parent, *, height: int = 4):
        super().__init__(parent)
        self.columnconfigure(0, weight=1)
        self._height = height
        self.listbox = tk.Listbox(self, height=height, exportselection=False, activestyle="none")
        self.listbox.grid(row=0, column=0, sticky="ew")
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=self.scrollbar.set)
        self._ids: list[str | None] = []
        self._enabled = True
        self._normal_colours = {
            "fg": self.listbox.cget("fg"),
            "selectforeground": self.listbox.cget("selectforeground"),
        }

    def _fill(self, items: list[tuple[str | None, str]], selected_id: str | None, empty_text: str) -> None:
        was_enabled = self._enabled
        self.listbox.configure(state="normal")  # a disabled Listbox ignores edits
        try:
            self._fill_items(items, selected_id, empty_text)
        finally:
            self.set_enabled(was_enabled)

    def _fill_items(self, items: list[tuple[str | None, str]], selected_id: str | None, empty_text: str) -> None:
        self.listbox.delete(0, "end")
        self._ids = []
        if not items:
            self.listbox.insert("end", empty_text)
            self.listbox.configure(height=1)
            self.scrollbar.grid_remove()
            return
        for item_id, label in items:
            self.listbox.insert("end", label)
            self._ids.append(item_id)
        self.listbox.configure(height=min(self._height, len(items)))
        if len(items) > self._height:
            self.scrollbar.grid(row=0, column=1, sticky="ns")
        else:
            self.scrollbar.grid_remove()
        self.select(selected_id)

    def set_models(self, models, selected_id: str | None, *, allow_none: bool = False) -> None:
        items: list[tuple[str | None, str]] = [(None, "None")] if allow_none else []
        items += [(model_id, _model_label(model)) for model_id, model in models.items() if model.complete]
        self._fill(items, selected_id, "No complete models found - check the model folders above.")

    def set_harnesses(self, harnesses, selected_id: str | None, summaries=None) -> None:
        summaries = summaries or {}
        items = [
            (harness_id, f"{harness.display_name}  -  {summaries[harness_id]}" if harness_id in summaries else harness.display_name)
            for harness_id, harness in harnesses.items()
        ]
        self._fill(items, selected_id, "No harness configured - scan or add one below.")

    def set_enabled(self, enabled: bool) -> None:
        """Grey the list out (keeping its selection) or make it usable again."""
        self._enabled = enabled
        if enabled:
            self.listbox.configure(state="normal", **self._normal_colours)
        else:
            grey = ttk.Style().lookup("Muted.TLabel", "foreground") or "gray50"
            self.listbox.configure(state="disabled", fg=grey, selectforeground=grey)

    def select(self, item_id: str | None) -> None:
        self.listbox.selection_clear(0, "end")
        if item_id in self._ids:
            index = self._ids.index(item_id)
            self.listbox.selection_set(index)
            self.listbox.see(index)

    def selected_id(self) -> str | None:
        selection = self.listbox.curselection()
        if not selection or selection[0] >= len(self._ids):
            return None
        return self._ids[selection[0]]


class SetupWizard(tk.Toplevel):
    """Task-oriented Setup Wizard: environments, software, models, review.

    All decisions live in setup_flow.SetupSession; this window only shows
    and edits its draft. Nothing is saved until Save & Finish, except launch
    settings saved from the model configuration window (as in v1.2).
    """

    _STEP_TITLES = {
        "welcome": (0, "Welcome to AI Control Centre 1.3"),
        "environments": (1, "Environments"),
        "software": (2, "Software"),
        "models": (3, "Models & services - task models"),
        "launch": (3, "Models & services - launch settings"),
        "prompt": (3, "Models & services - Prompt Helper"),
        "review": (4, "Review"),
    }

    def __init__(
        self,
        parent,
        config_dir: Path,
        config: AppConfig,
        on_saved,
        *,
        upgrade_review: bool | None = None,
        start_page: str | None = None,
    ):
        super().__init__(parent)
        self.title("AI Control Centre Setup Wizard")
        self.transient(parent)
        self.on_saved = on_saved
        monitor = create_gpu_monitor(config.settings.gpu_backend)
        try:
            self.session = SetupSession(config_dir, gpu_status=monitor.status if monitor is not None else None)
        except Exception as exc:  # noqa: BLE001 - configuration UI boundary
            messagebox.showerror("Setup Wizard", f"The current configuration could not be loaded:\n\n{exc}", parent=parent)
            self.destroy()
            return
        self.grab_set()
        self.show_welcome = self.session.upgrade_review_pending if upgrade_review is None else upgrade_review
        if start_page is not None:
            self.show_welcome = False  # opened to fix a specific problem
        self.page = ""
        self.status_var = tk.StringVar(value="")
        self.step_var = tk.StringVar(value="")
        self.model_config_window: ModelTuningWindow | None = None
        self.env_vars = {task: tk.BooleanVar(value=self.session.draft.environments.get(task, False)) for task in TASK_IDS}
        self._build()
        sequence = self._sequence()
        self._show(start_page if start_page in sequence else sequence[0])
        style_classic(self)
        fit_window_to_screen(self, preferred_width=900, preferred_height=760, min_width=760, min_height=560, margin_y=110)
        self.protocol("WM_DELETE_WINDOW", self._close_setup)

    # --- Frame and navigation -------------------------------------------------

    def _build(self) -> None:
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(2, weight=1)
        outer.columnconfigure(0, weight=1)
        ttk.Label(outer, text="AI Control Centre Setup", font=("TkDefaultFont", 16, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(outer, textvariable=self.step_var, style="Muted.TLabel").grid(row=1, column=0, sticky="w", pady=(2, 10))
        self.page_host = ttk.Frame(outer)
        self.page_host.grid(row=2, column=0, sticky="nsew")
        self.page_host.rowconfigure(0, weight=1)
        self.page_host.columnconfigure(0, weight=1)
        nav = ttk.Frame(outer)
        nav.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        nav.columnconfigure(1, weight=1)
        self.back = ttk.Button(nav, text="Back", command=self._back)
        self.back.grid(row=0, column=0)
        ttk.Label(nav, textvariable=self.status_var, style="Muted.TLabel").grid(row=0, column=1)
        self.next = ttk.Button(nav, text="Next", style="Primary.TButton", command=self._next)
        self.next.grid(row=0, column=2)

    def _sequence(self) -> list[str]:
        pages = ["welcome"] if self.show_welcome else []
        pages += ["environments", "software"]
        if self.session.draft.needs_llama:
            pages += ["models", "launch"]
            if self.session.prompt_available():
                pages.append("prompt")
        pages.append("review")
        return pages

    def _show(self, page: str) -> None:
        self.page = page
        for child in self.page_host.winfo_children():
            child.destroy()
        frame = ttk.Frame(self.page_host)
        frame.grid(row=0, column=0, sticky="nsew")
        getattr(self, f"_page_{page}")(frame)
        number, title = self._STEP_TITLES[page]
        self.step_var.set(title if number == 0 else f"Step {number} of 4: {title}")
        sequence = self._sequence()
        self.back.configure(state="disabled" if sequence.index(page) == 0 else "normal")
        if page == "welcome":
            self.next.configure(text="Review setup")
        elif page == "review":
            self.next.configure(text="Save & Finish")
        else:
            self.next.configure(text="Next")
        self.status_var.set("")

    def _collect(self) -> bool:
        """Copy the current page's fields into the draft. False keeps the page open."""
        collector = getattr(self, f"_collect_{self.page}", None)
        return True if collector is None else collector() is not False

    def _back(self) -> None:
        if not self._collect():
            return
        sequence = self._sequence()
        index = sequence.index(self.page) if self.page in sequence else 0
        if index > 0:
            self._show(sequence[index - 1])

    def _next(self) -> None:
        if not self._collect():
            return
        if self.page == "review":
            self._finish()
            return
        if not self._confirm_step_issues():
            return
        sequence = self._sequence()
        self._show(sequence[sequence.index(self.page) + 1])

    def _confirm_step_issues(self) -> bool:
        steps = {
            "environments": (STEP_ENVIRONMENTS,),
            "software": (STEP_SOFTWARE,),
            "models": (STEP_MODELS,),
            "launch": (STEP_LAUNCH,),
            "prompt": (STEP_PROMPT,),
        }.get(self.page, ())
        issues = [issue for step in steps for issue in self.session.issues(step)]
        if not issues:
            return True
        general = [issue.message for issue in issues if not issue.environments]
        if general:
            messagebox.showerror("Setup Wizard", "\n\n".join(general), parent=self)
            return False
        affected = sorted({ENVIRONMENT_NAMES[t] for issue in issues for t in issue.environments})
        return messagebox.askyesno(
            "Setup Wizard",
            "\n\n".join(issue.message for issue in issues)
            + f"\n\nIf these are not fixed, {', '.join(affected)} will be saved switched off. Continue anyway?",
            parent=self,
        )

    def _close_setup(self) -> None:
        if messagebox.askyesno(
            "Setup Wizard",
            "Exit setup? Nothing will be saved.\n\nLaunch settings you already saved for a model stay saved.",
            parent=self,
        ):
            self.destroy()

    # --- Welcome (upgrade from v1.2) -------------------------------------------

    def _page_welcome(self, p) -> None:
        p.columnconfigure(0, weight=1)
        p.rowconfigure(2, weight=1)
        ttk.Label(
            p,
            text="Your existing setup keeps working as it is. Version 1.3 adds optional environments, "
                 "including Image with ComfyUI. Keep your current setup, or review it to turn on new features.",
            wraplength=760,
        ).grid(row=0, column=0, sticky="w")
        ttk.Button(p, text="Keep my current setup", style="Primary.TButton", command=self._keep_current).grid(row=1, column=0, sticky="w", pady=12)
        summary = tk.Text(p, height=14, wrap="word")
        summary.grid(row=2, column=0, sticky="nsew")
        summary.insert("1.0", self.session.review().as_text())
        summary.configure(state="disabled")

    def _keep_current(self) -> None:
        try:
            self.session.keep_current()
        except Exception as exc:  # noqa: BLE001 - configuration UI boundary
            messagebox.showerror("Setup Wizard", str(exc), parent=self)
            return
        self.on_saved()
        self.destroy()

    # --- Step 1: environments -----------------------------------------------------

    def _page_environments(self, p) -> None:
        p.columnconfigure(0, weight=1)
        ttk.Label(p, text="Which workloads will you run on this computer?", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(p, text="Choose any combination. You can change this later by running the Setup Wizard again.", style="Muted.TLabel", wraplength=760).grid(row=1, column=0, sticky="w", pady=(2, 10))
        for row, task in enumerate(TASK_IDS, start=2):
            box = ttk.Frame(p)
            box.grid(row=row, column=0, sticky="ew", pady=6)
            ttk.Checkbutton(box, text=ENVIRONMENT_NAMES[task], variable=self.env_vars[task]).pack(anchor="w")
            ttk.Label(box, text=ENVIRONMENT_DESCRIPTIONS[task], style="Muted.TLabel", wraplength=720).pack(anchor="w", padx=(24, 0))

    def _collect_environments(self) -> bool:
        self.session.draft.environments = {task: bool(self.env_vars[task].get()) for task in TASK_IDS}
        return True

    # --- Step 2: software -----------------------------------------------------------

    def _page_software(self, page) -> None:
        draft = self.session.draft
        # Scrolls when several installations are found or the window is short.
        scroller = ScrollableFrame(page)
        scroller.pack(fill="both", expand=True)
        p = scroller.body
        p.columnconfigure(0, weight=1)
        ttk.Label(p, text="Software found on this computer", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(p, text="Discovery only looks at files; nothing is started or installed. Choose an entry, or browse to your own.", style="Muted.TLabel", wraplength=760).grid(row=1, column=0, sticky="w", pady=(2, 10))
        row = 2
        if draft.needs_llama:
            self._software_block(p, row, "llama.cpp (Coding, Chat, Agent)", "llama")
            row += 1
        if draft.needs_comfyui:
            self._software_block(p, row, "ComfyUI (Image)", "comfyui")
            row += 1
        changes = self.session.path_changes()
        if changes:
            text = "\n".join(f"{c.service_id} {c.field} will change from {c.old} to {c.new}" for c in changes)
            ttk.Label(p, text=text, style="Muted.TLabel", wraplength=760).grid(row=row, column=0, sticky="w", pady=(8, 0))
            row += 1
        ttk.Button(p, text="Search again", command=self._rediscover).grid(row=row, column=0, sticky="w", pady=(10, 0))

    def _software_options(self, kind: str) -> list[Installation]:
        report = self.session.report
        options = list(report.llama_cpp if kind == "llama" else report.comfyui)
        chosen = self.session.draft.llama if kind == "llama" else self.session.draft.comfyui
        if chosen is not None and all(option.path != chosen.path or option.executable != chosen.executable for option in options):
            options.append(chosen)
        return options

    def _software_block(self, parent, row: int, title: str, kind: str) -> None:
        draft = self.session.draft
        box = ttk.LabelFrame(parent, text=title, padding=10)
        box.grid(row=row, column=0, sticky="ew", pady=6)
        box.columnconfigure(0, weight=1)
        options = self._software_options(kind)
        chosen = draft.llama if kind == "llama" else draft.comfyui
        var = tk.StringVar(value="")
        setattr(self, f"_{kind}_var", var)
        setattr(self, f"_{kind}_options", options)
        if not options:
            ttk.Label(box, text="Not found in the usual places. Use Browse to choose it.").grid(row=0, column=0, sticky="w")
        for index, option in enumerate(options):
            if chosen is not None and option.path == chosen.path and option.executable == chosen.executable:
                var.set(str(index))
            state = "OK" if option.usable else "problem"
            label = f"{option.path}  ({option.source}, {state})"
            if kind == "comfyui" and option.executable is not None:
                label += f"\n    Python: {option.executable}"
            ttk.Radiobutton(box, text=label, value=str(index), variable=var,
                            command=lambda k=kind: self._software_selected(k)).grid(row=index, column=0, sticky="w", pady=2)
        detail = []
        if chosen is not None:
            detail += [f"Problem: {problem}" for problem in chosen.problems]
            detail += [f"Note: {note}" for note in chosen.notes]
        if detail:
            ttk.Label(box, text="\n".join(detail), style="Muted.TLabel", wraplength=700).grid(row=len(options) + 1, column=0, sticky="w", pady=(6, 0))
        actions = ttk.Frame(box)
        actions.grid(row=len(options) + 2, column=0, sticky="w", pady=(8, 0))
        if kind == "llama":
            ttk.Button(actions, text="Browse for llama-server…", command=self._browse_llama).pack(side="left")
            ttk.Label(
                box,
                text="The chosen llama-server is the default for every model. Another installation can be "
                     "chosen for individual models in Model tuning.",
                style="Muted.TLabel", wraplength=700,
            ).grid(row=len(options) + 3, column=0, sticky="w", pady=(8, 0))
        else:
            ttk.Button(actions, text="Browse for ComfyUI folder…", command=self._browse_comfyui).pack(side="left")
            ttk.Button(actions, text="Choose Python…", command=self._browse_comfyui_python).pack(side="left", padx=8)
            port_row = ttk.Frame(box)
            port_row.grid(row=len(options) + 3, column=0, sticky="w", pady=(8, 0))
            ttk.Label(port_row, text="Port").pack(side="left")
            if self.session.comfyui_port_editable:
                self._comfy_port_var = tk.StringVar(value=str(draft.comfyui_port))
                ttk.Entry(port_row, textvariable=self._comfy_port_var, width=8).pack(side="left", padx=8)
            else:
                self._comfy_port_var = None
                ttk.Label(port_row, text=f"{draft.comfyui_port} (from your current ComfyUI service)", style="Muted.TLabel").pack(side="left", padx=8)

    def _software_selected(self, kind: str) -> None:
        var = getattr(self, f"_{kind}_var")
        options = getattr(self, f"_{kind}_options")
        try:
            option = options[int(var.get())]
        except (ValueError, IndexError):
            return
        if kind == "llama":
            self.session.draft.llama = option
        else:
            self.session.draft.comfyui = option
        self._collect_software()
        self._show("software")

    def _browse_llama(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Choose the llama-server program")
        if path:
            self.session.choose_llama_path(path)
            self._collect_software()
            self._show("software")

    def _browse_comfyui(self) -> None:
        folder = filedialog.askdirectory(parent=self, title="Choose the ComfyUI folder (contains main.py)", mustexist=True)
        if folder:
            self.session.choose_comfyui_path(folder)
            self._collect_software()
            self._show("software")

    def _browse_comfyui_python(self) -> None:
        current = self.session.draft.comfyui
        if current is None:
            messagebox.showinfo("Setup Wizard", "Choose the ComfyUI folder first.", parent=self)
            return
        start = current.path
        for venv in ("venv", ".venv"):
            if (current.path / venv / "bin").is_dir():
                start = current.path / venv / "bin"
                break
        python = filedialog.askopenfilename(
            parent=self, title="Choose the Python that runs ComfyUI (usually venv/bin/python)", initialdir=str(start)
        )
        if python:
            self.session.choose_comfyui_path(current.path, python)
            self._collect_software()
            self._show("software")

    def _rediscover(self) -> None:
        self._collect_software()
        self.session.rediscover()
        report = self.session.report
        self.session.draft.llama = report.recommended(LLAMA_CPP) or self.session.draft.llama
        self.session.draft.comfyui = report.recommended(COMFYUI) or self.session.draft.comfyui
        self._show("software")

    def _collect_software(self) -> bool:
        var = getattr(self, "_comfy_port_var", None)
        if self.session.draft.needs_comfyui and var is not None:
            try:
                self.session.draft.comfyui_port = int(var.get().strip())
            except ValueError:
                messagebox.showerror("Setup Wizard", "The ComfyUI port must be a number, for example 8188.", parent=self)
                return False
        return True

    # --- Step 3: models & services --------------------------------------------------

    def _llm_tasks(self) -> list[str]:
        return [task for task in ("coding", "chat", "agent") if self.session.draft.environments.get(task)]

    def _page_models(self, p) -> None:
        draft = self.session.draft
        scroller = ScrollableFrame(p)
        scroller.pack(fill="both", expand=True)
        body = scroller.body
        body.columnconfigure(1, weight=1)
        ttk.Label(body, text="Model folders", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(body, text="One folder per line. GGUF models are found in sub-folders too.", style="Muted.TLabel").grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 4))
        self.root_text = tk.Text(body, height=4)
        self.root_text.grid(row=2, column=0, columnspan=3, sticky="ew")
        self.root_text.insert("1.0", "\n".join(str(path) for path in draft.model_roots))
        controls = ttk.Frame(body)
        controls.grid(row=3, column=0, columnspan=3, sticky="w", pady=(6, 4))
        ttk.Button(controls, text="Browse…", command=lambda: _append_model_root(self, self.root_text)).pack(side="left")
        ttk.Button(controls, text="Rescan Models", command=self._rescan_models).pack(side="left", padx=8)
        complete = sum(1 for model in self.session.models.values() if model.complete)
        ttk.Label(body, text=f"{complete} complete model(s) available.", style="Muted.TLabel").grid(row=4, column=0, columnspan=3, sticky="w")

        ttk.Separator(body).grid(row=5, column=0, columnspan=3, sticky="ew", pady=12)
        ttk.Label(body, text="Task models", font=("TkDefaultFont", 12, "bold")).grid(row=6, column=0, columnspan=3, sticky="w")
        ttk.Label(body, text="The same model can be used for more than one task.", style="Muted.TLabel").grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 6))
        self.task_menus = {}
        row = 8
        for task in self._llm_tasks():
            ttk.Label(body, text=ENVIRONMENT_NAMES[task]).grid(row=row, column=0, sticky="nw", pady=6, padx=(0, 12))
            menu = ChoiceList(body)
            menu.grid(row=row, column=1, columnspan=2, sticky="ew", pady=6)
            menu.set_models(self.session.models, draft.task_models.get(task))
            self.task_menus[task] = menu
            row += 1
            if task == "agent":
                self.agent_model_note = ttk.Label(body, text=NO_LOCAL_MODEL_NOTE, style="Muted.TLabel", wraplength=650)
                self.agent_model_note.grid(row=row, column=1, columnspan=2, sticky="w")
                row += 1

        self.harness_menu = None
        if draft.environments.get("agent"):
            ttk.Separator(body).grid(row=row, column=0, columnspan=3, sticky="ew", pady=12)
            ttk.Label(body, text="Agent harness").grid(row=row + 1, column=0, sticky="nw", pady=6, padx=(0, 12))
            self.harness_menu = ChoiceList(body)
            self.harness_menu.grid(row=row + 1, column=1, columnspan=2, sticky="ew", pady=6)
            pending = {a.service_id: a.preset.agent.launch for a in draft.pending_agents if a.preset.agent}
            summaries = {
                hid: harness_summary(h, self.session.config.services, pending) for hid, h in draft.harnesses.items()
            }
            self.harness_menu.set_harnesses(draft.harnesses, draft.agent_harness, summaries)
            self.harness_menu.listbox.bind("<<ListboxSelect>>", lambda _event: self._wizard_harness_selected())
            actions = ttk.Frame(body)
            actions.grid(row=row + 2, column=1, columnspan=2, sticky="w", pady=4)
            ttk.Button(actions, text="Add an Agent…", style="Primary.TButton", command=self._add_agent).pack(side="left")
            ttk.Button(actions, text="Scan Existing Services", command=self._scan_harnesses).pack(side="left", padx=8)
            ttk.Button(actions, text="Group Services…", command=self._add_custom_harness).pack(side="left")
            ttk.Label(body, text="Agent starts as").grid(row=row + 3, column=0, sticky="nw", pady=(10, 4), padx=(0, 12))
            launch = ttk.Frame(body)
            launch.grid(row=row + 3, column=1, columnspan=2, sticky="w", pady=(10, 4))
            self.wizard_launch_var = tk.BooleanVar(value=True)
            self.wizard_launch_radios = []
            for column, (label, value) in enumerate(LAUNCH_CHOICES):
                radio = ttk.Radiobutton(launch, text=label, value=value, variable=self.wizard_launch_var,
                                        command=self._wizard_launch_changed)
                radio.grid(row=0, column=column, sticky="w", padx=(0, 16))
                self.wizard_launch_radios.append(radio)
            ttk.Label(body, text=LAUNCH_HELP, style="Muted.TLabel", wraplength=650).grid(row=row + 4, column=0, columnspan=3, sticky="w")
        self._wizard_harness_selected()

    def _wizard_selected_harness(self):
        harness_id = self.harness_menu.selected_id() if getattr(self, "harness_menu", None) is not None else None
        return harness_id, (self.session.draft.harnesses.get(harness_id) if harness_id else None)

    def _wizard_harness_selected(self) -> None:
        harness_id, harness = self._wizard_selected_harness()
        if getattr(self, "harness_menu", None) is not None and hasattr(self, "wizard_launch_var"):
            services = self.session.config.services
            required = harness is not None and harness_requires_local_inference(harness, services)
            self.wizard_launch_var.set(harness is None or starts_local_inference(harness, services))
            for radio, (_label, value) in zip(self.wizard_launch_radios, LAUNCH_CHOICES):
                radio.configure(state="disabled" if harness is None or (required and not value) else "normal")
        self._update_agent_model_state()

    def _wizard_launch_changed(self) -> None:
        harness_id, harness = self._wizard_selected_harness()
        if harness is not None:
            self.session.draft.harnesses[harness_id] = dc_replace(
                harness, uses_local_model=bool(self.wizard_launch_var.get())
            )
        self._update_agent_model_state()

    def _update_agent_model_state(self) -> None:
        """Grey out the Agent model list when Agent starts as Harness only."""
        menu = self.task_menus.get("agent") if hasattr(self, "task_menus") else None
        note = getattr(self, "agent_model_note", None)
        if menu is None or note is None:
            return
        _harness_id, harness = self._wizard_selected_harness()
        uses_model = harness is None or starts_local_inference(harness, self.session.config.services)
        menu.set_enabled(uses_model)
        if uses_model:
            note.grid_remove()
        else:
            note.grid()

    def _roots_from_text(self) -> list[Path]:
        return [Path(line.strip()).expanduser() for line in self.root_text.get("1.0", "end-1c").splitlines() if line.strip()]

    def _rescan_models(self) -> None:
        self._collect_models()
        try:
            self.session.scan_models(self._roots_from_text())
        except Exception as exc:  # noqa: BLE001 - configuration UI boundary
            messagebox.showerror("Model discovery", str(exc), parent=self)
            return
        self._show("models")

    def _collect_models(self) -> bool:
        draft = self.session.draft
        roots = self._roots_from_text()
        if roots != draft.model_roots:
            try:
                self.session.scan_models(roots)
            except Exception as exc:  # noqa: BLE001 - configuration UI boundary
                messagebox.showerror("Model discovery", str(exc), parent=self)
                return False
        for task, menu in self.task_menus.items():
            draft.task_models[task] = menu.selected_id()
        if self.harness_menu is not None:
            draft.agent_harness = self.harness_menu.selected_id()
        return True

    def _scan_harnesses(self) -> None:
        draft = self.session.draft
        draft.harnesses = discover_agent_harnesses(self.session.config.services, draft.harnesses)
        self._collect_models()
        self._show("models")

    def _store_harness(self, harness: HarnessConfig) -> None:
        self.session.draft.harnesses[harness.id] = harness
        self.session.draft.agent_harness = harness.id
        self._show("models")

    def _add_custom_harness(self) -> None:
        self._collect_models()
        CustomHarnessDialog(self, self.session.config, self.session.draft.harnesses, self._store_harness)

    def _add_agent(self) -> None:
        self._collect_models()
        draft = self.session.draft
        AddAgentDialog(
            self, self.session.config.services, draft.harnesses, draft.pending_agents,
            on_added=self._store_pending_agent, on_use_existing=self._store_harness,
            prompt_service=self.session.config.settings.prompt_workshop.service,
        )

    def _store_pending_agent(self, agent: PendingAgent) -> None:
        self.session.add_agent(agent)
        self._show("models")

    def _page_launch(self, p) -> None:
        p.columnconfigure(0, weight=1)
        p.rowconfigure(2, weight=1)
        ttk.Label(p, text="Launch settings for the chosen models", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(
            p,
            text="Each chosen model needs reviewed launch settings before it can run. "
                 "Settings are saved as soon as you press Save in the model window.",
            style="Muted.TLabel", wraplength=760,
        ).grid(row=1, column=0, sticky="w", pady=(4, 10))
        self.config_model_list = tk.Listbox(p, height=10, exportselection=False)
        self.config_model_list.grid(row=2, column=0, sticky="nsew")
        controls = ttk.Frame(p)
        controls.grid(row=3, column=0, sticky="ew", pady=10)
        ttk.Button(controls, text="Configure selected model…", style="Primary.TButton", command=self._configure_selected_model).pack(side="left")
        ttk.Button(controls, text="Refresh status", command=self._refresh_launch_list).pack(side="left", padx=8)
        self._refresh_launch_list()

    def _refresh_launch_list(self, select: int | None = None) -> None:
        try:
            self.session.refresh_models()
        except Exception as exc:  # noqa: BLE001 - configuration UI boundary
            messagebox.showerror("Model configuration", str(exc), parent=self)
            return
        if not hasattr(self, "config_model_list") or not self.config_model_list.winfo_exists():
            return
        self.config_model_list.delete(0, "end")
        first_unconfigured = None
        for index, model_id in enumerate(self.session.selected_models()):
            model = self.session.models.get(model_id)
            if model is None:
                text = f"{model_id} - missing"
            else:
                text = f"{model.display_name} - {'Configured' if model.tuning_reviewed else 'CONFIGURATION REQUIRED'}"
            if first_unconfigured is None and (model is None or not model.tuning_reviewed):
                first_unconfigured = index
            self.config_model_list.insert("end", text)
        target = select if select is not None else (first_unconfigured or 0)
        if self.config_model_list.size():
            self.config_model_list.selection_set(min(target, self.config_model_list.size() - 1))

    def _configure_selected_model(self) -> None:
        if self.model_config_window is not None:
            try:
                if self.model_config_window.winfo_exists():
                    self.model_config_window.lift()
                    return
            except tk.TclError:
                pass
            self.model_config_window = None
        selected = self.session.selected_models()
        if not selected:
            messagebox.showinfo("Model configuration", "Choose task models first.", parent=self)
            return
        index = self.config_model_list.curselection()[0] if self.config_model_list.curselection() else 0
        model_id = selected[min(index, len(selected) - 1)]
        if model_id not in self.session.models:
            messagebox.showerror("Model configuration", f"Model '{model_id}' was not found. Go back and rescan.", parent=self)
            return
        try:
            fresh = load_app_config(self.session.config_dir)
        except Exception as exc:  # noqa: BLE001 - configuration UI boundary
            messagebox.showerror("Model configuration", str(exc), parent=self)
            return
        # Include models from folders chosen in this wizard but not saved yet.
        fresh = dc_replace(fresh, models=dict(self.session.models))
        on_launch = getattr(self._root(), "_launch_tuned_model", None)
        self.model_config_window = ModelTuningWindow(
            self, self.session.config_dir, fresh, self._refresh_launch_list,
            on_launch, model_id, setup_mode=True,
            on_continue=self._model_window_closed, on_back=self._model_window_closed,
        )

    def _model_window_closed(self, _model_id) -> None:
        self.model_config_window = None
        self._refresh_launch_list()

    def _page_prompt(self, p) -> None:
        prompt = self.session.draft.prompt
        p.columnconfigure(1, weight=1)
        ttk.Label(p, text="Prompt Helper", font=("TkDefaultFont", 12, "bold")).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))
        self.prompt_enabled_var = tk.BooleanVar(value=prompt.enabled)
        ttk.Checkbutton(p, text="Enable Prompt Helper", variable=self.prompt_enabled_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(p, text="Preferred model").grid(row=2, column=0, sticky="nw", pady=5, padx=(0, 12))
        self.prompt_menu = ChoiceList(p)
        self.prompt_menu.grid(row=2, column=1, sticky="ew", pady=5)
        self.prompt_menu.set_models(self.session.models, prompt.model, allow_none=True)
        self.auto_var = tk.BooleanVar(value=prompt.auto_lightest)
        ttk.Checkbutton(p, text="Automatically use lightest suitable model", variable=self.auto_var).grid(row=3, column=0, columnspan=2, sticky="w", pady=5)
        ttk.Label(p, text="Processing").grid(row=4, column=0, sticky="nw", pady=5)
        modes = ttk.Frame(p)
        modes.grid(row=4, column=1, sticky="w")
        self.mode_var = tk.StringVar(value=prompt.processing_mode)
        for text, value in (("CPU - lowest VRAM use", "cpu"), ("GPU - faster response", "gpu"), ("Auto - balance performance and VRAM", "auto")):
            ttk.Radiobutton(modes, text=text, value=value, variable=self.mode_var).pack(anchor="w")
        self.keep_var = tk.BooleanVar(value=prompt.keep_loaded)
        ttk.Checkbutton(p, text="Keep Prompt Helper loaded after use", variable=self.keep_var).grid(row=5, column=0, columnspan=2, sticky="w", pady=8)
        ttk.Label(p, text="Advanced Prompt Helper settings are under Preferences > Settings.", style="Muted.TLabel", wraplength=620).grid(row=6, column=0, columnspan=2, sticky="w", pady=(12, 0))

    def _collect_prompt(self) -> bool:
        prompt = self.session.draft.prompt
        prompt.enabled = bool(self.prompt_enabled_var.get())
        prompt.model = self.prompt_menu.selected_id()
        prompt.auto_lightest = bool(self.auto_var.get())
        prompt.processing_mode = self.mode_var.get()
        prompt.keep_loaded = bool(self.keep_var.get())
        return True

    # --- Step 4: review --------------------------------------------------------------

    def _page_review(self, p) -> None:
        p.columnconfigure(0, weight=1)
        p.rowconfigure(1, weight=1)
        review = self.session.review()
        if review.switched_off:
            names = ", ".join(ENVIRONMENT_NAMES[task] for task in review.switched_off)
            ttk.Label(p, text=f"{names} will be saved switched off until the problems below are fixed.", wraplength=760).grid(row=0, column=0, sticky="w", pady=(0, 8))
        text = tk.Text(p, height=18, wrap="word")
        text.grid(row=1, column=0, sticky="nsew")
        text.insert("1.0", review.as_text())
        text.configure(state="disabled")
        if self.session.gpu_conflict_gaps():
            self.gpu_group_var = tk.BooleanVar(value=self.session.draft.add_gpu_conflict_group)
            ttk.Checkbutton(
                p,
                text="Never run llama.cpp and ComfyUI at the same time (recommended): add the shared GPU conflict group",
                variable=self.gpu_group_var,
                command=self._toggle_gpu_group,
            ).grid(row=2, column=0, sticky="w", pady=(8, 0))

    def _toggle_gpu_group(self) -> None:
        self.session.draft.add_gpu_conflict_group = bool(self.gpu_group_var.get())
        self._show("review")

    def _finish(self) -> None:
        review = self.session.review()
        if review.switched_off:
            names = ", ".join(ENVIRONMENT_NAMES[task] for task in review.switched_off)
            if not messagebox.askyesno("Setup Wizard", f"Save now with {names} switched off?", parent=self):
                return
        try:
            self.session.apply()
        except SetupError as exc:
            messagebox.showerror("Setup Wizard", str(exc), parent=self)
            return
        self.on_saved()
        self.destroy()
