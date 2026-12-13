"""Model tuning controls kept separate from service orchestration."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import shlex
import threading
import tkinter as tk
from tkinter import messagebox, ttk

from .discovery import discover_installations
from .domain import DEFAULT_ENGINE_ID, EngineConfig, ProcessServiceConfig
from .engines import default_engine, engine_capabilities, engine_label, new_engine_id
from .gguf import ROLE_PROJECTOR, classify_gguf, read_gguf_info
from .models import model_total_size_bytes
from .monitoring import LinuxHostMonitor, create_gpu_monitor
from .preferences import save_engine, save_model_tuning
from .theme import style_classic
from .ui_utils import ScrollableFrame, fit_window_to_screen
from .tuning import (
    BASELINE,
    CACHE_TYPES,
    CONTEXT_TOKEN_STEPS,
    CURRENT_TUNING_SCHEMA,
    EXTENDED_DEFAULTS,
    REPLY_TOKEN_STEPS,
    format_token_count,
    is_llama_service,
    linked_reply_tokens,
    model_values,
    nearest_step_index,
    reply_tokens_are_linked,
    running_settings,
    suggested_tuning_presets,
    validate_values,
)

EXTENDED_LABELS = {
    'gpu_strategy': 'GPU allocation',
    'fit_target_mib': 'VRAM reserve (MiB)',
    'threads': 'Generation threads',
    'threads_batch': 'Batch threads',
    'extra_args': 'Advanced arguments',
}
GPU_HELP = {
    'manual': '0 keeps model layers in RAM. Increase gradually while watching VRAM.',
    'fit': 'llama.cpp places as many layers on the GPU as fit, leaving the reserve free for other programs.',
}
LABELS = {
    'recommended_gpu_layers': ('GPU layers', GPU_HELP['manual']),
    'recommended_context_length': ('Context tokens', 'Space for prompt, history and reply. Larger contexts need more memory.'),
    'max_output_tokens': ('Maximum reply tokens', 'Caps reply length. Leave context space for your input and history.'),
    'cache_type_k': ('K cache format', 'f16 is a compatibility starting point; q8_0/q4_0 can reduce memory.'),
    'cache_type_v': ('V cache format', 'Quantised V cache needs flash attention and backend/model support.'),
    'flash_attention': ('Flash attention', 'Auto lets llama.cpp choose. Support depends on your build and model.'),
    'startup_timeout_seconds': ('Startup timeout (s)', 'Time allowed for loading. A longer timeout cannot fix a crashed process.'),
}


def _label(key):
    if key in LABELS:
        return LABELS[key][0]
    return {'projector_path': 'Vision projector', **EXTENDED_LABELS}.get(key, key)


class ModelTuningPanel(ttk.Frame):
    def __init__(self, parent, config_dir, config, on_saved, on_launch=None, initial_model=None, *, show_actions=True):
        super().__init__(parent, padding=12)
        self.config_dir, self.config = config_dir, config
        self.on_saved, self.on_launch = on_saved, on_launch
        self.show_actions = show_actions
        self.models = dict(config.models)
        self.model_id = None
        self.dirty = False
        self.filling = False
        self.source = 'manual'
        self.variables = {key: tk.StringVar(self) for key in BASELINE}
        self.context_step = tk.DoubleVar(self, value=nearest_step_index(BASELINE['recommended_context_length'], CONTEXT_TOKEN_STEPS))
        self.reply_step = tk.DoubleVar(self, value=nearest_step_index(BASELINE['max_output_tokens'], REPLY_TOKEN_STEPS))
        self.context_display = tk.StringVar(self)
        self.reply_display = tk.StringVar(self)
        self.token_linked = tk.BooleanVar(self, value=True)
        self.link_text = tk.StringVar(self, value='🔗')
        self._token_syncing = False
        self.model_label = tk.StringVar(self)
        self.status = tk.StringVar(self)
        self.hardware_summary = tk.StringVar(self, value='Detecting hardware…')
        self.preset_var = tk.StringVar(self, value='balanced')
        self.preset_summary = tk.StringVar(self, value='Select a model to calculate starting suggestions.')
        self.presets = {}
        self.gpu_status = None
        self.host_status = None
        # v1.3 launch settings.
        self.strategy_var = tk.StringVar(self, value='manual')
        self.fit_target_var = tk.StringVar(self, value=str(EXTENDED_DEFAULTS['fit_target_mib']))
        self.threads_var = tk.StringVar(self, value='Auto')
        self.threads_batch_var = tk.StringVar(self, value='Auto')
        self.extra_args_var = tk.StringVar(self, value='')
        self.vision_var = tk.BooleanVar(self, value=False)
        self.projector_text = tk.StringVar(self, value='')
        self.projector_path = None      # the projector that will be used, if any
        self.projector_manual = False   # chosen by hand rather than found automatically
        self.engine_label = tk.StringVar(self, value='')
        self.engine_note = tk.StringVar(self, value='')
        self.engine_choice = DEFAULT_ENGINE_ID
        self.engine_options = {}        # id -> EngineConfig (including found, unsaved ones)
        self.advanced_open = False
        self._engine_check_token = 0
        self._detect_hardware()

        self.columnconfigure(1, weight=1)
        heading = ttk.Frame(self)
        heading.grid(row=0, column=0, columnspan=3, sticky='ew')
        ttk.Label(heading, text='Launch settings for this computer', font='AppHeading').pack(side='left')
        if hasattr(self._root(), 'vram_var'):
            ttk.Label(heading, textvariable=self._root().vram_var, style='Muted.TLabel').pack(side='right')
            ttk.Label(heading, text='VRAM in use: ', style='Muted.TLabel').pack(side='right')
        ttk.Label(self, text='Saved per model; Coding, Chat and Agent use the selected model’s settings.', style='Muted.TLabel').grid(row=1, column=0, columnspan=3, sticky='w', pady=(3, 12))
        ttk.Label(self, text='Model').grid(row=2, column=0, sticky='w', padx=(0, 12))
        self.picker = ttk.Menubutton(self, textvariable=self.model_label, direction='below')
        self.menu = tk.Menu(self.picker, tearoff=False)
        self.picker.configure(menu=self.menu)
        self.picker.grid(row=2, column=1, columnspan=2, sticky='ew')
        ttk.Label(self, text='Inference engine').grid(row=3, column=0, sticky='w', padx=(0, 12), pady=(8, 0))
        self.engine_button = ttk.Menubutton(self, textvariable=self.engine_label, direction='below')
        self.engine_menu = tk.Menu(self.engine_button, tearoff=False)
        self.engine_button.configure(menu=self.engine_menu)
        self.engine_button.grid(row=3, column=1, columnspan=2, sticky='ew', pady=(8, 0))
        ttk.Label(self, textvariable=self.status, wraplength=700, style='Muted.TLabel').grid(row=4, column=0, columnspan=3, sticky='w', pady=(7, 12))

        reckoner = ttk.LabelFrame(self, text='Suggested starting point', padding=12)
        reckoner.grid(row=5, column=0, columnspan=3, sticky='ew', pady=(0, 12))
        reckoner.columnconfigure(0, weight=1)
        ttk.Label(reckoner, textvariable=self.hardware_summary, style='Muted.TLabel', wraplength=820).grid(row=0, column=0, columnspan=4, sticky='w')
        presets = ttk.Frame(reckoner)
        presets.grid(row=1, column=0, columnspan=4, sticky='ew', pady=(8, 6))
        for index, (value, label) in enumerate((('conservative', 'Conservative'), ('balanced', 'Balanced'), ('maximum', 'Maximum GPU'))):
            ttk.Radiobutton(presets, text=label, value=value, variable=self.preset_var, command=self._preset_changed).grid(row=0, column=index, sticky='w', padx=(0, 18))
        ttk.Button(presets, text='Apply suggested settings', style='Primary.TButton', command=self._apply_preset).grid(row=0, column=3, sticky='e')
        presets.columnconfigure(3, weight=1)
        ttk.Label(reckoner, textvariable=self.preset_summary, wraplength=820, style='Muted.TLabel').grid(row=2, column=0, columnspan=4, sticky='w', pady=(2, 2))
        ttk.Label(reckoner, text='These are practical starting values based on detected memory and model size. They are not guaranteed optimal settings; confirm a successful launch before tuning further.', wraplength=820, style='Muted.TLabel').grid(row=3, column=0, columnspan=4, sticky='w', pady=(4, 0))

        row = 6
        for key, (label, help_text) in LABELS.items():
            if key == 'startup_timeout_seconds':
                # CPU threads and vision sit with the other launch settings.
                row = self._build_threads_row(row)
                row = self._build_vision_row(row)
            label_widget = ttk.Label(self, text=label)
            label_widget.grid(row=row, column=0, sticky='w', padx=(0, 12), pady=5)
            var = self.variables[key]
            choices = CACHE_TYPES if key.startswith('cache_type') else (('auto', 'on', 'off') if key == 'flash_attention' else None)
            help_label = ttk.Label(self, text=help_text, wraplength=330, style='Muted.TLabel')
            if key == 'recommended_gpu_layers':
                label_widget.configure(text=EXTENDED_LABELS['gpu_strategy'])
                field = self._build_gpu_field(var)
                self.gpu_help = help_label
            elif key == 'recommended_context_length':
                field = self._build_token_slider(
                    self, var, self.context_step, self.context_display, CONTEXT_TOKEN_STEPS,
                    self._context_slider_changed, self._context_step_by,
                )
            elif key == 'max_output_tokens':
                field = self._build_token_slider(
                    self, var, self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
                    self._reply_slider_changed, self._reply_step_by, show_link=True,
                )
            elif choices:
                field = ttk.OptionMenu(self, var, var.get(), *choices)
            else:
                field = ttk.Entry(self, textvariable=var, width=12)
            field.grid(row=row, column=1, sticky='ew', pady=5)
            help_label.grid(row=row, column=2, sticky='w', padx=(14, 0), pady=5)
            var.trace_add('write', self._changed)
            row += 1
        row = self._build_advanced(row)
        tools = ttk.Frame(self)
        tools.grid(row=row, column=0, columnspan=3, sticky='ew', pady=(10, 6))
        ttk.Button(tools, text='Import from running server…', command=self._import).pack(side='left')
        ttk.Label(self, text='A successful launch confirms readiness, not performance. Watch VRAM and test a representative prompt before increasing context or GPU offload further.', wraplength=700, style='Muted.TLabel').grid(row=row + 1, column=0, columnspan=3, sticky='w', pady=6)
        self.save_button = None
        self.launch_button = None
        if self.show_actions:
            actions = ttk.Frame(self)
            actions.grid(row=row + 2, column=0, columnspan=3, sticky='ew', pady=(6, 0))
            self.save_button = ttk.Button(actions, text='Save model settings', style='Primary.TButton', command=self.save)
            self.save_button.pack(side='left')
            self.launch_button = ttk.Button(actions, text='Save & launch', command=lambda: self.save(launch=True))
            self.launch_button.pack(side='left', padx=8)
        self.set_models(self.models, initial_model)
        style_classic(self)

    # --- v1.3 controls ---------------------------------------------------------

    def _build_gpu_field(self, layers_var):
        """Manual GPU layers or automatic fitting: two alternative strategies."""
        frame = ttk.Frame(self)
        frame.columnconfigure(3, weight=1)
        ttk.Radiobutton(frame, text='Set GPU layers', value='manual', variable=self.strategy_var,
                        command=self._strategy_changed).grid(row=0, column=0, sticky='w')
        self.layers_entry = ttk.Entry(frame, textvariable=layers_var, width=6)
        self.layers_entry.grid(row=0, column=1, sticky='w', padx=(8, 0))
        ttk.Radiobutton(frame, text='Fit automatically', value='fit', variable=self.strategy_var,
                        command=self._strategy_changed).grid(row=1, column=0, sticky='w', pady=(6, 0))
        reserve = ttk.Frame(frame)
        reserve.grid(row=2, column=0, columnspan=3, sticky='w', padx=(24, 0), pady=(2, 0))
        ttk.Label(reserve, text='Keep').pack(side='left')
        self.fit_entry = ttk.Entry(reserve, textvariable=self.fit_target_var, width=6)
        self.fit_entry.pack(side='left', padx=6)
        ttk.Label(reserve, text='MiB of VRAM free').pack(side='left')
        self.fit_target_var.trace_add('write', self._changed)
        return frame

    def _strategy_changed(self, *_):
        fit = self.strategy_var.get() == 'fit'
        self.layers_entry.state(['disabled'] if fit else ['!disabled'])
        self.fit_entry.state(['!disabled'] if fit else ['disabled'])
        help_text = GPU_HELP['fit' if fit else 'manual']
        model = self.models.get(self.model_id) if self.model_id else None
        if model is not None and model.block_count:
            help_text += f' This model has {model.block_count} layers.'
        if hasattr(self, 'gpu_help'):
            self.gpu_help.configure(text=help_text)
        self._changed()
        self._check_engine_async()

    def _build_threads_row(self, row):
        ttk.Label(self, text='CPU threads').grid(row=row, column=0, sticky='w', padx=(0, 12), pady=5)
        frame = ttk.Frame(self)
        frame.grid(row=row, column=1, sticky='ew', pady=5)
        ttk.Label(frame, text='Generation').grid(row=0, column=0, sticky='w')
        ttk.Entry(frame, textvariable=self.threads_var, width=6).grid(row=0, column=1, sticky='w', padx=(6, 14))
        ttk.Label(frame, text='Batch').grid(row=0, column=2, sticky='w')
        ttk.Entry(frame, textvariable=self.threads_batch_var, width=6).grid(row=0, column=3, sticky='w', padx=(6, 0))
        ttk.Label(self, text='Auto lets llama.cpp choose. Generation often works best at the number of performance cores; batch can use more.',
                  wraplength=330, style='Muted.TLabel').grid(row=row, column=2, sticky='w', padx=(14, 0), pady=5)
        for var in (self.threads_var, self.threads_batch_var):
            var.trace_add('write', self._changed)
            var.trace_add('write', lambda *_: self._check_engine_async())
        return row + 1

    def _build_vision_row(self, row):
        ttk.Label(self, text='Vision').grid(row=row, column=0, sticky='nw', padx=(0, 12), pady=5)
        frame = ttk.Frame(self)
        frame.grid(row=row, column=1, sticky='ew', pady=5)
        frame.columnconfigure(0, weight=1)
        self.vision_check = ttk.Checkbutton(frame, text='Use vision', variable=self.vision_var,
                                            command=self._vision_changed)
        self.vision_check.grid(row=0, column=0, sticky='w')
        ttk.Button(frame, text='Choose projector…', command=self._choose_projector).grid(row=0, column=1, sticky='e', padx=(6, 0))
        self.projector_label = ttk.Label(frame, textvariable=self.projector_text, style='Muted.TLabel', wraplength=380)
        self.projector_label.grid(row=1, column=0, columnspan=2, sticky='w', pady=(4, 0))
        ttk.Label(self, text='Lets the model read images. The projector file (mmproj) is loaded with the model and uses extra memory. Leave off for text-only use.',
                  wraplength=330, style='Muted.TLabel').grid(row=row, column=2, sticky='w', padx=(14, 0), pady=5)
        return row + 1

    def _build_advanced(self, row):
        self.advanced_toggle = ttk.Button(self, text='Advanced ›', style='Quiet.TButton', command=self._toggle_advanced)
        self.advanced_toggle.grid(row=row, column=0, sticky='w', pady=(8, 0))
        label = ttk.Label(self, text=EXTENDED_LABELS['extra_args'])
        label.grid(row=row + 1, column=0, sticky='w', padx=(0, 12), pady=5)
        entry = ttk.Entry(self, textvariable=self.extra_args_var)
        entry.grid(row=row + 1, column=1, sticky='ew', pady=5)
        help_label = ttk.Label(
            self,
            text='Further llama-server options, for example --jinja. Each is passed to the program as a separate '
                 'argument; nothing is run through a shell. Settings with their own control cannot be added here.',
            wraplength=330, style='Muted.TLabel',
        )
        help_label.grid(row=row + 1, column=2, sticky='w', padx=(14, 0), pady=5)
        self.advanced_widgets = (label, entry, help_label)
        self.extra_args_var.trace_add('write', self._changed)
        for widget in self.advanced_widgets:
            widget.grid_remove()
        return row + 2

    def _toggle_advanced(self):
        self.advanced_open = not self.advanced_open
        for widget in self.advanced_widgets:
            if self.advanced_open:
                widget.grid()
            else:
                widget.grid_remove()
        self.advanced_toggle.configure(text='Advanced ⌄' if self.advanced_open else 'Advanced ›')

    # --- Engine --------------------------------------------------------------------

    def _llama_service(self):
        return self._service()

    def _refresh_engine_options(self):
        """Default engine, configured engines, then other installations found on this computer."""
        service = self._llama_service()
        options = {}
        if service is not None:
            options[DEFAULT_ENGINE_ID] = default_engine(service)
        options.update(self.config.settings.engines)
        known = {str(engine.executable) for engine in options.values()}
        try:
            report = discover_installations(self.config.services, engines=self.config.settings.engines)
            for item in report.llama_cpp:
                if item.usable and item.executable is not None and str(item.executable) not in known:
                    engine_id = new_engine_id(item.executable, options)
                    options[engine_id] = EngineConfig(engine_id, engine_label(item.executable), item.executable, item.cwd)
                    known.add(str(item.executable))
        except OSError:
            pass
        for engine_id, engine in self.engine_options.items():
            if engine_id not in options and str(engine.executable) not in known:
                options[engine_id] = engine  # chosen with "Choose program…" in this session
        self.engine_options = options
        self.engine_menu.delete(0, 'end')
        for engine_id, engine in options.items():
            self.engine_menu.add_command(label=self._engine_text(engine_id, engine),
                                         command=lambda eid=engine_id: self._select_engine(eid))
        self.engine_menu.add_separator()
        self.engine_menu.add_command(label='Choose program…', command=self._choose_engine_program)

    def _engine_text(self, engine_id, engine):
        from .discovery import portable_path
        if engine_id == DEFAULT_ENGINE_ID:
            return f'Default: {engine.display_name}  ({portable_path(engine.executable)})'
        state = '' if engine_id in self.config.settings.engines else ', found on this computer'
        return f'{engine.display_name}  ({portable_path(engine.executable)}{state})'

    def _select_engine(self, engine_id, *, mark_changed=True):
        if engine_id not in self.engine_options:
            engine_id = DEFAULT_ENGINE_ID if DEFAULT_ENGINE_ID in self.engine_options else next(iter(self.engine_options), DEFAULT_ENGINE_ID)
        self.engine_choice = engine_id
        engine = self.engine_options.get(engine_id)
        self.engine_label.set(self._engine_text(engine_id, engine) if engine else 'No llama.cpp service is configured')
        if mark_changed:
            self._changed()
        self._check_engine_async()

    def _choose_engine_program(self):
        from tkinter import filedialog
        from .discovery import validate_llama_executable
        path = filedialog.askopenfilename(parent=self, title='Choose a llama-server program')
        if not path:
            return
        found = validate_llama_executable(path)
        if not found.usable:
            messagebox.showerror('Inference engine', '\n'.join(found.problems), parent=self)
            return
        engine_id = new_engine_id(found.executable, self.engine_options)
        self.engine_options[engine_id] = EngineConfig(engine_id, engine_label(found.executable), found.executable, found.cwd)
        self._refresh_engine_options()
        match = next((eid for eid, e in self.engine_options.items() if e.executable == found.executable), engine_id)
        self._select_engine(match)

    def _check_engine_async(self):
        """Read the chosen engine's options in the background and warn about unsupported settings."""
        engine = self.engine_options.get(self.engine_choice)
        if engine is None:
            self.engine_note.set('')
            return
        self._engine_check_token += 1
        token = self._engine_check_token
        wants = {
            '--fit': self.strategy_var.get() == 'fit',
            '--mmproj': bool(self.vision_var.get() and self.projector_path),
            '--threads-batch': self.threads_batch_var.get().strip().lower() not in ('', 'auto'),
        }
        result = {}

        def work():
            try:
                result['caps'] = engine_capabilities(engine)
            except Exception as exc:  # noqa: BLE001 - informational only
                result['error'] = str(exc)

        def done():
            if token != self._engine_check_token or not self.winfo_exists():
                return
            caps = result.get('caps')
            if caps is None or not caps.known:
                self._set_engine_note(f'{engine.display_name}: options could not be read, so settings are not checked.')
                return
            names = {'--fit': 'automatic fitting', '--mmproj': 'vision projectors', '--threads-batch': 'batch threads'}
            missing = [names[flag] for flag, wanted in wants.items() if wanted and not caps.supports(flag)]
            build = re.search(r'build (\d+)', caps.version or '')
            version = f' (build {build.group(1)})' if build else ''
            if missing:
                self._set_engine_note(f'{engine.display_name}{version} does not support {", ".join(missing)}. '
                                      'Change those settings or choose a newer engine before launching.')
            else:
                self._set_engine_note(f'{engine.display_name}{version} supports these settings.')

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                self.after(100, poll)
            else:
                done()
        self.after(50, poll)

    def _set_engine_note(self, text):
        self.engine_note.set(text)
        if self.model_id in self.models:
            self.status.set(self._status_text(self.models[self.model_id]))

    # --- Vision ---------------------------------------------------------------------

    def _show_projector(self):
        from .discovery import portable_path
        if self.projector_path is None:
            self.projector_text.set('No projector found next to this model. Use Choose… if it has one.')
            self.vision_check.state(['disabled'])
            self.vision_var.set(False)
            return
        self.vision_check.state(['!disabled'])
        how = 'chosen by you' if self.projector_manual else 'found with the model'
        missing = '' if self.projector_path.is_file() else ' - FILE NOT FOUND'
        self.projector_text.set(f'{self.projector_path.name} ({how}){missing}\n{portable_path(self.projector_path.parent)}')

    def _vision_changed(self):
        self._changed()
        self._check_engine_async()

    def _choose_projector(self):
        from tkinter import filedialog
        model = self.models.get(self.model_id) if self.model_id else None
        start = str(model.path.parent) if model is not None else None
        path = filedialog.askopenfilename(parent=self, title='Choose the vision projector (mmproj) for this model',
                                          initialdir=start, filetypes=(('GGUF files', '*.gguf'), ('All files', '*')))
        if not path:
            return
        chosen = Path(path)
        role, reason = classify_gguf(chosen, read_gguf_info(chosen))
        if role != ROLE_PROJECTOR and not messagebox.askyesno(
            'Vision projector',
            f'{chosen.name} does not look like a vision projector ({reason or "it looks like a model"}).\n\nUse it anyway?',
            parent=self,
        ):
            return
        self.projector_path = chosen
        self.projector_manual = True
        self.vision_var.set(True)
        self._show_projector()
        self._vision_changed()

    def _build_token_slider(self, parent, value_var, step_var, display_var, steps, on_slide, on_step, *, show_link=False):
        frame = ttk.Frame(parent)
        frame.columnconfigure(1, weight=1)
        ttk.Button(frame, text='−', width=2, command=lambda: on_step(-1)).grid(row=0, column=0, padx=(0, 3))
        scale = ttk.Scale(
            frame, from_=0, to=len(steps) - 1, variable=step_var,
            command=on_slide,
        )
        scale.grid(row=0, column=1, sticky='ew')
        ttk.Button(frame, text='+', width=2, command=lambda: on_step(1)).grid(row=0, column=2, padx=(3, 5))
        ttk.Label(frame, textvariable=display_var, width=13, anchor='e').grid(row=0, column=3, sticky='e')
        if show_link:
            self.link_button = ttk.Button(
                frame, textvariable=self.link_text, width=3,
                command=self._toggle_token_link,
            )
            self.link_button.grid(row=0, column=4, padx=(5, 0))
        return frame

    @staticmethod
    def _token_display(value: int) -> str:
        return f'{format_token_count(value)} ({int(value):,})'

    def _set_token_value(self, key, value, step_var, display_var, steps):
        value = int(value)
        self._token_syncing = True
        try:
            self.variables[key].set(str(value))
            step_var.set(nearest_step_index(value, steps))
            display_var.set(self._token_display(value))
        finally:
            self._token_syncing = False

    def _context_slider_changed(self, raw):
        if self._token_syncing:
            return
        index = max(0, min(len(CONTEXT_TOKEN_STEPS) - 1, int(round(float(raw)))))
        self.context_step.set(index)
        context = CONTEXT_TOKEN_STEPS[index]
        self._set_token_value(
            'recommended_context_length', context,
            self.context_step, self.context_display, CONTEXT_TOKEN_STEPS,
        )
        if self.token_linked.get():
            reply = linked_reply_tokens(context)
            self._set_token_value(
                'max_output_tokens', reply,
                self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
            )
        else:
            current_reply = int(self.variables['max_output_tokens'].get() or 0)
            if current_reply > context:
                allowed = [value for value in REPLY_TOKEN_STEPS if value <= context]
                reply = allowed[-1] if allowed else min(context, REPLY_TOKEN_STEPS[0])
                self._set_token_value(
                    'max_output_tokens', reply,
                    self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
                )
                self.status.set('Maximum reply tokens were reduced to stay within the selected context size.')
        self._changed()

    def _reply_slider_changed(self, raw):
        if self._token_syncing:
            return
        index = max(0, min(len(REPLY_TOKEN_STEPS) - 1, int(round(float(raw)))))
        context = int(self.variables['recommended_context_length'].get() or BASELINE['recommended_context_length'])
        allowed = [i for i, value in enumerate(REPLY_TOKEN_STEPS) if value <= context]
        max_index = allowed[-1] if allowed else 0
        index = min(index, max_index)
        self.reply_step.set(index)
        reply = REPLY_TOKEN_STEPS[index]
        self._set_token_value(
            'max_output_tokens', reply,
            self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
        )
        if self.token_linked.get() and reply != linked_reply_tokens(context):
            self.token_linked.set(False)
            self._refresh_link_state()
        self._changed()

    def _context_step_by(self, delta):
        index = max(0, min(len(CONTEXT_TOKEN_STEPS) - 1, int(round(self.context_step.get())) + delta))
        self._context_slider_changed(index)

    def _reply_step_by(self, delta):
        if self.token_linked.get():
            self.token_linked.set(False)
            self._refresh_link_state()
        index = max(0, min(len(REPLY_TOKEN_STEPS) - 1, int(round(self.reply_step.get())) + delta))
        self._reply_slider_changed(index)

    def _toggle_token_link(self):
        linked = not self.token_linked.get()
        self.token_linked.set(linked)
        self._refresh_link_state()
        if linked:
            context = int(self.variables['recommended_context_length'].get() or BASELINE['recommended_context_length'])
            reply = linked_reply_tokens(context)
            self._set_token_value(
                'max_output_tokens', reply,
                self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
            )
            self._changed()

    def _refresh_link_state(self):
        self.link_text.set('🔗' if self.token_linked.get() else '🔓')

    def _sync_token_controls(self):
        try:
            context = int(self.variables['recommended_context_length'].get())
        except (TypeError, ValueError):
            context = BASELINE['recommended_context_length']
        try:
            reply = int(self.variables['max_output_tokens'].get())
        except (TypeError, ValueError):
            reply = BASELINE['max_output_tokens']
        self._token_syncing = True
        try:
            self.context_step.set(nearest_step_index(context, CONTEXT_TOKEN_STEPS))
            self.context_display.set(self._token_display(context))
            self.token_linked.set(True)
            reply = linked_reply_tokens(context)
            self.variables['max_output_tokens'].set(str(reply))
            self.reply_step.set(nearest_step_index(reply, REPLY_TOKEN_STEPS))
            self.reply_display.set(self._token_display(reply))
            self._refresh_link_state()
        finally:
            self._token_syncing = False

    def _detect_hardware(self):
        try:
            monitor = create_gpu_monitor(self.config.settings.gpu_backend)
            self.gpu_status = monitor.status() if monitor else None
        except Exception:
            self.gpu_status = None
        try:
            self.host_status = LinuxHostMonitor().status()
        except Exception:
            self.host_status = None

    def _refresh_reckoner(self):
        if self.model_id is None or self.model_id not in self.models:
            self.presets = {}
            self.hardware_summary.set('Select a model to calculate starting suggestions.')
            self.preset_summary.set('')
            return
        model = self.models[self.model_id]
        size = model_total_size_bytes(model)
        gpu_total = self.gpu_status.memory_total_mib if self.gpu_status and self.gpu_status.available else None
        host_total = self.host_status.memory_total_mib if self.host_status else None
        self.presets = suggested_tuning_presets(
            model_size_bytes=size,
            gpu_total_mib=gpu_total,
            host_total_mib=host_total,
        )
        parts = []
        if self.gpu_status and self.gpu_status.available:
            parts.append(f'GPU: {self.gpu_status.name or "detected GPU"} · {self.gpu_status.memory_total_mib / 1024:.1f} GB VRAM')
        else:
            parts.append('GPU: no supported VRAM reading detected')
        if host_total:
            parts.append(f'System RAM: {host_total / 1024:.1f} GB')
        if size is not None:
            parts.append(f'Model: {size / (1024 ** 3):.1f} GB on disk')
        else:
            parts.append('Model size: unavailable')
        self.hardware_summary.set('   |   '.join(parts))
        self._preset_changed()

    def _preset_changed(self):
        preset = self.presets.get(self.preset_var.get())
        if preset is None:
            self.preset_summary.set('No suggestion is available for this model.')
            return
        values = preset.values
        layers = values['recommended_gpu_layers']
        layer_text = 'full/offload-all request' if layers == 999 else str(layers)
        context = int(values['recommended_context_length'])
        reply = int(values['max_output_tokens'])
        linked = ' · Linked' if reply_tokens_are_linked(context, reply) else ''
        self.preset_summary.set(
            f'{preset.display_name}: GPU layers {layer_text}, context {format_token_count(context)}, '
            f'reply {format_token_count(reply)}{linked}, K/V cache {values["cache_type_k"]}/{values["cache_type_v"]}. '
            f'{preset.summary}'
        )

    def _apply_preset(self):
        preset = self.presets.get(self.preset_var.get())
        if preset is None:
            return
        self._fill({**preset.values, 'gpu_strategy': 'manual'})
        context = int(self.variables['recommended_context_length'].get())
        reply = linked_reply_tokens(context)
        self._set_token_value(
            'max_output_tokens', reply,
            self.reply_step, self.reply_display, REPLY_TOKEN_STEPS,
        )
        self.token_linked.set(True)
        self._refresh_link_state()
        self.dirty = True
        self.source = f'ready reckoner: {preset.display_name.lower()}'
        self.status.set(f'{preset.display_name} starting values applied. Review them, then save and launch. Successful loading is the next check.')

    def _changed(self, *_):
        if self._token_syncing:
            return
        if not self.filling:
            self.dirty = True
            self.source = 'manual'

    def set_models(self, models, selected=None):
        self.models = dict(models)
        self._refresh_engine_options()
        self.menu.delete(0, 'end')
        for model in self.models.values():
            self.menu.add_command(label=model.display_name, command=lambda mid=model.id: self.select_model(mid))
        selected = selected or self.model_id or next(iter(self.models), None)
        if selected in self.models:
            self.select_model(selected, force=True)
        else:
            self.model_id = None
            self.model_label.set('No models found')
            if self.save_button is not None:
                self.save_button.state(['disabled'])
            if self.launch_button is not None:
                self.launch_button.state(['disabled'])

    def select_model(self, model_id, force=False):
        if self.dirty and not force and not messagebox.askyesno('Unsaved model settings', 'Discard your unsaved model changes?', parent=self):
            return
        self.model_id = model_id
        model = self.models[model_id]
        self.model_label.set(model.display_name)
        self._fill(model_values(model) if model.tuning_reviewed else {**BASELINE, **EXTENDED_DEFAULTS})
        self.source = model.tuning_source if model.tuning_reviewed else 'manual'
        self.filling = True
        try:
            self.engine_note.set('')
            self._select_engine(model.engine or DEFAULT_ENGINE_ID, mark_changed=False)
            if model.engine and model.engine != self.engine_choice:
                self.engine_note.set(f"The engine '{model.engine}' is no longer configured; choose one above.")
            self.projector_path = model.projector_path
            self.projector_manual = model.projector_path is not None and not model.projector_auto
            self._show_projector()
            self.vision_var.set(bool(model.vision and model.projector_path))
            self._strategy_changed()
        finally:
            self.filling = False
        self.status.set(self._status_text(model))
        self._refresh_reckoner()
        self.dirty = False
        if self.save_button is not None:
            self.save_button.state(['!disabled'])
        if self.launch_button is not None:
            self.launch_button.state(['!disabled'] if model.complete and self.on_launch else ['disabled'])

    def _fill(self, values):
        self.filling = True
        try:
            for key, value in values.items():
                if key in self.variables:
                    self.variables[key].set(str(value))
            extended = {
                'gpu_strategy': self.strategy_var, 'fit_target_mib': self.fit_target_var,
                'threads': self.threads_var, 'threads_batch': self.threads_batch_var,
            }
            for key, var in extended.items():
                if key in values:
                    value = values[key]
                    var.set('Auto' if value is None and key.startswith('threads') else str(value))
            if 'extra_args' in values:
                self.extra_args_var.set(shlex.join(values['extra_args'] or ()))
            if hasattr(self, 'layers_entry') and 'gpu_strategy' in values:
                fit = self.strategy_var.get() == 'fit'
                self.layers_entry.state(['disabled'] if fit else ['!disabled'])
                self.fit_entry.state(['!disabled'] if fit else ['disabled'])
        finally:
            self.filling = False
        self._sync_token_controls()

    def _status_text(self, model):
        state = 'Launch settings saved' if model.tuning_reviewed else 'Launch settings needed before first use'
        parts = [state, str(model.path)]
        if self.engine_note.get():
            parts.append(self.engine_note.get())
        return ' · '.join(parts)

    def _baseline(self):
        self._fill(BASELINE)
        self.dirty = True
        self.source = 'conservative starting values'
        self.status.set('Starting values selected. Review, save and launch; then increase GPU layers gradually.')

    def _service(self):
        helper = self.config.settings.prompt_workshop.service
        return next((service for sid, service in self.config.services.items()
                     if sid != helper and isinstance(service, ProcessServiceConfig) and is_llama_service(service)), None)

    def _import(self):
        if self.model_id is None:
            return
        service = self._service()
        if service is None:
            messagebox.showinfo('Import settings', 'No main llama.cpp process service is configured.', parent=self)
            return
        engine = self.engine_options.get(self.engine_choice)
        candidates = running_settings(self.models[self.model_id], engine.executable if engine else service.executable)
        if not candidates:
            messagebox.showinfo('Import settings', 'No readable local server matches this executable and model file.\n\nImport reads explicit command-line settings from your Linux processes. Docker, remote servers, environment-only settings and server defaults are not imported.', parent=self)
            return
        window = tk.Toplevel(self)
        window.title('Review detected settings')
        window.transient(self.winfo_toplevel())
        window.geometry('680x470')
        frame = ttk.Frame(window, padding=16)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='Choose a process, then review the detected values.', font='AppHeading').pack(anchor='w')
        listing = tk.Listbox(frame, height=4, exportselection=False)
        listing.pack(fill='x', pady=10)
        details = tk.Text(frame, height=10, wrap='word')
        details.pack(fill='both', expand=True)
        for candidate in candidates:
            listing.insert('end', f'PID {candidate.pid} · {self.models[self.model_id].display_name}')
        def show(_event=None):
            selection = listing.curselection()
            if not selection:
                return
            values = candidates[selection[0]].values
            details.configure(state='normal')
            details.delete('1.0', 'end')
            details.insert('1.0', '\n'.join(f'{_label(key)}: {value}' for key, value in values.items()))
            details.insert('end', '\n\nOnly shown values are imported. Missing values remain unchanged.\nThe process is not adopted or stopped. Review and save before use.')
            details.configure(state='disabled')
        def use():
            selection = listing.curselection()
            if not selection:
                return
            candidate = candidates[selection[0]]
            values = dict(candidate.values)
            projector = values.pop('projector_path', None)
            self._fill(values)
            if projector:
                self.projector_path = Path(projector)
                self.projector_manual = self.projector_path != self.models[self.model_id].projector_path
                self.vision_var.set(True)
                self._show_projector()
            self._strategy_changed()
            self.dirty = True
            self.source = 'imported command line (user reviewed)'
            self.status.set(f'Imported explicit values from PID {candidate.pid}. Check missing values and save. Auto/all GPU layers or unlimited output must be replaced with numeric limits.')
            window.destroy()
        listing.bind('<<ListboxSelect>>', show)
        listing.selection_set(0)
        show()
        ttk.Button(frame, text='Use detected values', style='Primary.TButton', command=use).pack(anchor='e', pady=(10, 0))
        style_classic(window)

    def save(self, launch=False):
        if self.model_id is None:
            return False
        root = self._root()
        if getattr(root, 'operation_busy', False) or getattr(root, 'prompt_busy', False):
            messagebox.showinfo('Model settings', 'Wait for the current operation to finish before saving.', parent=self)
            return False
        try:
            raw = {key: var.get() for key, var in self.variables.items()}
            raw.update(
                gpu_strategy=self.strategy_var.get(), fit_target_mib=self.fit_target_var.get(),
                threads=self.threads_var.get(), threads_batch=self.threads_batch_var.get(),
            )
            try:
                raw['extra_args'] = tuple(shlex.split(self.extra_args_var.get()))
            except ValueError as exc:
                raise ValueError(f'Advanced arguments: {exc}') from None
            values = validate_values(raw)
            model = self.models[self.model_id]
            engine = self.engine_options.get(self.engine_choice)
            if engine is not None and self.engine_choice not in (DEFAULT_ENGINE_ID, *self.config.settings.engines):
                # A llama.cpp found on this computer: remember it as an engine.
                save_engine(self.config_dir, engine)
                self.config = replace(self.config, settings=replace(
                    self.config.settings, engines={**self.config.settings.engines, engine.id: engine}))
            vision = bool(self.vision_var.get() and self.projector_path is not None)
            choices = {
                'engine': self.engine_choice,
                'vision': vision,
                'projector_path': self.projector_path if self.projector_manual else None,
            }
            save_model_tuning(self.config_dir, model, {**values, **choices}, self.source)
        except Exception as exc:
            messagebox.showerror('Model settings', str(exc), parent=self)
            return False
        self.models[model.id] = replace(
            model, **values, tuning_reviewed=True, tuning_source=self.source,
            tuning_schema_version=CURRENT_TUNING_SCHEMA,
            engine=None if self.engine_choice == DEFAULT_ENGINE_ID else self.engine_choice,
            vision=vision, projector_path=self.projector_path,
            projector_auto=self.projector_path is not None and not self.projector_manual,
        )
        self.dirty = False
        self.status.set('Launch settings saved. They apply the next time the model starts; a running server is not changed.')
        self.on_saved()
        if launch and self.on_launch:
            self.on_launch(model.id)
        return True


class ModelTuningWindow(tk.Toplevel):
    """Standalone model configuration window used by Setup Wizard.

    The content scrolls when the desktop is short, while the Back / Save &
    Continue action bar remains visible at all times.
    """
    def __init__(
        self, parent, config_dir, config, on_saved, on_launch=None, initial_model=None,
        *, setup_mode=False, on_continue=None, on_back=None,
    ):
        super().__init__(parent)
        self.title('Configure model')
        self.transient(parent)
        self.setup_mode = setup_mode
        self.on_continue = on_continue
        self.on_back = on_back

        outer = ttk.Frame(self, padding=(8, 8, 8, 10))
        outer.pack(fill='both', expand=True)
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        scroll = ScrollableFrame(outer)
        scroll.grid(row=0, column=0, sticky='nsew')
        self.panel = ModelTuningPanel(
            scroll.body, config_dir, config, on_saved, on_launch, initial_model,
            show_actions=not setup_mode,
        )
        self.panel.pack(fill='both', expand=True)

        if setup_mode:
            # Setup configures exactly one model at a time. Model switching belongs
            # to the wizard list so unsaved state from two models cannot overlap.
            self.panel.picker.configure(state='disabled')
            actions = ttk.Frame(outer)
            actions.grid(row=1, column=0, sticky='ew', pady=(10, 0))
            actions.columnconfigure(1, weight=1)
            ttk.Button(actions, text='Back', command=self._back).grid(row=0, column=0, sticky='w')
            ttk.Button(
                actions, text='Save & Continue', style='Primary.TButton',
                command=self._save_and_continue,
            ).grid(row=0, column=2, sticky='e')
            self.protocol('WM_DELETE_WINDOW', self._back)

        style_classic(self)
        fit_window_to_screen(
            self, preferred_width=1040, preferred_height=940,
            min_width=820, min_height=600, margin_y=110,
        )

    def _back(self):
        if self.panel.dirty and not messagebox.askyesno(
            'Unsaved model settings',
            'Return to setup without saving these model settings?',
            parent=self,
        ):
            return
        if self.on_back is not None:
            self.on_back(self.panel.model_id)
        self.destroy()

    def _save_and_continue(self):
        model_id = self.panel.model_id
        if not self.panel.save(launch=False):
            return
        if self.on_continue is not None:
            self.on_continue(model_id)
        self.destroy()
