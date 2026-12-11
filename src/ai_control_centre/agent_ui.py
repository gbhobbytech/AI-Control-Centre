"""The "Add an Agent" window.

Three short pages: choose an agent, give it what it needs, try it. All the
decisions are made in agent_flow.AddAgentSession; this module only shows and
edits it. In-window lists and radio buttons are used instead of drop-down
menus, which can open detached from the window on some Linux desktops.

Nothing is saved from here. Adding an agent hands a PendingAgent to the
caller, which writes it when the user saves Setup or Settings.
"""

from __future__ import annotations

import queue
import shutil
import tempfile
import threading
import tkinter as tk
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from .agent_discovery import CONFIGURED, FOUND
from .agent_flow import (
    CUSTOM,
    LAUNCH_LABELS,
    AddAgentSession,
    AgentChoice,
    AgentFlowError,
    PendingAgent,
)
from .agent_trial import TrialResult, run_agent_trial
from .domain import HarnessConfig, ServiceConfig
from .presets import LAUNCH_STYLES
from .theme import style_classic
from .ui_utils import fit_window_to_screen

PAGE_CHOOSE = "choose"
PAGE_DETAILS = "details"
PAGE_TRY = "try"

_TRIAL_ADVICE = {
    "terminal": "A terminal window will open for a few seconds and then close again.",
    "browser": "The agent will start, I will look for its web page, and then it will be stopped again.",
    "background": "The agent will start, I will check that it keeps running, and then it will be stopped again.",
}


class AddAgentDialog(tk.Toplevel):
    def __init__(
        self,
        parent,
        services: Mapping[str, ServiceConfig],
        harnesses: Mapping[str, HarnessConfig],
        pending: Sequence[PendingAgent],
        *,
        on_added: Callable[[PendingAgent], None],
        on_use_existing: Callable[[HarnessConfig], None],
        prompt_service: str | None = None,
        home: Path | None = None,
        path_env: str | None = None,
        presets=None,
    ):
        super().__init__(parent)
        self.title("Add an Agent")
        self.transient(parent)
        self.on_added = on_added
        self.on_use_existing = on_use_existing
        self.flow = AddAgentSession(
            services, harnesses, pending=pending, prompt_service=prompt_service,
            home=home, path_env=path_env, presets=presets,
        )
        self.page = PAGE_CHOOSE
        self.running = False
        self.result: TrialResult | None = None
        self._results: queue.Queue[TrialResult] = queue.Queue()
        self._choices: list[AgentChoice] = []

        self.name_var = tk.StringVar()
        self.program_var = tk.StringVar()
        self.options_var = tk.StringVar()
        self.folder_var = tk.StringVar()
        self.launch_var = tk.StringVar(value="terminal")
        self.model_var = tk.StringVar(value="local")
        self.port_var = tk.StringVar()
        self.message_var = tk.StringVar()

        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)
        self.body = ttk.Frame(outer)
        self.body.grid(row=0, column=0, sticky="nsew")
        self.body.columnconfigure(0, weight=1)
        ttk.Label(outer, textvariable=self.message_var, style="Accent.TLabel", wraplength=640).grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        footer = ttk.Frame(outer)
        footer.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)
        self.cancel_button = ttk.Button(footer, text="Cancel", command=self._cancel)
        self.cancel_button.grid(row=0, column=1, padx=4)
        self.back_button = ttk.Button(footer, text="Back", command=self._back)
        self.back_button.grid(row=0, column=2, padx=4)
        self.next_button = ttk.Button(footer, text="Next", style="Primary.TButton", command=self._next)
        self.next_button.grid(row=0, column=3, padx=(4, 0))

        self.protocol("WM_DELETE_WINDOW", self._cancel)
        style_classic(self)
        fit_window_to_screen(self, preferred_width=760, preferred_height=600, min_width=640, min_height=460)
        self.grab_set()
        self._show_choose()

    # --- Helpers -------------------------------------------------------------------

    def _clear(self) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        self.message_var.set("")

    def _heading(self, text: str) -> None:
        ttk.Label(self.body, text=text, font="AppHeading").grid(row=0, column=0, sticky="w")

    def _note(self, parent, text: str, row: int, *, pady=(6, 0), style: str = "Muted.TLabel") -> ttk.Label:
        label = ttk.Label(parent, text=text, style=style, wraplength=680, justify="left")
        label.grid(row=row, column=0, columnspan=3, sticky="w", pady=pady)
        return label

    def _browse_row(self, row: int, label: str, variable: tk.StringVar, command) -> None:
        ttk.Label(self.body, text=label).grid(row=row, column=0, sticky="w", pady=(10, 2))
        entry_row = ttk.Frame(self.body)
        entry_row.grid(row=row + 1, column=0, sticky="ew")
        entry_row.columnconfigure(0, weight=1)
        ttk.Entry(entry_row, textvariable=variable).grid(row=0, column=0, sticky="ew")
        ttk.Button(entry_row, text="Browse…", command=command).grid(row=0, column=1, padx=(8, 0))

    def _pick_folder(self, variable: tk.StringVar, title: str) -> None:
        start = variable.get().strip()
        options = {"parent": self, "title": title, "mustexist": True}
        if start and Path(start).expanduser().is_dir():
            options["initialdir"] = str(Path(start).expanduser())
        chosen = filedialog.askdirectory(**options)
        if chosen:
            variable.set(chosen)

    def _pick_program(self) -> None:
        chosen = filedialog.askopenfilename(parent=self, title="Choose the agent's program")
        if chosen:
            self.program_var.set(chosen)

    def _set_buttons(self, *, back: bool, next_text: str, next_enabled: bool = True) -> None:
        self.back_button.configure(state="normal" if back else "disabled")
        self.next_button.configure(text=next_text, state="normal" if next_enabled else "disabled")

    # --- Page 1: choose --------------------------------------------------------------

    def _show_choose(self) -> None:
        self.page = PAGE_CHOOSE
        self._clear()
        self._heading("Which agent do you want to add?")
        self._note(self.body, "Agents that are already installed on this computer are listed first.", 1)
        self.choice_list = tk.Listbox(self.body, height=6, exportselection=False, activestyle="none")
        self.choice_list.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        self.choice_list.bind("<<ListboxSelect>>", lambda _event: self._update_choice())
        self.detail_label = self._note(self.body, "", 3, pady=(10, 0), style="TLabel")
        self.install_frame = ttk.Frame(self.body)
        self.install_frame.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.install_frame.columnconfigure(0, weight=1)
        self._fill_choices()
        self._update_choice()

    def _fill_choices(self, keep: str | None = None) -> None:
        self._choices = self.flow.choices()
        self.choice_list.delete(0, "end")
        for choice in self._choices:
            self.choice_list.insert("end", f"{choice.title}  -  {choice.detail}")
        keys = [c.key for c in self._choices]
        index = keys.index(keep) if keep in keys else 0
        self.choice_list.selection_set(index)

    def _current_choice(self) -> AgentChoice | None:
        selection = self.choice_list.curselection() if hasattr(self, "choice_list") else ()
        return self._choices[selection[0]] if selection else None

    def _update_choice(self) -> None:
        choice = self._current_choice()
        for child in self.install_frame.winfo_children():
            child.destroy()
        if choice is None:
            return
        info = choice.preset.agent if choice.preset else None
        text = choice.detail
        if info is not None and info.summary:
            text = f"{info.summary}\n\n{choice.detail}"
        self.detail_label.configure(text=text)

        if choice.state == CONFIGURED:
            self._set_buttons(back=False, next_text="Use this agent")
        elif choice.can_continue:
            self._set_buttons(back=False, next_text="Next")
        else:
            self._set_buttons(back=False, next_text="Next", next_enabled=False)

        if choice.state != FOUND and choice.state not in (CONFIGURED, CUSTOM) and info is not None:
            self._show_install_help(choice)

    def _show_install_help(self, choice: AgentChoice) -> None:
        info = choice.preset.agent
        frame = self.install_frame
        if info.install_hint:
            ttk.Label(frame, text=info.install_hint, style="Muted.TLabel", wraplength=680, justify="left").grid(
                row=0, column=0, columnspan=3, sticky="w"
            )
        if info.install_command:
            ttk.Label(frame, text="To install it, run this in a terminal:").grid(row=1, column=0, sticky="w", pady=(8, 2))
            command_var = tk.StringVar(value=info.install_command)
            row = ttk.Frame(frame)
            row.grid(row=2, column=0, columnspan=3, sticky="ew")
            row.columnconfigure(0, weight=1)
            ttk.Entry(row, textvariable=command_var, state="readonly").grid(row=0, column=0, sticky="ew")
            ttk.Button(row, text="Copy", command=lambda: self._copy(info.install_command)).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(frame, text="Check again", command=self._check_again).grid(row=3, column=0, sticky="w", pady=(10, 0))

    def _copy(self, text: str) -> None:
        self.clipboard_clear()
        self.clipboard_append(text)
        self.message_var.set("Copied. Paste it into a terminal window.")

    def _check_again(self) -> None:
        choice = self._current_choice()
        self.flow.refresh()
        self._fill_choices(choice.key if choice else None)
        self._update_choice()
        now = self._current_choice()
        self.message_var.set("Found it." if now and now.state == FOUND else "Still not found.")

    # --- Page 2: details ---------------------------------------------------------------

    def _show_details(self) -> None:
        self.page = PAGE_DETAILS
        self._clear()
        if self.flow.is_custom:
            self._show_custom_details()
        else:
            self._show_found_details()
        self._set_buttons(back=True, next_text="Next: try it")

    def _show_found_details(self) -> None:
        choice = self.flow.choice(self.flow.selected)
        info = choice.preset.agent
        self._heading(choice.title)
        row = 1
        if info.summary:
            self._note(self.body, info.summary, row, style="TLabel")
            row += 1
        self._note(self.body, choice.detail, row)
        row += 1
        self.folder_var.set(self.flow.workspace)
        self._browse_row(row, "Folder the agent should work in", self.folder_var, self._pick_agent_folder)
        row += 2
        self._note(self.body, "Choose a folder you are happy for the agent to read and change.", row)
        row += 1
        if info.uses_local_model:
            self._note(self.body, "This agent uses your local model, so the local model server must be running when you use it.", row)
        else:
            self._note(
                self.body,
                "This agent manages its own model or provider. Set that up inside the agent itself; "
                "AI Control Centre does not handle accounts, keys or online services.",
                row,
            )
        row += 1
        for warning in info.warnings:
            self._note(self.body, "• " + warning, row, pady=(4, 0))
            row += 1

    def _pick_agent_folder(self) -> None:
        self._pick_folder(self.folder_var, "Choose the folder the agent should work in")

    def _show_custom_details(self) -> None:
        self._heading("Add something else")
        self._note(self.body, "Describe the program you want to run. Nothing is saved until you finish.", 1)
        ttk.Label(self.body, text="Name").grid(row=2, column=0, sticky="w", pady=(10, 2))
        ttk.Entry(self.body, textvariable=self.name_var).grid(row=3, column=0, sticky="ew")
        self._browse_row(4, "Program to run", self.program_var, self._pick_program)
        ttk.Label(self.body, text="Extra options (optional)").grid(row=6, column=0, sticky="w", pady=(10, 2))
        ttk.Entry(self.body, textvariable=self.options_var).grid(row=7, column=0, sticky="ew")
        self._browse_row(8, "Folder it should work in", self.folder_var, self._pick_agent_folder)

        ttk.Label(self.body, text="When you start it, what should happen?").grid(row=10, column=0, sticky="w", pady=(12, 2))
        for index, style in enumerate(LAUNCH_STYLES):
            ttk.Radiobutton(
                self.body, text=LAUNCH_LABELS[style], value=style, variable=self.launch_var,
                command=self._launch_changed,
            ).grid(row=11 + index, column=0, sticky="w")
        self.port_frame = ttk.Frame(self.body)
        self.port_frame.grid(row=14, column=0, sticky="w", pady=(4, 0))
        ttk.Label(self.port_frame, text="Web port (optional):").pack(side="left")
        ttk.Entry(self.port_frame, textvariable=self.port_var, width=8).pack(side="left", padx=(8, 0))
        ttk.Label(self.port_frame, text="Leave empty and I will look for it when you try the agent.", style="Muted.TLabel").pack(
            side="left", padx=(8, 0)
        )

        ttk.Label(self.body, text="Which AI model does it use?").grid(row=15, column=0, sticky="w", pady=(12, 2))
        ttk.Radiobutton(self.body, text="My local AI model (the llama.cpp server)", value="local", variable=self.model_var).grid(
            row=16, column=0, sticky="w"
        )
        ttk.Radiobutton(
            self.body, text="Its own model or provider, set up inside the agent", value="own", variable=self.model_var
        ).grid(row=17, column=0, sticky="w")
        self._launch_changed()

    def _launch_changed(self) -> None:
        if hasattr(self, "port_frame") and self.port_frame.winfo_exists():
            if self.launch_var.get() == "browser":
                self.port_frame.grid()
            else:
                self.port_frame.grid_remove()

    def _collect_details(self) -> None:
        self.flow.workspace = self.folder_var.get().strip()
        if self.flow.is_custom:
            custom = self.flow.custom
            custom.name = self.name_var.get()
            custom.program = self.program_var.get()
            custom.arguments = self.options_var.get()
            custom.workspace = self.folder_var.get()
            custom.launch = self.launch_var.get()
            custom.uses_local_model = self.model_var.get() == "local"
            custom.port = self.port_var.get()

    # --- Page 3: try it ------------------------------------------------------------------

    def _show_try(self) -> None:
        self.page = PAGE_TRY
        self._clear()
        try:
            _config, launch = self.flow.trial_inputs()
        except AgentFlowError as exc:
            self._show_details()
            self.message_var.set("\n".join(exc.issues))
            return
        name = self.flow.custom.name.strip() if self.flow.is_custom else self.flow.choice(self.flow.selected).title
        self._heading(f"Try {name}")
        self._note(
            self.body,
            "Trying it first shows whether it works before you add it. " + _TRIAL_ADVICE[launch],
            1,
        )
        uses_model = self.flow.custom.uses_local_model if self.flow.is_custom else self.flow.choice(self.flow.selected).preset.agent.uses_local_model
        if uses_model:
            self._note(self.body, "Only the agent is started for this test, not your local model.", 2)
        self.try_button = ttk.Button(self.body, text="Try it now", style="Primary.TButton", command=self._start_trial)
        self.try_button.grid(row=3, column=0, sticky="w", pady=(12, 0))
        self.progress = ttk.Progressbar(self.body, mode="indeterminate")
        self.result_label = ttk.Label(self.body, text="", font="AppHeading", wraplength=680, justify="left")
        self.result_label.grid(row=5, column=0, sticky="w", pady=(12, 0))
        self.detail_frame = ttk.Frame(self.body)
        self.detail_frame.grid(row=6, column=0, sticky="ew")
        self.log_text = tk.Text(self.body, height=8, wrap="word", state="disabled")
        self.body.rowconfigure(7, weight=1)
        self._set_buttons(back=True, next_text="Add agent", next_enabled=False)
        self.result = None

    def _start_trial(self) -> None:
        try:
            config, launch = self.flow.trial_inputs()
        except AgentFlowError as exc:
            self.message_var.set("\n".join(exc.issues))
            return
        self.running = True
        self.result = None
        self.try_button.configure(state="disabled")
        for control in (self.back_button, self.next_button, self.cancel_button):
            control.configure(state="disabled")
        self.result_label.configure(text="Trying it…")
        self.progress.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        self.progress.start(12)
        work_dir = Path(tempfile.mkdtemp(prefix="acc-trial-"))

        def worker() -> None:
            try:
                result = run_agent_trial(config, launch, work_dir=work_dir)
            except Exception as exc:  # noqa: BLE001 - report instead of leaving the window waiting
                result = TrialResult(False, "The test could not be run.", (str(exc),))
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)
            self._results.put(result)

        threading.Thread(target=worker, daemon=True).start()
        self.after(200, self._poll_trial)

    def _poll_trial(self) -> None:
        try:
            result = self._results.get_nowait()
        except queue.Empty:
            self.after(200, self._poll_trial)
            return
        self._finish_trial(result)

    def _finish_trial(self, result: TrialResult) -> None:
        self.running = False
        if not self.winfo_exists():
            return
        self.progress.stop()
        self.progress.grid_remove()
        self.result = result
        self.flow.record_trial(result)
        self.result_label.configure(text=("✔ " if result.ok else "✘ ") + result.headline)
        for child in self.detail_frame.winfo_children():
            child.destroy()
        lines = [*result.details]
        if result.address:
            lines.append(f"Its web page is at {result.address}")
        if result.stop_problem:
            lines.append(result.stop_problem)
        for index, line in enumerate(line for line in lines if line):
            ttk.Label(self.detail_frame, text=line, style="Muted.TLabel", wraplength=680, justify="left").grid(
                row=index, column=0, sticky="w", pady=(4, 0)
            )
        if result.log_tail:
            self.log_text.grid(row=7, column=0, sticky="nsew", pady=(10, 0))
            self.log_text.configure(state="normal")
            self.log_text.delete("1.0", "end")
            self.log_text.insert("1.0", "\n".join(result.log_tail))
            self.log_text.configure(state="disabled")
        else:
            self.log_text.grid_remove()
        self.try_button.configure(state="normal", text="Try again")
        self.cancel_button.configure(state="normal")
        self.back_button.configure(state="normal")
        self._set_buttons(back=True, next_text="Add agent" if result.ok else "Add anyway")

    # --- Navigation -----------------------------------------------------------------------

    def _cancel(self) -> None:
        if self.running:
            return  # the test must finish so the agent is stopped
        self.destroy()

    def _back(self) -> None:
        if self.running:
            return
        if self.page == PAGE_TRY:
            self._show_details()
        elif self.page == PAGE_DETAILS:
            self._show_choose()

    def _next(self) -> None:
        if self.running:
            return
        if self.page == PAGE_CHOOSE:
            self._next_from_choose()
        elif self.page == PAGE_DETAILS:
            self._collect_details()
            problems = self.flow.issues(for_trial=True)
            if problems:
                self.message_var.set("\n".join(problems))
                return
            self._show_try()
        else:
            self._add()

    def _next_from_choose(self) -> None:
        choice = self._current_choice()
        if choice is None:
            return
        if choice.state == CONFIGURED:
            harness = self.flow.configured_harness(choice.key)
            self.on_use_existing(harness)
            self.destroy()
            return
        self.flow.select(choice.key)
        self._show_details()

    def _add(self) -> None:
        if self.result is not None and not self.result.ok:
            if not messagebox.askyesno(
                "Add anyway?",
                "The test did not pass. You can add the agent and fix it later, "
                "but it may not start.\n\nAdd it anyway?",
                parent=self,
            ):
                return
        try:
            pending = self.flow.build()
        except AgentFlowError as exc:
            self.message_var.set("\n".join(exc.issues))
            return
        self.on_added(pending)
        self.destroy()
