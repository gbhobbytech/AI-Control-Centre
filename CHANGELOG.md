# Changelog

Notable changes to AI Control Centre are recorded here.

This file is intentionally concise. Detailed implementation history remains available in the Git commit log.

## 1.3.0 (in development)

- Optional task environments, including Image with ComfyUI, and a Setup Wizard rebuilt around them.
- Agent onboarding: Add an Agent finds installed agent tools (OpenCode, DeepSeek Harness) and adds them.
- Agent launch choice on the main window: **Harness only** or **Harness + local inference**, remembered per harness. Local inference can be started or stopped while the agent keeps running.
- OpenCode support: detection, manual selection and a terminal preset. OpenCode's configuration and credentials are never touched; its background server is never stopped.
- Several llama.cpp installations: discovered side by side and chosen per model; existing single-engine setups are unchanged.
- GGUF discovery reads file headers: vision projectors, adapters and speculative-decoding heads are no longer offered as models (or as the lightest Prompt Helper model); projectors are paired with their model when certain and can be chosen by hand.
- Model tuning: automatic GPU fitting as an alternative to fixed GPU layers, CPU thread counts, vision projector, inference engine and advanced arguments. Settings an older llama.cpp does not support are named before launch.
- An externally started llama-server already serving the requested model is used as it is; a caution appears before starting GPU work while other programs hold the GPU memory.
- Appearance is built on the shared Enlighten UI design system (vendored, pinned), adding a "system" appearance that follows the desktop.
- Stopped services no longer linger as zombie processes.
- Tests no longer depend on the developer's own installations.

See `docs/v1.3.0-notes.md` for decisions, verification results and known limitations.

## Unreleased

- Added `uses_local_model` for Agent harnesses. A harness that manages its own model or provider (for example a tool configured for a cloud service) can now run without starting the local llama.cpp server.
- Settings and the Setup Wizard grey out the Agent model list for such a harness, keep the previous choice, and explain why.
- The custom harness dialog has a "This agent uses the local model" option.
- AI Control Centre still does not manage cloud access, API keys or provider settings.
- Added agent presets: a preset can now describe an agent tool (opens in a browser, in a terminal, or runs in the background; whether it uses the local model; how to find and install it) and add both its service and its Agent harness. DeepSeek Harness and OpenCode are included. Presets hold no provider settings or credentials.
- Added agent discovery: `ai-control-centre discover` now also reports whether DeepSeek Harness and OpenCode are installed, ready to add, already set up or in need of attention, and shows how to install a missing one. It also checks that a runtime an agent needs, such as Node, is present. Discovery only reads files; it never runs or installs anything.
- Added **Add an Agent** to Setup and Settings. It lists agents found on this computer, asks only for the folder the agent should work in, tries the agent once and says in plain words whether it works, then adds it. Choosing an agent that is already set up is one click. "Something else" adds any other program by asking how it should open (terminal window, web browser or background) and which model it uses; for a web tool the try finds its address and login behaviour automatically. Nothing is saved until Setup or Settings is saved.
- Tokens that appear in an agent's log are hidden before anything is shown.
- Added **open with login address**. A web agent that prints a login token when it starts (DeepSeek Harness) can opt in with `open_url_from_log = true`; Open then finds that address in the current run's log and opens it, so there is no need to dig it out of the log. The address is used once and is never saved, shown or exported. The Logs window and `ai-control-centre logs` hide it for these services. An address from an earlier run is never used.
- The agent lists in Setup and Settings now describe each agent in plain words (for example "OpenCode - opens in a terminal window, uses its own model") instead of showing internal ids, and mark agents that are not saved yet.
- Removing an agent now explains what will happen: whether it is the agent currently chosen for Agent (which then becomes unavailable), whether it was never saved, and that its program is not uninstalled.
- Renamed the old agent buttons to "Scan Existing Services" and "Group Services…" (the old Scan and Custom Harness behaviour is unchanged).

## 1.1.1

- Added power-of-two sliders for model context and maximum reply tokens.
- Added linked context/reply tuning with a simple chain toggle.
- Linked reply length defaults to half of the selected context.
- Added compact step controls for increasing and decreasing token limits.
- Improved model-tuning layout at normal Settings window sizes.
- Preserved integer-based model tuning configuration for backward compatibility.

## 1.0.8

- Removed the installer's unnecessary pip upgrade and package-install steps.
- Made installation independent of PyPI/network access.
- Launches the installed application directly from its copied source tree using the private virtual environment.
- Added regression coverage to prevent reintroducing a pip/network dependency.

## 1.0.7

- Added prerequisite checks before modifying an existing installation.
- Added first-run configuration bootstrap so a fresh installation can open the Setup Wizard immediately.
- Preserved existing user configuration during reinstall and update.
- Added a real virtual-environment creation test.
- Added clearer dependency guidance for Ubuntu, Pop!_OS, Linux Mint, Debian, Fedora and Arch Linux.
- Added validation for Python version, Tkinter, `rsync` and source-tree requirements.
- Preserved an existing installation when preflight checks fail.
- Aligned package and application version metadata at 1.0.7.
- Updated packaged install, update and uninstall guidance.

## 1.0.2

- Fixed a V0.x-to-V1 migration edge case involving a stale profile-level `open_service`.
- Agent profiles now ignore that legacy field when a valid V1 harness is selected.
- Setup and Preferences remove the obsolete field when migrated configuration is saved.

## 1.0.0

V1 established the current configuration and Agent-harness model.

Key changes included:

- V1 task configuration for Coding, Chat and Agent.
- Agent harness selection rather than permanently tying Agent to one automation runtime.
- V1 model-tuning review for selected task models.
- Migration handling for earlier V0.x Agent configuration.

## 0.9.2

- Added hardware-aware model-tuning suggestions.
- Added Conservative, Balanced and Maximum GPU starting presets.
- Used detected GPU VRAM, system RAM and GGUF size to produce cautious starting values.
- Added warnings when a model is close to available system-RAM capacity.
- Kept all suggested values editable rather than replacing manual tuning.

## 0.9.0

- Added per-model llama.cpp tuning for GPU layers, context length, reply length, K/V cache formats, flash attention and startup timeout.
- Added model-setting review before first launch under the new tuning system.
- Added Save & Launch behaviour using normal service and conflict checks.
- Added import of supported launch values from a matching running llama.cpp process.
- Added configurable light/dark appearance, primary/accent colours and text size.
- Added improved launch-failure reporting with exit codes and log paths.

## 0.8.0

- Added the Setup Wizard.
- Added permanent Settings and model-root configuration.
- Added recursive GGUF discovery from user-selected model roots.
- Added Coding, Chat and Agent default-model selectors.
- Added Prompt Helper model selection.
- Added Prompt Helper CPU, GPU and Auto processing modes.
- Added optional retained Prompt Helper behaviour.
- Added advanced Prompt Helper controls for GPU layers, context length, port, startup timeout and K/V cache types.
- Added atomic configuration writes.
- Added setup-completion tracking.
- Added Prompt Helper state information to the System panel.
- Added resource-conflict handling for Prompt Helper GPU use.

## 0.7

- Introduced the lower workspace layout with the System panel and Prompt Workshop.
- Added prompt drafting, refinement, copy and task hand-off controls.

## Earlier development

Earlier development history is preserved in the Git commit log.
