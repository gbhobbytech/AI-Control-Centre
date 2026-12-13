# AI Control Centre

A lightweight Linux control panel for running local AI services without manually managing processes, ports, models and GPU resources.

**Current release: 1.2.0** - version 1.3.0 is in development on the `feature/v1.3.0` branch.

![AI Control Centre main window](assets/screenshots/main-window.png)

AI Control Centre is designed for local AI workstations where several tools may compete for CPU, RAM and GPU resources. It starts the services required for the selected task, checks readiness, monitors the system and keeps machine-specific configuration separate from the application.

## Key features

- **Coding, Chat, Agent and Image** task environments
- recursive local GGUF discovery, including split models, with vision projectors and other supporting files kept out of model lists
- per-model llama.cpp tuning, including automatic GPU fitting, CPU threads and vision projectors
- several llama.cpp installations side by side, chosen per model
- configurable Agent harnesses, including OpenCode and opt-in DeepSeek Harness support
- Agent launch choice: **Harness only** or **Harness + local inference**
- dependency-aware service startup and shutdown
- readiness checks and service logs
- CPU, RAM, GPU, VRAM and temperature monitoring where supported
- resource-conflict handling for competing workloads
- Prompt Workshop with configurable CPU/GPU Prompt Helper
- user-level Linux installation with desktop launcher

AI Control Centre manages services you have already installed and configured. It does not install llama.cpp, ComfyUI, Docker, AI models or other AI applications for you.

## Requirements

AI Control Centre currently targets desktop Linux.

Required:

- Python 3.11 or newer
- Python virtual-environment support
- Tkinter
- `rsync`
- Bash

Ubuntu, Pop!_OS, Linux Mint and Debian:

```bash
sudo apt update
sudo apt install -y python3-venv python3-tk rsync
```

Fedora:

```bash
sudo dnf install python3 python3-tkinter rsync
```

Arch Linux:

```bash
sudo pacman -S python tk rsync
```

The installer checks prerequisites before modifying an existing installation.

## Install

Clone the repository:

```bash
git clone https://github.com/gbhobbytech/AI-Control-Centre.git
cd AI-Control-Centre
```

Install for the current user:

```bash
chmod +x installer/install.sh installer/uninstall.sh
./installer/install.sh
```

The application is installed under:

```text
~/.local/share/ai-control-centre
```

User configuration and runtime state remain separate:

```text
~/.config/ai-control-centre
~/.local/state/ai-control-centre
```

Existing configuration is preserved when the installer is run again.

## Launch

Open **AI Control Centre** from your Linux application menu or run:

```bash
ai-control-centre gui
```

If `~/.local/bin` is not on your shell `PATH`:

```bash
~/.local/bin/ai-control-centre gui
```

To open the Setup Wizard directly:

```bash
ai-control-centre setup
```

## First run

The Setup Wizard guides you through:

1. hardware and model-location detection
2. local GGUF discovery
3. Coding, Chat and Agent model selection
4. Agent harness selection
5. model tuning
6. Prompt Helper settings
7. review and save

Settings can later be changed from **Preferences > Settings**. Models can be rediscovered with **Preferences > Rescan Models**.

## Model and resource management

Each main llama.cpp model can store its own launch settings (Settings > Model tuning):

- **GPU allocation**: a fixed number of GPU layers, or **Fit automatically**, where llama.cpp places as many layers on the GPU as fit while keeping a chosen amount of VRAM free (`--fit on --fit-target`)
- context length, maximum reply length, K/V cache formats and flash attention
- generation and batch CPU threads (Auto leaves llama.cpp's own default)
- **vision**: a model's projector (`mmproj`) is paired automatically when it sits in the same folder with the same GGUF name, or can be chosen by hand
- the **inference engine** (which llama.cpp installation runs the model)
- advanced arguments, passed to llama-server as separate arguments without a shell
- startup timeout

Settings the chosen llama-server does not support (read from its `--help`) are named before anything is stopped or started, so older llama.cpp builds remain usable with the settings they understand.

AI Control Centre also provides **Conservative**, **Balanced** and **Maximum GPU** starting suggestions based on detected hardware and model size. These are starting points rather than guaranteed optimal settings.

The System panel can display CPU, RAM, GPU, VRAM and temperature information where supported. Resource conflicts can be detected before competing launcher-controlled workloads are started.

## Several llama.cpp installations

Discovery finds llama.cpp installations in the usual folders and copies kept beside them (for example `~/ai/apps/llama.cpp` and `~/ai/apps/llama.cpp-qwen4`). The llama-server chosen in the Setup Wizard is the **default engine** for every model; another installation can be chosen for individual models in Model tuning, or added by browsing to its `llama-server`. Additional engines are kept in `settings.toml`:

```toml
[engines.llama_cpp_qwen4]
display_name = "llama.cpp-qwen4"
executable = "~/ai/apps/llama.cpp-qwen4/build/bin/llama-server"
```

and a model uses one with `engine = "llama_cpp_qwen4"` in `models.toml`. Existing single-engine configurations need no change.

## Agent harnesses

Agent combines a **harness** (the agent program, such as OpenCode) with an optional local model. Each harness starts in one of two ways, chosen on the main window under the task buttons:

- **Harness only** - only the agent starts. No local model or llama.cpp is needed and no GPU memory is reserved; the agent uses the providers set up inside it (for example online GPT or Claude models).
- **Harness + local inference** - the llama.cpp server starts with the Agent model, AI Control Centre waits until it is ready, then starts the agent. The main window shows the local address (for example `http://127.0.0.1:8080/v1`) to use in the agent's own provider settings.

The choice is remembered for each harness. While the agent is running, switching it offers to start or stop only the local model server; the agent keeps running. A harness whose service depends on the model server always uses local inference.

### OpenCode

OpenCode is found in its usual install folders (for example `~/.opencode/bin`), or can be chosen by hand with **Add an Agent**. It opens in a terminal window in the folder you choose. AI Control Centre never reads or changes OpenCode's configuration, provider definitions or credentials: models and providers, local or online, are set up inside OpenCode. OpenCode's own background server is never stopped by AI Control Centre; only the terminal interface it opened is.

## Running servers you started yourself

AI Control Centre never stops a program it did not start. If a llama-server you started yourself is already listening on the configured port and serves the model a task asks for, it is used as it is. Before starting GPU work while another program holds most of the GPU memory, the main window asks first.

To add an agent, open **Preferences > Settings > Agent Harnesses** (or the Models step of the Setup Wizard) and choose **Add an Agent…**. Agents installed on this computer are listed first, with install instructions for the others. AI Control Centre never downloads or installs software for you. Choose the folder the agent should work in, press **Try it now** to see whether it works, then add it. Choose **Something else…** for any other program that runs on this computer.

By default Agent also starts your local llama.cpp model. For a harness that manages its own model or provider, untick **This agent uses the local model** when adding it (or set `uses_local_model = false` on the harness in `profiles.toml`). AI Control Centre then starts only the harness's own services. Cloud access and API keys are configured inside the agent itself, never here.

## Configuration

AI Control Centre uses TOML configuration for:

- application settings
- services
- models
- task profiles

Machine-specific paths, ports and model choices are kept outside the main program logic.

Reference configuration for the original development workstation is available under:

```text
examples/reference/
```

It is an example, not a required directory layout.

## Command line

The GUI is the normal interface, but service-management commands are also available:

```bash
ai-control-centre status
ai-control-centre models list
ai-control-centre gpu
ai-control-centre stop-all
```

Run:

```bash
ai-control-centre --help
```

for the complete command list.

## Update

Stop launcher-owned services:

```bash
ai-control-centre stop-all
```

Then run the installer from the newer source tree:

```bash
./installer/install.sh
```

Application files are replaced while user configuration and runtime state are preserved.

## Uninstall

Run:

```bash
./installer/uninstall.sh
```

The uninstaller removes AI Control Centre itself. It leaves your configuration, models, llama.cpp, ComfyUI, Docker data and other AI tools untouched.

## Design system

The interface uses the shared [Enlighten UI](https://github.com/gbhobbytech/enlighten-ui) design system. A pinned, unmodified copy ships in `src/ai_control_centre/_vendor/enlighten_ui` (see `enlighten_ui.toml` there) so installation needs no network access. To move to a newer release:

```bash
python tools/vendor_enlighten_ui.py --repo https://github.com/gbhobbytech/enlighten-ui.git --ref <tag-or-commit>
```

## Development

Create an editable environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the automated tests:

```bash
PYTHONPATH=src python -m pytest -q
```

## Project scope

AI Control Centre is intentionally a small, task-oriented control layer rather than a general AI application catalogue, model marketplace or infrastructure dashboard.

Its focus is user-configured local AI services on Linux, particularly systems where GPU memory and other resources need to be managed carefully.

## Licence

AI Control Centre is released under the MIT License. See [LICENSE](LICENSE).
