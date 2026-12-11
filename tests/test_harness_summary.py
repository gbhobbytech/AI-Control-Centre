"""Plain descriptions of agents for lists."""

from __future__ import annotations

from pathlib import Path

from ai_control_centre.domain import (
    DockerServiceConfig,
    HarnessConfig,
    ProcessServiceConfig,
    TerminalServiceConfig,
)
from ai_control_centre.harnesses import harness_summary

TERMINAL = TerminalServiceConfig(id="term", display_name="Term", executable=Path("/bin/true"), cwd=Path("/"))
WEB = ProcessServiceConfig(
    id="web", display_name="Web", executable=Path("/bin/true"), cwd=Path("/"), open_url="http://127.0.0.1:3080"
)
BACKGROUND = ProcessServiceConfig(id="bg", display_name="Background", executable=Path("/bin/true"), cwd=Path("/"))
DOCKER = DockerServiceConfig(id="dmz", display_name="DMZ", container_name="dmz", open_url="http://127.0.0.1:3000")
SERVICES = {"term": TERMINAL, "web": WEB, "bg": BACKGROUND, "dmz": DOCKER}


def test_a_terminal_agent_with_its_own_model():
    harness = HarnessConfig("h", "H", ("term",), uses_local_model=False)
    assert harness_summary(harness, SERVICES) == "opens in a terminal window, uses its own model"


def test_a_web_agent_that_uses_the_local_model():
    harness = HarnessConfig("h", "H", ("web",), open_service="web")
    assert harness_summary(harness, SERVICES) == "opens in your web browser, uses your local model"


def test_a_docker_agent_with_a_page_counts_as_a_browser_agent():
    assert harness_summary(HarnessConfig("h", "H", ("dmz",), open_service="dmz"), SERVICES).startswith("opens in your web browser")


def test_an_agent_with_nothing_to_open_runs_in_the_background():
    assert harness_summary(HarnessConfig("h", "H", ("bg",)), SERVICES).startswith("runs in the background")
    # A page that is not the one to open does not make it a browser agent.
    assert harness_summary(HarnessConfig("h", "H", ("web",)), SERVICES).startswith("runs in the background")


def test_a_browser_page_is_described_in_preference_to_a_terminal():
    harness = HarnessConfig("h", "H", ("term", "web"), open_service="web")
    assert harness_summary(harness, SERVICES).startswith("opens in your web browser")


def test_a_missing_service_is_explained():
    harness = HarnessConfig("h", "H", ("term", "ghost"))
    assert harness_summary(harness, SERVICES) == "not set up yet (ghost missing), uses your local model"


def test_an_agent_waiting_to_be_saved_says_so_and_uses_its_launch_style():
    harness = HarnessConfig("h", "H", ("new_tool",), uses_local_model=False)
    text = harness_summary(harness, SERVICES, {"new_tool": "terminal"})
    assert text == "opens in a terminal window, uses its own model (not saved yet)"
    assert harness_summary(HarnessConfig("h", "H", ("term",)), SERVICES, {"other": "browser"}).endswith("local model")
