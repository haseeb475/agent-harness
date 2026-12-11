"""Integration: every request starts with the bytes the last one sent.

Providers serve a repeated request start from their prefix cache, at a
fraction of the price and faster. That only pays if the harness does not
rewrite the start: the system message, then every finished turn, must go out
byte-for-byte the same on every later call. Content that changes per turn —
the date, retrieved memory, working notes — rides on the turn's own message
instead (ADR-122).

Driven through the real ``Repl`` with only the model replaced (ADR-014), and
asserted on what was *sent*. The turns are shaped to hit every writer that
used to rewrite the system message: the date every turn, the notes at the
start of each turn, and a note written partway through a turn, which used
to change the system message between two calls of the same run.
"""

from pathlib import Path
from typing import Any

import pytest
from harness import cli, session
from harness.config import load_settings
from harness.context import UNCHANGED_SECTION
from harness.memory.scratchpad import NOTES_SECTION_HEADER
from harness.prompts import DATE_SECTION_HEADER
from tests.fakes import ScriptedLLM, call, text

_CONFIG = """
llm_base_url: https://example.invalid
llm_model: test-model
temperature: 0.0
max_iterations: 0
workspace_path: workspace
memory_path: memory
memory_enabled: false
skills_enabled: false
mcp_enabled: false
metrics_enabled: false
traces_enabled: false
subagents_enabled: false
budget_enabled: false
notes_enabled: true
"""


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A runnable project directory with the scratchpad on."""
    (tmp_path / "workspace").mkdir()
    (tmp_path / "memory").mkdir()
    (tmp_path / "config.yaml").write_text(_CONFIG, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    return tmp_path


def _requests(project: Path, monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Run three turns on one REPL and return every request the model got.

    Turn one answers at once. Turn two writes a note and then answers, so it
    makes two calls with a note change between them. Turn three answers at
    once, with the notes unchanged since turn two.
    """
    script = ScriptedLLM(
        [
            text("first answer"),
            call("note_write", content="- step one done"),
            text("second answer"),
            text("third answer"),
        ]
    )
    monkeypatch.setattr(session, "OpenAICompatibleClient", lambda settings, **_: script)
    repl = cli.Repl(load_settings(), trace=False)
    try:
        repl.ask("first question")
        repl.ask("second question")
        repl.ask("third question")
    finally:
        repl.close()
    return [messages for messages, _tools in script.calls]


def _last_user_index(messages: list[Any]) -> int:
    """Index of the turn's own message in one request."""
    return max(i for i, m in enumerate(messages) if m.get("role") == "user")


def test_the_system_message_is_identical_on_every_request(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The date, the notes and a mid-run note write all left it alone."""
    requests = _requests(project, monkeypatch)

    assert len(requests) == 4
    systems = {str(messages[0]["content"]) for messages in requests}
    assert len(systems) == 1
    (system,) = systems
    assert "step one done" not in system
    assert f"{NOTES_SECTION_HEADER}\n" not in system


def test_a_finished_turn_is_a_prefix_of_every_later_request(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last request of each turn starts every request after it.

    That is the cacheable part: everything up to the end of a finished turn
    goes out again unchanged, however much later turns add.
    """
    requests = _requests(project, monkeypatch)
    last_of_turn = [requests[0], requests[2]]

    for finished in last_of_turn:
        for later in requests[requests.index(finished) + 1 :]:
            assert later[: len(finished)] == finished


def test_within_a_turn_only_the_turn_s_own_message_changes(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note written mid-run reaches the next call, and moves nothing else.

    ADR-105's freshness guarantee survives the move: the note is in front of
    the model on the very next request.
    """
    requests = _requests(project, monkeypatch)
    before, after = requests[1], requests[2]
    turn = _last_user_index(before)

    assert after[:turn] == before[:turn]
    assert "step one done" not in str(before[turn]["content"])
    assert "step one done" in str(after[turn]["content"])
    assert after[turn]["content"].startswith("second question")


def test_an_unchanged_section_is_sent_once_and_then_pointed_at(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Turn three carries pointers, not copies, for what did not change."""
    requests = _requests(project, monkeypatch)
    last = requests[3]
    latest = str(last[_last_user_index(last)]["content"])

    assert latest.startswith("third question")
    assert f"{NOTES_SECTION_HEADER}\n{UNCHANGED_SECTION}" in latest
    assert f"{DATE_SECTION_HEADER}\n{UNCHANGED_SECTION}" in latest
    assert "step one done" not in latest
