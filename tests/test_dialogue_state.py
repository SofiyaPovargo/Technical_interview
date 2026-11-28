from __future__ import annotations

from dataclasses import dataclass

from technical_interview_model.dialogue.state import (
    build_system_prompt,
    messages_from_turns,
)


@dataclass
class FakeTurn:
    role: str
    text: str


def test_build_system_prompt_contains_params() -> None:
    prompt = build_system_prompt(
        "Data Scientist", "middle", ["classic_ml", "sql_data"], 45
    )
    assert "Data Scientist" in prompt
    assert "middle" in prompt
    assert "classic_ml, sql_data" in prompt
    assert "45" in prompt


def test_messages_from_turns_maps_roles() -> None:
    turns = [
        FakeTurn(role="candidate", text="Привет"),
        FakeTurn(role="interviewer", text="Как избежать переобучения?"),
    ]
    messages = messages_from_turns("system", turns)
    assert messages[0] == {"role": "system", "content": "system"}
    assert messages[1] == {"role": "user", "content": "[CANDIDATE] Привет"}
    assert messages[2] == {
        "role": "assistant",
        "content": "Как избежать переобучения?",
    }


def test_clean_reply_removes_markers() -> None:
    from technical_interview_model.llm.interviewer import clean_reply

    assert clean_reply("Прекрасно, [CANDIDATE].  Вопрос?") == "Прекрасно, . Вопрос?"
    assert clean_reply("Интервьюер: Как дела?") == "Как дела?"
