from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

SYSTEM_PROMPT_BASE = (
    "Ты — технический интервьюер. Задавай один вопрос за раз. "
    "Не раскрывай ответ. Используй retrieved context только для выбора "
    "вопроса и follow-up. Будь доброжелателен, но требователен."
)

OPENING_CANDIDATE = "Здравствуйте! Готов начать интервью."


class TurnLike(Protocol):
    role: str
    text: str


def build_system_prompt(
    position: str,
    level: str,
    topics: Sequence[str],
    duration_min: int,
) -> str:
    topics_str = ", ".join(topics) if topics else "classic_ml, statistics_probability"
    return (
        f"{SYSTEM_PROMPT_BASE}\n\n"
        f"Параметры интервью: позиция — {position} ({level}); "
        f"темы — {topics_str}; длительность — {duration_min} минут."
    )


def messages_from_turns(
    system_prompt: str,
    turns: Sequence[TurnLike],
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for turn in turns:
        if turn.role == "candidate":
            messages.append({"role": "user", "content": f"[CANDIDATE] {turn.text}"})
        else:
            messages.append({"role": "assistant", "content": turn.text})
    return messages
