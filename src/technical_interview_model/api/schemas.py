from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class SessionCreate(BaseModel):
    position: str = "Data Scientist"
    level: str = "middle"
    topics: list[str] = Field(
        default_factory=lambda: ["classic_ml", "statistics_probability"]
    )
    duration_min: int = 60


class TurnOut(BaseModel):
    id: str
    role: str
    text: str
    created_at: datetime

    model_config = {"from_attributes": True}


class SessionOut(BaseModel):
    id: str
    position: str
    level: str
    topics: list[str]
    duration_min: int
    created_at: datetime
    turns: list[TurnOut]

    model_config = {"from_attributes": True}


class TurnResponse(BaseModel):
    session_id: str
    transcript: str | None = None
    reply: str
    turn: TurnOut


class TextTurnRequest(BaseModel):
    text: str


class WarmupResponse(BaseModel):
    loaded: bool
    model: str
    device: str
