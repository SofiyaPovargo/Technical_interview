from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from sqlalchemy.orm import Session

from technical_interview_model.api.schemas import (
    SessionCreate,
    SessionOut,
    TextTurnRequest,
    TurnOut,
    TurnResponse,
    WarmupResponse,
)
from technical_interview_model.config import get_settings
from technical_interview_model.db.models import InterviewSession, Turn
from technical_interview_model.db.session import get_db
from technical_interview_model.dialogue.state import (
    OPENING_CANDIDATE,
    build_system_prompt,
    messages_from_turns,
)
from technical_interview_model.llm import interviewer
from technical_interview_model.speech import asr, vad

router = APIRouter(prefix="/api", tags=["interview"])

DbSession = Annotated[Session, Depends(get_db)]


def _get_session(db: Session, session_id: str) -> InterviewSession:
    session = db.get(InterviewSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session not found")
    return session


def _build_messages(session: InterviewSession) -> list[dict[str, str]]:
    settings = get_settings()
    turns = sorted(session.turns, key=lambda turn: turn.created_at)
    recent = turns[-settings.llm_context_turns :]
    return messages_from_turns(session.system_prompt, recent)


def _generate(session: InterviewSession) -> str:
    try:
        return interviewer.generate_reply(_build_messages(session))
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"LLM unavailable: {exc}. Run POST /api/warmup first.",
        ) from exc


def _add_turn(
    db: Session,
    session: InterviewSession,
    role: str,
    text: str,
    audio_path: str | None = None,
) -> Turn:
    turn = Turn(session_id=session.id, role=role, text=text, audio_path=audio_path)
    db.add(turn)
    db.flush()
    return turn


def _interviewer_turn(db: Session, session: InterviewSession) -> Turn:
    reply = _generate(session)
    turn = _add_turn(db, session, "interviewer", reply)
    db.commit()
    db.refresh(turn)
    return turn


@router.post("/warmup", response_model=WarmupResponse)
def warmup() -> WarmupResponse:
    settings = get_settings()
    try:
        _model, _tokenizer, device = interviewer.get_interviewer()
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"cannot load model: {exc}"
        ) from exc
    return WarmupResponse(loaded=True, model=settings.llm_model_repo, device=device)


@router.post("/sessions", response_model=SessionOut)
def create_session(payload: SessionCreate, db: DbSession) -> SessionOut:
    system_prompt = build_system_prompt(
        payload.position, payload.level, payload.topics, payload.duration_min
    )
    session = InterviewSession(
        position=payload.position,
        level=payload.level,
        topics=payload.topics,
        duration_min=payload.duration_min,
        system_prompt=system_prompt,
    )
    db.add(session)
    db.flush()
    _add_turn(db, session, "candidate", OPENING_CANDIDATE)
    db.commit()
    db.refresh(session)

    try:
        _interviewer_turn(db, session)
    except HTTPException:
        pass
    db.refresh(session)
    return SessionOut.model_validate(session)


@router.get("/sessions/{session_id}", response_model=SessionOut)
def get_session(session_id: str, db: DbSession) -> SessionOut:
    return SessionOut.model_validate(_get_session(db, session_id))


@router.post("/sessions/{session_id}/opening", response_model=TurnOut)
def generate_opening(session_id: str, db: DbSession) -> TurnOut:
    session = _get_session(db, session_id)
    if any(turn.role == "interviewer" for turn in session.turns):
        raise HTTPException(status_code=409, detail="opening already exists")
    turn = _interviewer_turn(db, session)
    return TurnOut.model_validate(turn)


@router.post("/sessions/{session_id}/text", response_model=TurnResponse)
def add_text_turn(
    session_id: str, payload: TextTurnRequest, db: DbSession
) -> TurnResponse:
    session = _get_session(db, session_id)
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="empty text")
    _add_turn(db, session, "candidate", text)
    db.commit()
    db.refresh(session)
    reply_turn = _interviewer_turn(db, session)
    return TurnResponse(
        session_id=session.id,
        transcript=text,
        reply=reply_turn.text,
        turn=TurnOut.model_validate(reply_turn),
    )


@router.post("/sessions/{session_id}/turn", response_model=TurnResponse)
async def add_audio_turn(
    session_id: str,
    audio: Annotated[UploadFile, File()],
    db: DbSession,
) -> TurnResponse:
    settings = get_settings()
    session = _get_session(db, session_id)

    session_dir = Path(settings.audio_dir) / session.id
    session_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(audio.filename or "turn.webm").suffix or ".webm"
    audio_path = session_dir / f"{uuid.uuid4().hex}{suffix}"
    audio_path.write_bytes(await audio.read())

    if not vad.has_speech(audio_path):
        raise HTTPException(status_code=422, detail="speech not detected")

    transcript = asr.transcribe(audio_path)
    if not transcript:
        raise HTTPException(status_code=422, detail="could not transcribe audio")

    _add_turn(db, session, "candidate", transcript, audio_path=str(audio_path))
    db.commit()
    db.refresh(session)
    reply_turn = _interviewer_turn(db, session)
    return TurnResponse(
        session_id=session.id,
        transcript=transcript,
        reply=reply_turn.text,
        turn=TurnOut.model_validate(reply_turn),
    )


@router.get("/sessions/{session_id}/export")
def export_script(session_id: str, db: DbSession) -> Response:
    session = _get_session(db, session_id)
    turns = sorted(session.turns, key=lambda turn: turn.created_at)
    payload = {
        "session_id": session.id,
        "position": session.position,
        "level": session.level,
        "topics": session.topics,
        "duration_min": session.duration_min,
        "created_at": session.created_at.isoformat(),
        "turns": [
            {
                "role": turn.role,
                "text": turn.text,
                "created_at": turn.created_at.isoformat(),
            }
            for turn in turns
        ],
    }
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    return Response(
        content=body,
        media_type="application/json; charset=utf-8",
        headers={
            "Content-Disposition": (
                f'attachment; filename="interview_{session.id}.json"'
            )
        },
    )
