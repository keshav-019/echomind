from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from pydantic import BaseModel

from .agent import AgentOrchestrator
from .config import get_settings
from .protocol import ApprovalResponse, UserMessage, parse_client_message
from .providers.openai_provider import OpenAIProvider
from .session import ChatSession
from .speech import get_speech_to_text, get_text_to_speech
from .speech.tts import VoiceDownloadError
from .tools import default_registry  # noqa: F401  (import registers tools)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("echomind.agent")

app = FastAPI(title="EchoMind Agent Service")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe_audio(file: UploadFile) -> dict[str, object]:
    """Push-to-talk audio in, transcribed text out. Accepts whatever container
    format the browser's MediaRecorder produces (webm/opus, etc.) -- faster-whisper
    decodes it directly, no separate conversion step needed."""
    suffix = Path(file.filename or "audio").suffix or ".webm"
    data = await file.read()

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    try:
        result = await get_speech_to_text().transcribe(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    if not result.success:
        raise HTTPException(status_code=422, detail=result.output)

    return {"text": result.output, "data": result.data}


class SpeakRequest(BaseModel):
    text: str


@app.post("/speak")
async def speak_text(request: SpeakRequest) -> Response:
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty")

    try:
        audio_bytes = await get_text_to_speech().synthesize(request.text)
    except VoiceDownloadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return Response(content=audio_bytes, media_type="audio/wav")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    provider = OpenAIProvider(api_key=settings.openai_api_key, model=settings.openai_model)
    orchestrator = AgentOrchestrator(provider=provider)
    session = ChatSession()
    active_task: asyncio.Task | None = None

    async def handle_message(text: str) -> None:
        try:
            async for event in orchestrator.handle_user_message(session, text):
                await websocket.send_json(event)
        except Exception as exc:
            logger.exception("Failed to handle user message")
            await websocket.send_json({"type": "error", "payload": {"message": f"Agent error: {exc}"}})

    try:
        while True:
            raw = await websocket.receive_json()

            try:
                message = parse_client_message(raw)
            except Exception as exc:
                await websocket.send_json({"type": "error", "payload": {"message": f"Invalid message: {exc}"}})
                continue

            if isinstance(message, UserMessage):
                # handle_message runs as a background task, not an inline
                # await, so this loop keeps calling receive_json() while a
                # tool call is pending approval -- awaiting it inline would
                # mean the approval_response needed to unblock it could never
                # actually be received (confirmed with an isolated
                # reproduction of this exact deadlock before this fix).
                if active_task is not None and not active_task.done():
                    await websocket.send_json(
                        {"type": "error", "payload": {"message": "Still processing the previous message."}}
                    )
                    continue
                active_task = asyncio.create_task(handle_message(message.text))
            elif isinstance(message, ApprovalResponse):
                session.resolve_approval(message.call_id, message.approved)
    except WebSocketDisconnect:
        logger.info("Client disconnected")
        if active_task is not None:
            active_task.cancel()
    except Exception:
        logger.exception("Unhandled error in websocket loop")
        await websocket.send_json({"type": "error", "payload": {"message": "Internal server error."}})
