from __future__ import annotations

import logging

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .agent import AgentOrchestrator
from .config import get_settings
from .protocol import ApprovalResponse, UserMessage, parse_client_message
from .providers.openai_provider import OpenAIProvider
from .session import ChatSession
from .tools import default_registry  # noqa: F401  (import registers tools)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("echomind.agent")

app = FastAPI(title="EchoMind Agent Service")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    provider = OpenAIProvider(api_key=settings.openai_api_key, model=settings.openai_model)
    orchestrator = AgentOrchestrator(provider=provider)
    session = ChatSession()

    try:
        while True:
            raw = await websocket.receive_json()

            try:
                message = parse_client_message(raw)
            except Exception as exc:
                await websocket.send_json({"type": "error", "payload": {"message": f"Invalid message: {exc}"}})
                continue

            if isinstance(message, UserMessage):
                try:
                    async for event in orchestrator.handle_user_message(session, message.text):
                        await websocket.send_json(event)
                except Exception as exc:
                    logger.exception("Failed to handle user message")
                    await websocket.send_json({"type": "error", "payload": {"message": f"Agent error: {exc}"}})
            elif isinstance(message, ApprovalResponse):
                session.resolve_approval(message.call_id, message.approved)
    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception:
        logger.exception("Unhandled error in websocket loop")
        await websocket.send_json({"type": "error", "payload": {"message": "Internal server error."}})
