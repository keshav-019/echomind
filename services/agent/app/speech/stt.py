from __future__ import annotations

import asyncio
from pathlib import Path

from faster_whisper import WhisperModel

from ..result import ToolResult


class SpeechToText:
    """Lazily-loaded local speech-to-text via faster-whisper."""

    def __init__(self, model_size: str) -> None:
        self._model_size = model_size
        self._model: WhisperModel | None = None

    def _load_model(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(self._model_size, device="cpu", compute_type="int8")
        return self._model

    def _transcribe_sync(self, audio_path: Path) -> ToolResult:
        model = self._load_model()
        segments, info = model.transcribe(str(audio_path))
        text = "".join(segment.text for segment in segments).strip()

        if not text:
            return ToolResult(success=False, output="Could not transcribe any speech from the audio.")

        return ToolResult(
            success=True,
            output=text,
            data={"language": info.language, "language_probability": info.language_probability},
        )

    async def transcribe(self, audio_path: Path) -> ToolResult:
        try:
            return await asyncio.to_thread(self._transcribe_sync, audio_path)
        except Exception as exc:
            return ToolResult(success=False, output=f"Transcription failed: {exc}")


_stt_instance: SpeechToText | None = None


def get_speech_to_text() -> SpeechToText:
    global _stt_instance
    if _stt_instance is None:
        from ..config import get_settings

        _stt_instance = SpeechToText(get_settings().whisper_model_size)
    return _stt_instance
