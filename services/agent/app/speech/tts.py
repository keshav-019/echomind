from __future__ import annotations

import asyncio
import io
import sys
import wave
from pathlib import Path

from piper import PiperVoice

from ..tools._process import run_argv


class VoiceDownloadError(RuntimeError):
    pass


class TextToSpeech:
    """Lazily-loaded local text-to-speech via Piper, downloading the voice on first use."""

    def __init__(self, voice_name: str, voices_dir: Path) -> None:
        self._voice_name = voice_name
        self._voices_dir = voices_dir
        self._voice: PiperVoice | None = None

    async def _ensure_voice_downloaded(self) -> None:
        model_path = self._voices_dir / f"{self._voice_name}.onnx"
        if model_path.exists():
            return

        self._voices_dir.mkdir(parents=True, exist_ok=True)
        # Must be absolute: piper.download_voices resolves --download-dir
        # relative to the subprocess's cwd, which we also set to this same
        # directory -- a relative path here resolves twice and nests
        # data/voices/data/voices/... instead of landing in data/voices/.
        resolved_dir = self._voices_dir.resolve()
        result = await run_argv(
            sys.executable,
            ["-m", "piper.download_voices", "--download-dir", str(resolved_dir), self._voice_name],
            resolved_dir,
            timeout_seconds=300,
        )
        if not result.success or not model_path.exists():
            raise VoiceDownloadError(f"Could not download voice {self._voice_name!r}: {result.output}")

    def _load_voice(self) -> PiperVoice:
        if self._voice is None:
            model_path = self._voices_dir / f"{self._voice_name}.onnx"
            self._voice = PiperVoice.load(str(model_path))
        return self._voice

    def _synthesize_sync(self, text: str) -> bytes:
        voice = self._load_voice()
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)
        return buffer.getvalue()

    async def synthesize(self, text: str) -> bytes:
        await self._ensure_voice_downloaded()
        return await asyncio.to_thread(self._synthesize_sync, text)


_tts_instance: TextToSpeech | None = None


def get_text_to_speech() -> TextToSpeech:
    global _tts_instance
    if _tts_instance is None:
        from ..config import get_settings

        settings = get_settings()
        _tts_instance = TextToSpeech(settings.piper_voice, settings.voices_dir)
    return _tts_instance
