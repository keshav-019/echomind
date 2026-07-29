import io
import wave

from app.speech.tts import get_text_to_speech


async def test_synthesize_returns_valid_nonempty_wav():
    tts = get_text_to_speech()

    audio_bytes = await tts.synthesize("Testing EchoMind text to speech.")

    assert len(audio_bytes) > 0

    with wave.open(io.BytesIO(audio_bytes), "rb") as wav_file:
        assert wav_file.getnframes() > 0
        assert wav_file.getframerate() > 0
