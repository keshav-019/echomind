from app.speech.stt import SpeechToText
from app.speech.tts import get_text_to_speech


async def test_transcribe_recognizes_tts_generated_speech(tmp_path):
    # No human microphone available here: use our own TTS output as a
    # reliable, real audio source for the STT test -- the same round trip
    # confirmed manually before writing this (Piper -> faster-whisper).
    tts = get_text_to_speech()
    audio_bytes = await tts.synthesize("The quick brown fox jumps over the lazy dog.")

    audio_path = tmp_path / "sample.wav"
    audio_path.write_bytes(audio_bytes)

    stt = SpeechToText("base")
    result = await stt.transcribe(audio_path)

    assert result.success
    lowered = result.output.lower()
    assert "quick" in lowered
    assert "fox" in lowered
    assert result.data["language"] == "en"


async def test_transcribe_missing_file_fails_cleanly(tmp_path):
    stt = SpeechToText("base")

    result = await stt.transcribe(tmp_path / "does-not-exist.wav")

    assert not result.success
