import io
import wave

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_speak_endpoint_returns_wav_audio():
    response = client.post("/speak", json={"text": "Endpoint test for speech synthesis."})

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/wav"

    with wave.open(io.BytesIO(response.content), "rb") as wav_file:
        assert wav_file.getnframes() > 0


def test_speak_endpoint_rejects_empty_text():
    response = client.post("/speak", json={"text": "   "})
    assert response.status_code == 400


def test_transcribe_endpoint_round_trip_with_speak_output():
    speak_response = client.post("/speak", json={"text": "Round trip endpoint test."})
    assert speak_response.status_code == 200

    files = {"file": ("sample.wav", speak_response.content, "audio/wav")}
    transcribe_response = client.post("/transcribe", files=files)

    assert transcribe_response.status_code == 200
    body = transcribe_response.json()
    assert body["text"]
