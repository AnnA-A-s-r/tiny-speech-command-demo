from io import BytesIO

from scripts.serve_keyword_api import create_app


class FakePredictor:
    def predict(self, audio_path):
        return {
            "predicted_label": "yes",
            "confidence": 0.9,
            "top_k": [
                {"label": "yes", "probability": 0.9},
                {"label": "no", "probability": 0.1},
            ],
        }


def test_health_endpoint():
    app = create_app(predictor=FakePredictor())
    client = app.test_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "ok"}


def test_predict_endpoint_accepts_wav_upload():
    app = create_app(predictor=FakePredictor())
    client = app.test_client()

    response = client.post(
        "/predict",
        data={"file": (BytesIO(b"fake wav bytes"), "sample.wav")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    data = response.get_json()
    assert data["predicted_label"] == "yes"
    assert data["confidence"] == 0.9
    assert data["top_k"][0] == {"label": "yes", "probability": 0.9}


def test_predict_endpoint_rejects_missing_file():
    app = create_app(predictor=FakePredictor())
    client = app.test_client()

    response = client.post("/predict", data={}, content_type="multipart/form-data")

    assert response.status_code == 400
    assert "missing multipart field" in response.get_json()["error"]


def test_predict_endpoint_rejects_non_wav_upload():
    app = create_app(predictor=FakePredictor())
    client = app.test_client()

    response = client.post(
        "/predict",
        data={"file": (BytesIO(b"not wav"), "sample.txt")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 400
    assert response.get_json()["error"] == "only .wav files are supported"
