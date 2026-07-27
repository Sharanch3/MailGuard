from unittest.mock import MagicMock, mock_open, patch

from fastapi.testclient import TestClient

from app.app import app


def test_api_predict_mock():
    # Fake model
    fake_model = MagicMock()
    fake_model.predict.return_value = [1]
    fake_model.predict_proba.return_value = [[0.10, 0.90]]

    # Fake vectorizer
    fake_vectorizer = MagicMock()
    fake_vectorizer.transform.return_value = [[0.1, 0.4]]

    # Fake NLP model
    fake_nlp = MagicMock()

    # Mock file operations
    m = mock_open()

    with (
        patch("app.app.load_model_from_mr", return_value=fake_model),
        patch("app.app.load_vectorizer", return_value=fake_vectorizer),
        patch("app.app.load_nlp", return_value=fake_nlp),
        patch("app.app.preprocessor", return_value="mocked"),
        patch("builtins.open", m),
        TestClient(app) as client,
    ):
        response = client.post(
            "/predict",
            json={
                "text": """
                Dear Customer,

                Your account is overdue.
                We have attached invoice #84920 for your recent
                software purchase. If payment is not
                received by tomorrow, a 15% late fee will
                be applied and your account will be
                sent to collections.

                Please open the attached PDF to review your
                charges and process payment immediately.
                """
            },
        )

    assert response.status_code == 200

    assert response.json() == {
        "prediction": "Spam",
        "confidence": 90.0,
        "probabilities": {
            "ham": 0.1,
            "spam": 0.9,
        },
        "cleaned_text": "mocked",
    }
