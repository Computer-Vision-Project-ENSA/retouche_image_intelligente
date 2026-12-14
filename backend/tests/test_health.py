
from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_health_check():
    response = client.get("/api/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "service": "image-retouching-api"
    }



def test_health_response_is_not_cached():
    response = client.get("/api/health")

    assert "no-store" in response.headers.get(
        "cache-control", ""
    ).lower()