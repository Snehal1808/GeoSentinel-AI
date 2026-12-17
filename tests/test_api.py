from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health_and_checkpoint_metadata():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_available"] is True
    model = client.get("/api/v1/model")
    assert model.status_code == 200
    assert model.json()["config"]["in_channels"] == 2
    assert model.json()["config"]["base_channels"] == 16
    assert model.json()["epoch"] == 21


def test_analyze_rejects_non_geotiff():
    response = client.post("/api/v1/analyze",
        files={"file": ("not-a-raster.txt", b"abc", "text/plain")})
    assert response.status_code == 415
