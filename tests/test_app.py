from fastapi.testclient import TestClient

from main import app

client = TestClient(app)
HEAVY = dict(daily_screen_time_hours=12, weekend_screen_time=14, social_media_hours=5,
             notifications_per_day=140, app_opens_per_day=100, work_study_hours=3,
             gaming_hours=2, sleep_hours=6, age=22, gender="Male")
LIGHT = dict(HEAVY, daily_screen_time_hours=3, weekend_screen_time=4,
             social_media_hours=0.5, work_study_hours=1, gaming_hours=0.3)


def test_health_and_home_page():
    assert client.get("/health").json()["status"] == "ok"
    assert "Who Owns Who?" in client.get("/").text


def test_model_separates_heavy_and_light_users():
    heavy = client.post("/predict", json=HEAVY).json()
    light = client.post("/predict", json=LIGHT).json()
    assert heavy["addicted"] is True
    assert light["addicted"] is False


def test_bad_input_is_rejected():
    assert client.post("/predict", json=dict(HEAVY, age=200)).status_code == 422
