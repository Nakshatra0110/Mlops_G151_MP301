"""Stage 3 service tests: validation rules, real model, no fallback, JSON logging."""
import json

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

import app.main as main
from app.main import app

VALID = {
    "students_registered": 220,
    "attendance_pct": 85.0,
    "menu_rating": 3.8,
    "temp_c": 27.5,
    "cooked_kg": 140.0,
    "plate_size_cm": 27.0,
    "meal": "lunch",
    "hostel": "Boys Hostel 1",
}


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def _json_lines(text):
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


# ---- health and single prediction ---------------------------------------- #
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_valid_uses_real_champion_model(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    value = r.json()["prediction"]
    assert isinstance(value, float)
    assert value != 18.0  # the old constant fallback must be gone
    # different inputs must give different outputs (a constant model would not)
    other = client.post("/predict", json={**VALID, "cooked_kg": 400.0, "students_registered": 600})
    assert other.json()["prediction"] != value


def test_no_fallback_predictor_left():
    assert not hasattr(main, "FallbackPredictor")


def test_meal_and_hostel_are_normalised(client):
    body = {**VALID, "meal": " Lunch ", "hostel": "girls  hostel"}
    assert client.post("/predict", json=body).status_code == 200


# ---- validation ---------------------------------------------------------- #
@pytest.mark.parametrize(
    "change",
    [
        {"temp_c": -999},            # sentinel value from Stage 2
        {"plate_size_cm": 269},      # x10 unit mix-up from Stage 2
        {"plate_size_cm": 2},
        {"attendance_pct": 101},
        {"attendance_pct": -1},
        {"menu_rating": 6},
        {"cooked_kg": 5000},
        {"students_registered": -5},
        {"students_registered": "many"},
        {"meal": "brunch"},
        {"hostel": "Boys Hostel 9"},
        {"foo": 1},                  # unknown field
    ],
)
def test_invalid_inputs_return_422(client, change):
    assert client.post("/predict", json={**VALID, **change}).status_code == 422


def test_missing_field_returns_422(client):
    body = dict(VALID)
    body.pop("cooked_kg")
    assert client.post("/predict", json=body).status_code == 422


# ---- batch --------------------------------------------------------------- #
def test_batch_predictions_match_single(client):
    rows = [VALID, {**VALID, "meal": "dinner", "cooked_kg": 200.0}, {**VALID, "hostel": "Girls Hostel"}]
    batch = client.post("/predict/batch", json={"records": rows})
    assert batch.status_code == 200
    preds = batch.json()["predictions"]
    assert len(preds) == 3
    for row, value in zip(rows, preds):
        assert client.post("/predict", json=row).json()["prediction"] == pytest.approx(value)


def test_batch_limits_and_validation(client):
    assert client.post("/predict/batch", json={"records": []}).status_code == 422
    assert client.post("/predict/batch", json={"records": [VALID] * 101}).status_code == 422
    assert client.post("/predict/batch", json={"records": [VALID] * 100}).status_code == 200
    bad = {"records": [VALID, {**VALID, "temp_c": -999}]}
    assert client.post("/predict/batch", json=bad).status_code == 422


# ---- logging ------------------------------------------------------------- #
def test_one_json_line_per_prediction(client, capsys):
    capsys.readouterr()  # drop startup output
    client.post("/predict", json=VALID)
    client.post("/predict", json=VALID)
    client.post("/predict", json={**VALID, "temp_c": -999})  # rejected: no log line
    client.get("/health")                                     # not a prediction: no log line
    records = _json_lines(capsys.readouterr().out)
    assert len(records) == 2
    for record in records:
        assert record["event"] == "prediction"
        assert isinstance(record["prediction"], float)
        assert {"ts", "level", "model", "latency_ms"} <= set(record)


def test_batch_logs_one_line_per_record(client, capsys):
    capsys.readouterr()
    client.post("/predict/batch", json={"records": [VALID, VALID, VALID]})
    records = _json_lines(capsys.readouterr().out)
    assert len(records) == 3
    assert all(r["event"] == "prediction" and r["batch_size"] == 3 for r in records)


# ---- model unavailable: fail clearly, never fake a prediction ------------ #
def test_missing_model_fails_clearly(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(main, "_MODEL", None)
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.joblib")
    # startup aborts
    with pytest.raises(main.ModelUnavailableError, match="Champion model not found"):
        with TestClient(app):
            pass
    # without a lifespan, endpoints answer 503 and never return a number
    plain = TestClient(app)
    r = plain.post("/predict", json=VALID)
    assert r.status_code == 503
    assert "prediction" not in r.json()
    assert plain.post("/predict/batch", json={"records": [VALID]}).status_code == 503
    h = plain.get("/health")
    assert h.status_code == 503 and h.json() == {"status": "model_unavailable"}
    assert any(r["status"] == "error" for r in _json_lines(capsys.readouterr().out))


def test_model_with_wrong_features_is_rejected(monkeypatch, tmp_path):
    import pandas as pd

    bad = LinearRegression().fit(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), [1.0, 2.0, 3.0])
    path = tmp_path / "bad.joblib"
    joblib.dump(bad, path)
    monkeypatch.setattr(main, "_MODEL", None)
    monkeypatch.setattr(main, "MODEL_PATH", path)
    with pytest.raises(main.ModelUnavailableError, match="trained on"):
        main.get_model()


def test_corrupt_model_file_is_rejected(monkeypatch, tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"not a model")
    monkeypatch.setattr(main, "_MODEL", None)
    monkeypatch.setattr(main, "MODEL_PATH", path)
    with pytest.raises(main.ModelUnavailableError, match="Could not load model"):
        main.get_model()
