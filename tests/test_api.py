from fastapi.testclient import TestClient

from app.main import app

cliente = TestClient(app)


def test_health():
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_model_info():
    r = cliente.get("/model-info")
    assert r.status_code == 200
    assert r.json()["n"] > 0


def test_predict_rango():
    r = cliente.post("/predict", json={"PageValues": 0})
    assert r.status_code == 200
    p = r.json()["probabilidad"]
    assert 0.0 <= p <= 1.0


def test_predict_valor_alto_mas_probable():
    bajo = cliente.post("/predict", json={"PageValues": 0}).json()["probabilidad"]
    alto = cliente.post("/predict", json={"PageValues": 80, "ProductRelated": 60,
                                          "ExitRates": 0.01}).json()["probabilidad"]
    assert alto > bajo


def test_rechaza_tipo_invalido():
    r = cliente.post("/predict", json={"Administrative": "no-es-un-numero"})
    assert r.status_code == 422
