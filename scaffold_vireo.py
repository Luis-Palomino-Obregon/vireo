"""Vireo · Fase 1 · Crea la API del modelo de Halda, tests, Dockerfile y CI."""
from __future__ import annotations

import pathlib
import shutil

BASE = pathlib.Path(__file__).resolve().parent
HALDA = pathlib.Path(r"C:\Users\clem\Proyectos\halda")

(BASE / "datos").mkdir(exist_ok=True)
(BASE / "modelo").mkdir(exist_ok=True)
(BASE / "app").mkdir(exist_ok=True)
(BASE / "tests").mkdir(exist_ok=True)
(BASE / ".github" / "workflows").mkdir(parents=True, exist_ok=True)

# copiar el dataset usado por Halda (1 MB)
src = next((HALDA / "datos").glob("*.csv"))
dst = BASE / "datos" / src.name
if not dst.exists():
    shutil.copy(src, dst)
print("dataset:", dst.name, dst.stat().st_size, "bytes")

# 1 · entrenar y guardar el modelo
(BASE / "entrenar_modelo.py").write_text('''"""Entrena el modelo de Halda y lo guarda en modelo/modelo.joblib."""
import json
import pathlib

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = pathlib.Path(__file__).resolve().parent
df = pd.read_csv(next((BASE / "datos").glob("*.csv")))
df["Revenue"] = df["Revenue"].astype(str).str.upper().eq("TRUE").astype(int)
df["Weekend"] = df["Weekend"].astype(str).str.upper().eq("TRUE").astype(int)
df = pd.get_dummies(df, columns=["Month", "VisitorType"], drop_first=True)

y = df["Revenue"].values
X = df.drop(columns=["Revenue"])

modelo = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42)
modelo.fit(X, y)

(BASE / "modelo").mkdir(exist_ok=True)
joblib.dump({"modelo": modelo, "columnas": list(X.columns)}, BASE / "modelo" / "modelo.joblib")
(BASE / "modelo" / "metadata.json").write_text(json.dumps(
    {"n": int(len(df)), "columnas": len(X.columns), "positivos": int(y.sum())}, indent=2))
print("modelo guardado ·", len(df), "filas ·", X.shape[1], "columnas")
''', encoding="utf-8")

# 2 · la API
(BASE / "app" / "__init__.py").write_text("", encoding="utf-8")
(BASE / "app" / "main.py").write_text('''"""Vireo · API del modelo de compra en sesion (Halda)."""
import json
import pathlib

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

BASE = pathlib.Path(__file__).resolve().parent.parent
PAQUETE = joblib.load(BASE / "modelo" / "modelo.joblib")
MODELO = PAQUETE["modelo"]
COLUMNAS = PAQUETE["columnas"]

app = FastAPI(title="Vireo", description="Probabilidad de compra en una sesion de e-commerce")


class Sesion(BaseModel):
    Administrative: int = 0
    Administrative_Duration: float = 0.0
    Informational: int = 0
    Informational_Duration: float = 0.0
    ProductRelated: int = 0
    ProductRelated_Duration: float = 0.0
    BounceRates: float = 0.0
    ExitRates: float = 0.0
    PageValues: float = 0.0
    SpecialDay: float = 0.0
    Month: str = "Nov"
    OperatingSystems: int = 2
    Browser: int = 2
    Region: int = 1
    TrafficType: int = 2
    VisitorType: str = "Returning_Visitor"
    Weekend: bool = False


def _a_tabla(s: Sesion) -> pd.DataFrame:
    fila = s.model_dump()
    fila["Weekend"] = int(fila["Weekend"])
    df = pd.DataFrame([fila])
    df = pd.get_dummies(df, columns=["Month", "VisitorType"])
    for c in COLUMNAS:
        if c not in df.columns:
            df[c] = 0
    return df[COLUMNAS]


@app.get("/health")
def health():
    return {"status": "ok", "modelo": "halda-boosting", "columnas": len(COLUMNAS)}


@app.get("/model-info")
def model_info():
    return json.loads((BASE / "modelo" / "metadata.json").read_text(encoding="utf-8"))


@app.post("/predict")
def predict(s: Sesion):
    proba = float(MODELO.predict_proba(_a_tabla(s))[0][1])
    return {"probabilidad": round(proba, 4), "compra": proba >= 0.5}
''', encoding="utf-8")

# 3 · requirements
(BASE / "requirements.txt").write_text(
    "fastapi==0.115.6\nuvicorn==0.34.0\nscikit-learn==1.10.0\npandas==3.1.2\n"
    "numpy==2.4.0\njoblib==1.4.2\npydantic==2.10.6\nhttpx==0.28.1\npytest==8.3.4\n", encoding="utf-8")

# 4 · tests
(BASE / "tests" / "test_api.py").write_text('''from fastapi.testclient import TestClient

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
''', encoding="utf-8")

# 5 · Dockerfile
(BASE / "Dockerfile").write_text('''FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY modelo ./modelo

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
''', encoding="utf-8")

# 6 · CI
(BASE / ".github" / "workflows" / "ci.yml").write_text('''name: ci

on: [push, pull_request]

jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -r requirements.txt
      - run: pytest -q

  docker:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: docker build -t vireo:ci .
      - run: docker run -d --name api -p 8000:8000 vireo:ci
      - run: sleep 5 && curl -fsS http://localhost:8000/health
''', encoding="utf-8")

print("Vireo creado: app/main.py · entrenar_modelo.py · tests · Dockerfile · CI")
