"""Vireo · API del modelo de compra en sesion (Halda)."""
import json
import pathlib

# joblib.load (pickle) es seguro aqui: el artefacto lo genera nuestro propio
# entrenar_modelo.py y viaja en el mismo repo. No se carga nada de terceros.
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
