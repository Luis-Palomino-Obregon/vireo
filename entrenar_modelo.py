"""Entrena el modelo de Halda y lo guarda en modelo/modelo.joblib."""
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
