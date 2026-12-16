"""Levanta la API de verdad, la llama y la apaga."""
import json, subprocess, sys, time, urllib.request

p = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8077"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(40):
        try:
            urllib.request.urlopen("http://127.0.0.1:8077/health", timeout=1); break
        except Exception:
            time.sleep(0.5)
    print("GET /health ->", json.loads(urllib.request.urlopen("http://127.0.0.1:8077/health").read()))
    print("GET /model-info ->", json.loads(urllib.request.urlopen("http://127.0.0.1:8077/model-info").read()))
    for cuerpo in ({"PageValues": 0}, {"PageValues": 80, "ProductRelated": 60, "ExitRates": 0.01}):
        req = urllib.request.Request("http://127.0.0.1:8077/predict", data=json.dumps(cuerpo).encode(),
                                     headers={"Content-Type": "application/json"})
        print("POST /predict", cuerpo, "->", json.loads(urllib.request.urlopen(req).read()))
finally:
    p.terminate(); p.wait(timeout=10)
    print("servidor apagado")
