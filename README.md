# Vireo

API que sirve el modelo de **Halda** (probabilidad de compra en una sesión de e-commerce).
**FastAPI · Docker · tests · CI** — y todo verificable: los tests y la construcción de la imagen
corren en GitHub Actions en cada push.

## Endpoints

| Método | Ruta | Qué devuelve |
|---|---|---|
| GET | `/health` | `{"status": "ok", "modelo": "halda-boosting", "columnas": 26}` |
| GET | `/model-info` | metadatos del modelo: `n` sesiones, columnas, positivos |
| POST | `/predict` | `{"probabilidad": 0.8803, "compra": true}` |

### Ejemplo

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PageValues": 80, "ProductRelated": 60, "ExitRates": 0.01}'
# {"probabilidad":0.8803,"compra":true}
```

Con `PageValues = 0` devuelve **0,058** (5,8 %). La variable que domina el modelo — igual que en el
informe de Halda — se ve en la salida.

## Estructura

```
app/main.py            FastAPI: /health, /model-info, /predict (pydantic valida la entrada)
entrenar_modelo.py     entrena el modelo de Halda y lo guarda en modelo/modelo.joblib
modelo/                modelo.joblib + metadata.json
tests/test_api.py      5 tests: health, model-info, rango de probabilidad, monotonía, entrada inválida
Dockerfile             python:3.11-slim + uvicorn en 8000
.github/workflows/ci.yml  job tests (pytest) + job docker (build, run, curl /health)
smoke_test.py          levanta el servidor de verdad, lo llama y lo apaga
datos/                 dataset de Halda (UCI 468)
```

## Cómo correrlo

```bash
pip install -r requirements.txt
python entrenar_modelo.py     # genera modelo/modelo.joblib
uvicorn app.main:app --port 8000
pytest -q                     # 5 tests
```

## Docker

```bash
docker build -t vireo .
docker run -p 8000:8000 vireo
```

**Docker Desktop no está instalado en la máquina de desarrollo**, así que la imagen **no se construyó
localmente**: la construye y prueba el job `docker` del CI (build + run + `curl /health`) en cada push.
Esa es la verificación de Docker, y queda registrada en la pestaña Actions.

## Pruebas

| Job | Qué hace | Resultado |
|---|---|---|
| `tests` | `pytest -q` | 5 passed |
| `docker` | `docker build` + `docker run` + `curl /health` | ✓ |

## Nota de seguridad

`modelo.joblib` se carga con `joblib.load` (pickle). Es seguro en este contexto porque **el artefacto
lo genera `entrenar_modelo.py` de este mismo repositorio** y nunca se acepta un archivo de terceros.
Está anotado en `app/main.py`.

## Limitaciones

- El modelo predice **al cierre de la sesión** (así lo declara Halda); no es un scorer en tiempo real.
- Sin autenticación ni límite de tasa: es una demo de portafolio, no un servicio expuesto.
- `modelo.joblib` está versionado para que la imagen arranque sin entrenar.
