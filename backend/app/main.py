
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array
from pathlib import Path
import numpy as np
import joblib
import io

app = FastAPI(title="EcoVision AI - Cuatro modelos")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).resolve().parents[1]
RUTA_WEB = BASE.parent / "frontend" / "index.html"
RUTA_MODELOS = BASE / "modelo"

# MODELO 1: CLASIFICADOR CNN
modelo = load_model(RUTA_MODELOS / "ecovision_cnn_inferencia.keras", compile=False)
clases = ["papel", "plastico", "vidrio"]

# MODELO 2: CLUSTERING
modelo_clustering = joblib.load(
    RUTA_MODELOS / "modelo_clustering.pkl"
)

# MODELO 3: REGRESION
modelo_regresion = joblib.load(
    RUTA_MODELOS / "modelo_regresion.pkl"
)

# MODELO 4: DETECCION DE ANOMALIAS
modelo_anomalias = joblib.load(
    RUTA_MODELOS / "modelo_anomalias.pkl"
)


@app.get("/")
def inicio():
    return FileResponse(RUTA_WEB)


@app.get("/api/modelos")
def listar_modelos():
    return {
        "modelos": [
            {"id": 1, "nombre": "Clasificador CNN", "estado": "activo"},
            {"id": 2, "nombre": "Clustering K-Means", "estado": "activo"},
            {"id": 3, "nombre": "Regresion Random Forest", "estado": "activo"},
            {"id": 4, "nombre": "Detector Isolation Forest", "estado": "activo"}
        ]
    }


# MODELO 1: CLASIFICADOR
@app.post("/api/predecir")
async def predecir(archivo: UploadFile = File(...)):
    if not archivo.content_type or not archivo.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Debes subir una imagen.")

    contenido = await archivo.read()

    try:
        imagen = load_img(
            io.BytesIO(contenido),
            target_size=(180, 180)
        )
        imagen = img_to_array(imagen) / 255.0
        imagen = np.expand_dims(imagen, axis=0)

        prediccion = modelo.predict(imagen, verbose=0)[0]
        indice = int(np.argmax(prediccion))

        return {
            "residuo": clases[indice],
            "confianza": round(float(prediccion[indice]) * 100, 2)
        }
    except Exception:
        raise HTTPException(status_code=400, detail="No se pudo procesar la imagen.")


# MODELO 2: CLUSTERING
@app.post("/api/clustering")
def clustering(datos: dict):
    try:
        valores = [
            float(datos["cantidad_kg"]),
            float(datos["humedad"]),
            float(datos["pureza"]),
            float(datos["almacenamiento_dias"])
        ]

        if not all(np.isfinite(valores)):
            raise ValueError()

        if valores[0] < 0 or not 0 <= valores[1] <= 100:
            raise ValueError()
        if not 0 <= valores[2] <= 100 or valores[3] < 0:
            raise ValueError()

        grupo = int(
            modelo_clustering.predict([valores])[0]
        )

        return {
            "grupo": grupo + 1,
            "mensaje": f"El residuo pertenece al grupo {grupo + 1}.",
            "nota": "Grupo identificado por similitud de características."
        }
    except (KeyError, ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Verifica los datos numéricos ingresados."
        )


# MODELO 3: REGRESION
@app.post("/api/regresion")
def regresion(datos: dict):
    try:
        valores = [
            float(datos["dia_semana"]),
            float(datos["mes"]),
            float(datos["tipo_codigo"]),
            float(datos["humedad"]),
            float(datos["pureza"])
        ]

        if not all(np.isfinite(valores)):
            raise ValueError()

        dia, mes, tipo, humedad, pureza = valores

        if not 0 <= dia <= 6 or not 1 <= mes <= 12:
            raise ValueError()
        if tipo not in [0, 1, 2]:
            raise ValueError()
        if not 0 <= humedad <= 100 or not 0 <= pureza <= 100:
            raise ValueError()

        estimacion = float(
            modelo_regresion.predict([valores])[0]
        )

        return {
            "cantidad_estimada_kg": round(max(0, estimacion), 2),
            "unidad": "kg",
            "nota": "Estimación demostrativa basada en datos simulados."
        }
    except (KeyError, ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Verifica los datos ingresados."
        )


# MODELO 4: DETECCION DE ANOMALIAS
@app.post("/api/anomalias")
def detectar_anomalias(datos: dict):
    try:
        valores = [
            float(datos["cantidad_kg"]),
            float(datos["humedad"]),
            float(datos["pureza"]),
            float(datos["almacenamiento_dias"])
        ]

        if not all(np.isfinite(valores)):
            raise ValueError()

        if valores[0] < 0 or not 0 <= valores[1] <= 100:
            raise ValueError()
        if not 0 <= valores[2] <= 100 or valores[3] < 0:
            raise ValueError()

        prediccion = int(
            modelo_anomalias.predict([valores])[0]
        )
        puntuacion = float(
            modelo_anomalias.decision_function([valores])[0]
        )

        return {
            "resultado": (
                "Anomalia detectada"
                if prediccion == -1
                else "Registro normal"
            ),
            "es_anomalia": prediccion == -1,
            "puntuacion": round(puntuacion, 4),
            "nota": "Detección demostrativa basada en datos simulados."
        }
    except (KeyError, ValueError, TypeError):
        raise HTTPException(
            status_code=400,
            detail="Verifica los datos numéricos ingresados."
        )


# ==========================================
# ECOBOT - CHATBOT CON INTELIGENCIA ARTIFICIAL
# ==========================================

import os
from google import genai
from fastapi import HTTPException

cliente_ecobot = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

@app.post("/api/chatbot")
async def chatbot(datos: dict):
    mensaje = str(datos.get("mensaje", "")).strip()

    if not mensaje:
        raise HTTPException(
            status_code=400,
            detail="Escribe un mensaje para EcoBot."
        )

    if len(mensaje) > 2000:
        raise HTTPException(
            status_code=400,
            detail="El mensaje es demasiado largo."
        )

    instrucciones = """
    Eres EcoBot, el asistente virtual de EcoVision AI.
    Tu función es ayudar a los usuarios con:
    - Reciclaje y separación de residuos.
    - Papel, plástico y vidrio.
    - Uso de la plataforma EcoVision AI.
    - Explicación de los modelos CNN, K-Means,
      Random Forest e Isolation Forest.
    - Recomendaciones para gestionar residuos.

    Responde en español, de forma clara, amable y sencilla.
    No inventes resultados de análisis.
    Si preguntan por datos reales, aclara que los modelos
    de clustering, regresión y anomalías usan datos simulados.
    Si la pregunta no está relacionada con el proyecto,
    responde brevemente y vuelve a orientar la conversación
    hacia el reciclaje y EcoVision AI.
    """

    try:
        respuesta = cliente_ecobot.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=instrucciones + "\n\nUsuario: " + mensaje
        )

        return {
            "respuesta": respuesta.text
        }

    except Exception as error:
        print("Error de EcoBot:", str(error))
        raise HTTPException(
            status_code=502,
            detail="EcoBot no pudo responder. Inténtalo nuevamente."
        )

