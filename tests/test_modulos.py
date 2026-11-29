import cv2
import numpy as np

from src.segmentacion import segmentar_muestra
from src.caracteristicas import extraer_caracteristicas
from src.clasificador import clasificar_por_reglas


def crear_muestra_sintetica():
    imagen = np.full((240, 360, 3), 225, np.uint8)
    for centro in ((100, 120), (180, 120), (260, 120)):
        cv2.ellipse(imagen, centro, (38, 28), 0, 0, 360, (45, 150, 170), -1)
    return imagen


def test_separacion_y_caracteristicas():
    imagen = crear_muestra_sintetica()
    _, _, _, mascaras, contornos = segmentar_muestra(imagen)
    assert len(mascaras) >= 1
    datos = extraer_caracteristicas(imagen, mascaras[0])
    assert datos is not None
    assert datos["circularidad"] > 0


def test_regla_negro():
    datos = {
        "v_mean": 50,
        "h_mean": 100,
        "s_mean": 100,
        "area_mm2": 100,
        "solidez": 0.95,
        "circularidad": 0.8,
        "agujeros_oscuros": 0,
    }
    assert clasificar_por_reglas(datos) == "negro"
