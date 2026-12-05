import cv2
import numpy as np

from src.captura import analizar_referencia, milimetros_por_pixel
from src.caracteristicas import extraer_caracteristicas
from src.clasificador import clasificar_por_reglas
from src.segmentacion import segmentar_muestra


def crear_muestra_sintetica():
    imagen = np.full((240, 360, 3), 225, np.uint8)
    for centro in ((100, 120), (180, 120), (260, 120)):
        cv2.ellipse(imagen, centro, (38, 28), 0, 0, 360, (45, 150, 170), -1)
    return imagen


def crear_muestra_sobre_fondo_oscuro():
    imagen = np.full((320, 440, 3), 20, np.uint8)
    for centro in ((100, 100), (200, 100), (300, 100), (100, 220), (200, 220), (300, 220)):
        # Color verde-amarillento típico de café oro sano en BGR
        cv2.ellipse(imagen, centro, (32, 20), 0, 0, 360, (65, 155, 130), -1)
    return imagen


def test_separacion_y_caracteristicas():
    imagen = crear_muestra_sintetica()
    _, _, _, mascaras, _ = segmentar_muestra(imagen)
    assert len(mascaras) >= 1
    datos = extraer_caracteristicas(imagen, mascaras[0])
    assert datos is not None
    assert datos["circularidad"] > 0
    assert "glcm_contraste" in datos


def test_exclusion_cuadrado_referencia():
    imagen = crear_muestra_sobre_fondo_oscuro()
    # Dibujar cuadro blanco de calibración de 60 x 60 px en la esquina inferior derecha
    cv2.rectangle(imagen, (360, 240), (420, 300), (240, 240, 240), -1)

    mm_px, contorno_ref = analizar_referencia(imagen)
    assert mm_px is not None
    assert contorno_ref is not None

    _, _, _, mascaras, _ = segmentar_muestra(imagen, contorno_referencia=contorno_ref)
    # Deben detectarse exactamente los 6 granos y NO el cuadrado de referencia
    assert len(mascaras) == 6


def test_granos_verdes_sobre_fondo_oscuro_clasifican_bueno():
    imagen = crear_muestra_sobre_fondo_oscuro()
    _, binaria, _, mascaras, _ = segmentar_muestra(imagen)

    assert np.mean(binaria > 0) < 0.25
    assert len(mascaras) == 6
    assert milimetros_por_pixel(imagen) is None
    for mascara in mascaras:
        datos = extraer_caracteristicas(imagen, mascara)
        assert datos["v_mean"] > 75
        assert clasificar_por_reglas(datos) == "bueno"


def test_grano_negro_y_brocado():
    # Grano negro
    img_negro = np.full((120, 160, 3), 10, np.uint8)
    cv2.ellipse(img_negro, (80, 60), (30, 18), 0, 0, 360, (45, 45, 45), -1)
    _, _, _, mascaras_n, _ = segmentar_muestra(img_negro)
    assert len(mascaras_n) == 1
    datos_n = extraer_caracteristicas(img_negro, mascaras_n[0])
    assert clasificar_por_reglas(datos_n) == "negro"

    # Grano brocado (grano verde con perforación circular oscura)
    img_broca = np.full((140, 180, 3), 15, np.uint8)
    cv2.ellipse(img_broca, (90, 70), (42, 26), 0, 0, 360, (65, 155, 130), -1)
    cv2.circle(img_broca, (88, 68), 4, (15, 15, 15), -1)
    _, _, _, mascaras_b, _ = segmentar_muestra(img_broca)
    assert len(mascaras_b) == 1
    datos_b = extraer_caracteristicas(img_broca, mascaras_b[0])
    assert datos_b["agujeros_oscuros"] >= 1
    assert clasificar_por_reglas(datos_b) == "brocado"
