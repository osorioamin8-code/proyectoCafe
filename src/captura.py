from pathlib import Path

import cv2
import numpy as np


def analizar_referencia(bgr):
    """
    Detecta el cuadrado impreso de referencia (2 x 2 cm = 20 mm).
    Devuelve (mm_por_pixel, contorno_cuadrado) o (None, None) si no se encuentra.
    """
    alto_img, ancho_img = bgr.shape[:2]
    area_img = float(alto_img * ancho_img)

    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(gris, (5, 5), 0)

    # Combinamos bordes Canny y umbral adaptativo para soportar distintas luces
    bordes = cv2.Canny(suavizada, 40, 140)
    bordes = cv2.dilate(bordes, np.ones((3, 3), np.uint8), iterations=1)
    contornos, _ = cv2.findContours(bordes, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidatos = []
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        # El cuadro de referencia debe ocupar entre 0.25% y 20% de la imagen
        if area < max(400.0, 0.0025 * area_img) or area > 0.20 * area_img:
            continue

        perimetro = cv2.arcLength(contorno, True)
        if perimetro <= 0:
            continue

        vertices = cv2.approxPolyDP(contorno, 0.04 * perimetro, True)
        if len(vertices) != 4 or not cv2.isContourConvex(vertices):
            continue

        area_convexa = cv2.contourArea(cv2.convexHull(contorno))
        solidez = area / area_convexa if area_convexa > 0 else 0.0
        if solidez < 0.90:
            continue

        _, _, ancho, alto = cv2.boundingRect(vertices)
        relacion = max(ancho, alto) / max(min(ancho, alto), 1)
        if 0.85 <= relacion <= 1.18:
            candidatos.append((area, vertices))

    if not candidatos:
        return None, None

    _, cuadrado = max(candidatos, key=lambda item: item[0])
    puntos = cuadrado.reshape(4, 2).astype(np.float32)
    lados = [
        float(np.linalg.norm(puntos[i] - puntos[(i + 1) % 4]))
        for i in range(4)
    ]
    lado_px = float(np.mean(lados))
    if lado_px <= 0:
        return None, None

    return 20.0 / lado_px, cuadrado


def detectar_referencia(bgr):
    """Detecta el cuadrado de 2 x 2 cm y devuelve su lado promedio en píxeles."""
    mm_px, _ = analizar_referencia(bgr)
    if mm_px is None:
        return None
    return int(round(20.0 / mm_px))


def milimetros_por_pixel(bgr):
    """Devuelve mm/píxel usando la referencia de 20 mm, o None si no se detecta."""
    mm_px, _ = analizar_referencia(bgr)
    return mm_px


def leer_imagen(ruta):
    imagen = cv2.imread(str(Path(ruta)))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta}")
    return imagen
