from pathlib import Path

import cv2
import numpy as np


def detectar_referencia(bgr):
    """Detecta un cuadrado cercano a 2 x 2 cm y devuelve su lado en pixeles."""
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(gris, 50, 150)
    contornos, _ = cv2.findContours(bordes, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    mejores = []
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        perimetro = cv2.arcLength(contorno, True)
        vertices = cv2.approxPolyDP(contorno, 0.04 * perimetro, True)
        if len(vertices) != 4 or not cv2.isContourConvex(vertices):
            continue
        x, y, ancho, alto = cv2.boundingRect(vertices)
        relacion = max(ancho, alto) / max(min(ancho, alto), 1)
        if area > 500 and 0.8 <= relacion <= 1.25:
            mejores.append((area, vertices))

    if not mejores:
        return None

    _, cuadrado = max(mejores, key=lambda item: item[0])
    lados = []
    puntos = cuadrado.reshape(4, 2).astype(np.float32)
    for i in range(4):
        lados.append(float(np.linalg.norm(puntos[i] - puntos[(i + 1) % 4])))
    return int(round(float(np.mean(lados))))


def milimetros_por_pixel(bgr):
    """Devuelve mm/pixel usando la referencia de 20 mm. Si no existe, usa 1."""
    lado_pixeles = detectar_referencia(bgr)
    if lado_pixeles is None:
        return 1.0
    return 20.0 / lado_pixeles


def leer_imagen(ruta):
    imagen = cv2.imread(str(Path(ruta)))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta}")
    return imagen
