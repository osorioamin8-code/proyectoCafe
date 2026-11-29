import cv2
import numpy as np


def extraer_caracteristicas(bgr, mascara, mm_por_pixel=1.0):
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    contorno = max(contornos, key=cv2.contourArea)
    area_pixeles = cv2.contourArea(contorno)
    perimetro = cv2.arcLength(contorno, True)
    x, y, ancho, alto = cv2.boundingRect(contorno)
    area_convexa = cv2.contourArea(cv2.convexHull(contorno))
    circularidad = (4 * np.pi * area_pixeles / (perimetro ** 2)) if perimetro else 0.0
    solidez = area_pixeles / area_convexa if area_convexa else 0.0

    eje_mayor = eje_menor = 0.0
    if len(contorno) >= 5:
        (_, _), (menor, mayor), _ = cv2.fitEllipse(contorno)
        eje_mayor = mayor * mm_por_pixel
        eje_menor = menor * mm_por_pixel

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pixeles = hsv[mascara > 0]
    if len(pixeles) == 0:
        return None
    medias = np.mean(pixeles, axis=0)
    desviaciones = np.std(pixeles, axis=0)

    recorte = mascara[y:y + alto, x:x + ancho]
    gris_local = cv2.cvtColor(bgr[y:y + alto, x:x + ancho], cv2.COLOR_BGR2GRAY)
    _, oscuros = cv2.threshold(gris_local, 80, 255, cv2.THRESH_BINARY_INV)
    oscuros = cv2.bitwise_and(oscuros, recorte)
    agujeros, _ = cv2.findContours(oscuros, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    agujeros_pequenos = sum(
        1 for c in agujeros
        if 3 <= cv2.contourArea(c) <= 0.03 * area_pixeles
    )

    return {
        "area_mm2": area_pixeles * mm_por_pixel ** 2,
        "circularidad": circularidad,
        "solidez": solidez,
        "eje_mayor_mm": eje_mayor,
        "eje_menor_mm": eje_menor,
        "h_mean": float(medias[0]),
        "s_mean": float(medias[1]),
        "v_mean": float(medias[2]),
        "h_std": float(desviaciones[0]),
        "s_std": float(desviaciones[1]),
        "v_std": float(desviaciones[2]),
        "agujeros_oscuros": int(agujeros_pequenos),
    }
