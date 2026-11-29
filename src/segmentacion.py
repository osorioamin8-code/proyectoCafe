import cv2
import numpy as np


def segmentar_muestra(bgr, tamaño_kernel=5):
    """Aplica gris, suavizado, Otsu, morfologia y watershed."""
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gris = cv2.GaussianBlur(gris, (tamaño_kernel, tamaño_kernel), 0)
    _, binaria = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel, iterations=2)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel, iterations=2)

    dist = cv2.distanceTransform(binaria, cv2.DIST_L2, 5)
    _, semillas = cv2.threshold(dist, 0.55 * dist.max(), 255, cv2.THRESH_BINARY)
    semillas = np.uint8(semillas)
    _, marcadores = cv2.connectedComponents(semillas)

    fondo_seguro = cv2.dilate(binaria, kernel, iterations=3)
    desconocida = cv2.subtract(fondo_seguro, semillas)
    marcadores = marcadores + 1
    marcadores[desconocida == 255] = 0
    marcadores = cv2.watershed(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), marcadores)

    mascaras = []
    contornos = []
    for etiqueta in sorted(set(marcadores.ravel())):
        if etiqueta <= 1:
            continue
        mascara = np.uint8(marcadores == etiqueta) * 255
        encontrados, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if encontrados:
            contorno = max(encontrados, key=cv2.contourArea)
            if cv2.contourArea(contorno) >= 150:
                mascaras.append(mascara)
                contornos.append(contorno)
    return gris, binaria, marcadores, mascaras, contornos
