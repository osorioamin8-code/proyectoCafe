import cv2
import numpy as np


def binarizar_muestra(bgr, tamano_kernel=5, forzar_fondo_oscuro=None):
    """
    Convierte a escala de grises, suaviza y binariza con Otsu.
    Detecta automáticamente si el fondo es oscuro o claro analizando los bordes.
    """
    k = tamano_kernel if tamano_kernel % 2 == 1 else tamano_kernel + 1
    gris = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    suavizada = cv2.GaussianBlur(gris, (k, k), 0)

    if forzar_fondo_oscuro is None:
        franja = max(1, min(suavizada.shape[:2]) // 20)
        borde = np.concatenate((
            suavizada[:franja, :].ravel(),
            suavizada[-franja:, :].ravel(),
            suavizada[:, :franja].ravel(),
            suavizada[:, -franja:].ravel(),
        ))
        fondo_oscuro = float(np.mean(borde)) < float(np.mean(suavizada))
    else:
        fondo_oscuro = bool(forzar_fondo_oscuro)

    tipo = cv2.THRESH_BINARY if fondo_oscuro else cv2.THRESH_BINARY_INV
    _, binaria = cv2.threshold(suavizada, 0, 255, tipo + cv2.THRESH_OTSU)
    return gris, binaria


def segmentar_muestra(bgr, tamano_kernel=5, contorno_referencia=None):
    """
    Flujo del núcleo obligatorio:
    Gris -> Suavizado -> Otsu -> Exclusión de referencia -> Morfología ->
    Transformada de distancia local -> Watershed -> Máscaras y contornos individuales.
    """
    gris, binaria = binarizar_muestra(bgr, tamano_kernel=tamano_kernel)

    # Si se detectó el cuadro de calibración de 2 x 2 cm, lo eliminamos de la máscara
    if contorno_referencia is not None:
        mascara_ref = np.zeros_like(binaria)
        cv2.drawContours(mascara_ref, [contorno_referencia], -1, 255, -1)
        mascara_ref = cv2.dilate(mascara_ref, np.ones((7, 7), np.uint8), iterations=2)
        binaria[mascara_ref > 0] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel, iterations=2)
    binaria = cv2.morphologyEx(binaria, cv2.MORPH_CLOSE, kernel, iterations=2)

    if not np.any(binaria):
        return gris, binaria, np.zeros_like(gris, dtype=np.int32), [], []

    # Transformada de distancia y semillas locales por componente conectado
    # (evita que un grano grande borre las semillas de los granos quebrados)
    dist = cv2.distanceTransform(binaria, cv2.DIST_L2, 5)
    n_comp, etiquetas_cc, stats, _ = cv2.connectedComponentsWithStats(binaria)

    semillas = np.zeros_like(binaria)
    for cc_id in range(1, n_comp):
        if stats[cc_id, cv2.CC_STAT_AREA] < 80:
            continue
        region = (etiquetas_cc == cc_id)
        max_local = float(dist[region].max())
        if max_local <= 0:
            continue
        umbral_local = max(3.5, 0.55 * max_local)
        semillas[region & (dist >= umbral_local)] = 255

    _, marcadores = cv2.connectedComponents(semillas)
    fondo_seguro = cv2.dilate(binaria, kernel, iterations=3)
    desconocida = cv2.subtract(fondo_seguro, semillas)

    marcadores = marcadores + 1
    marcadores[desconocida == 255] = 0
    marcadores = cv2.watershed(bgr.copy(), marcadores)

    # Extraer contornos candidatos y filtrar ruido con umbral adaptativo al tamaño de grano
    candidatos = []
    for etiqueta in sorted(set(marcadores.ravel())):
        if etiqueta <= 1:
            continue
        mascara = np.uint8(marcadores == etiqueta) * 255
        encontrados, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not encontrados:
            continue
        contorno = max(encontrados, key=cv2.contourArea)
        area = cv2.contourArea(contorno)
        if area >= 80:
            candidatos.append((area, mascara, contorno))

    if not candidatos:
        return gris, binaria, marcadores, [], []

    mediana_area = float(np.median([c[0] for c in candidatos]))
    area_minima = max(80.0, 0.14 * mediana_area)

    mascaras = []
    contornos = []
    for area, mascara, contorno in candidatos:
        if area >= area_minima:
            mascaras.append(mascara)
            contornos.append(contorno)

    return gris, binaria, marcadores, mascaras, contornos
