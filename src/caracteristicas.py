import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def _calcular_textura_glcm(gris_recorte, mascara_recorte):
    """Calcula propiedades estadísticas de textura (GLCM) sobre el interior del grano."""
    pixeles = gris_recorte[mascara_recorte > 0]
    if len(pixeles) < 16:
        return 0.0, 0.0, 0.0, 0.0

    # Cuantizar a 32 niveles de gris; el fondo fuera de la máscara queda en 0
    cuantizada = np.zeros_like(gris_recorte, dtype=np.uint8)
    cuantizada[mascara_recorte > 0] = np.clip((gris_recorte[mascara_recorte > 0] // 8) + 1, 1, 31)

    glcm = graycomatrix(
        cuantizada,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    # Excluir fila/columna 0 (píxeles de fondo fuera del grano)
    glcm_grano = glcm[1:, 1:, :, :]
    suma = glcm_grano.sum()
    if suma <= 0:
        return 0.0, 0.0, 0.0, 0.0
    glcm_grano = glcm_grano / suma

    contraste = float(np.mean(graycoprops(glcm_grano, "contrast")))
    homogeneidad = float(np.mean(graycoprops(glcm_grano, "homogeneity")))
    energia = float(np.mean(graycoprops(glcm_grano, "energy")))
    correlacion = float(np.mean(graycoprops(glcm_grano, "correlation")))
    return contraste, homogeneidad, energia, correlacion


def extraer_caracteristicas(bgr, mascara, mm_por_pixel=None):
    """
    Extrae geometría, color en HSV, detección morfológica de perforaciones (broca),
    proporción de manchas café/rojizas y textura GLCM de un grano segmentado.
    """
    contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    contorno = max(contornos, key=cv2.contourArea)
    area_pixeles = float(cv2.contourArea(contorno))
    perimetro = float(cv2.arcLength(contorno, True))
    if area_pixeles <= 0 or perimetro <= 0:
        return None

    x, y, ancho, alto = cv2.boundingRect(contorno)
    area_convexa = float(cv2.contourArea(cv2.convexHull(contorno)))
    circularidad = float(4.0 * np.pi * area_pixeles / (perimetro ** 2))
    solidez = float(area_pixeles / area_convexa) if area_convexa > 0 else 0.0

    eje_mayor_px = eje_menor_px = 0.0
    if len(contorno) >= 5:
        (_, _), ejes, _ = cv2.fitEllipse(contorno)
        eje_mayor_px = float(max(ejes))
        eje_menor_px = float(min(ejes))

    # Erosionar ligeramente para evitar contaminación de color con el fondo
    mascara_interior = cv2.erode(
        mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    )
    if not np.any(mascara_interior):
        mascara_interior = mascara

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    pixeles_hsv = hsv[mascara_interior > 0]
    if len(pixeles_hsv) == 0:
        return None

    medias = np.mean(pixeles_hsv, axis=0)
    desviaciones = np.std(pixeles_hsv, axis=0)

    h_vals = pixeles_hsv[:, 0]
    s_vals = pixeles_hsv[:, 1]
    v_vals = pixeles_hsv[:, 2]

    # Fracción de píxeles muy oscuros (grano negro)
    v_bajo_fraccion = float(np.mean(v_vals < 72))

    # Fracción de píxeles con tono café / rojizo / ámbar (grano manchado o vinagre)
    # El café oro sano es verde-amarillento a verde-azulado (H ~ 23 a 65).
    # Las manchas café/rojizas tienen H < 22 o H > 165 con saturación moderada/alta.
    pixeles_manchados = ((h_vals < 22) | (h_vals > 165)) & (s_vals > 45) & (v_vals > 45)
    fraccion_manchada = float(np.mean(pixeles_manchados))

    # Detección de perforaciones por broca mediante Black-Hat morfológico:
    # Aísla puntos oscuros circulares pequeños sin confundirlos con la hendidura central del grano.
    recorte_mask = mascara_interior[y:y + alto, x:x + ancho]
    gris_local = cv2.cvtColor(bgr[y:y + alto, x:x + ancho], cv2.COLOR_BGR2GRAY)

    tam_bh = max(7, int(round(max(eje_menor_px, 12.0) * 0.25)))
    if tam_bh % 2 == 0:
        tam_bh += 1
    kernel_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_bh, tam_bh))
    blackhat = cv2.morphologyEx(gris_local, cv2.MORPH_BLACKHAT, kernel_bh)
    blackhat = cv2.bitwise_and(blackhat, recorte_mask)

    v_mediana = float(np.median(v_vals))
    # Un agujero de broca presenta caída fuerte de brillo respecto al resto del grano
    _, candidatos_agujeros = cv2.threshold(blackhat, 28, 255, cv2.THRESH_BINARY)
    oscuros_absolutos = np.uint8(gris_local < max(45.0, 0.62 * v_mediana)) * 255
    candidatos_agujeros = cv2.bitwise_and(candidatos_agujeros, oscuros_absolutos)
    candidatos_agujeros = cv2.bitwise_and(candidatos_agujeros, recorte_mask)

    agujeros, _ = cv2.findContours(candidatos_agujeros, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    agujeros_pequenos = 0
    for c in agujeros:
        area_ag = cv2.contourArea(c)
        per_ag = cv2.arcLength(c, True)
        if per_ag <= 0:
            continue
        circ_ag = 4.0 * np.pi * area_ag / (per_ag ** 2)
        # Los agujeros de broca son pequeños y redondeados (la hendidura del grano es alargada)
        if 4.0 <= area_ag <= 0.06 * area_pixeles and circ_ag >= 0.45:
            agujeros_pequenos += 1

    contraste, homogeneidad, energia, correlacion = _calcular_textura_glcm(gris_local, recorte_mask)

    return {
        "area_px2": area_pixeles,
        "area_mm2": area_pixeles * (mm_por_pixel ** 2) if mm_por_pixel else None,
        "circularidad": circularidad,
        "solidez": solidez,
        "eje_mayor_px": eje_mayor_px,
        "eje_menor_px": eje_menor_px,
        "eje_mayor_mm": eje_mayor_px * mm_por_pixel if mm_por_pixel else None,
        "eje_menor_mm": eje_menor_px * mm_por_pixel if mm_por_pixel else None,
        "h_mean": float(medias[0]),
        "s_mean": float(medias[1]),
        "v_mean": float(medias[2]),
        "h_std": float(desviaciones[0]),
        "s_std": float(desviaciones[1]),
        "v_std": float(desviaciones[2]),
        "v_bajo_fraccion": v_bajo_fraccion,
        "fraccion_manchada": fraccion_manchada,
        "agujeros_oscuros": int(agujeros_pequenos),
        "glcm_contraste": contraste,
        "glcm_homogeneidad": homogeneidad,
        "glcm_energia": energia,
        "glcm_correlacion": correlacion,
    }
