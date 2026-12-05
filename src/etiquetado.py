"""
Herramienta auxiliar para recortar granos individuales de una fotografía de muestra
y guardarlos con fondo limpio y prefijo de foto origen (evita fuga de datos en el entrenamiento).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from .captura import analizar_referencia
    from .segmentacion import segmentar_muestra
except ImportError:
    from captura import analizar_referencia
    from segmentacion import segmentar_muestra


def exportar_recortes(imagen_ruta, salida, margen=6):
    ruta_img = Path(imagen_ruta)
    imagen = cv2.imread(str(ruta_img))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir la imagen: {ruta_img}")

    _, contorno_ref = analizar_referencia(imagen)
    _, _, _, mascaras, _ = segmentar_muestra(imagen, contorno_referencia=contorno_ref)

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    alto_img, ancho_img = imagen.shape[:2]

    for numero, mascara in enumerate(mascaras, start=1):
        x, y, ancho, alto = cv2.boundingRect(mascara)
        x0 = max(0, x - margen)
        y0 = max(0, y - margen)
        x1 = min(ancho_img, x + ancho + margen)
        y1 = min(alto_img, y + alto + margen)

        recorte_bgr = imagen[y0:y1, x0:x1].copy()
        recorte_mask = mascara[y0:y1, x0:x1]

        # Fondo uniforme negro (15, 15, 15) fuera de la máscara del grano
        # para que entrenar/re-segmentar recortes nunca incluya fragmentos de granos vecinos
        limpio = np.full_like(recorte_bgr, 15)
        limpio[recorte_mask > 0] = recorte_bgr[recorte_mask > 0]

        nombre_archivo = f"{ruta_img.stem}_grano_{numero:03d}.png"
        cv2.imwrite(str(salida / nombre_archivo), limpio)

    print(f"{len(mascaras)} recortes limpios guardados en {salida}")
    return len(mascaras)


def main():
    parser = argparse.ArgumentParser(description="Recorta granos de una muestra para etiquetado manual")
    parser.add_argument("imagen", help="Ruta de la foto de la muestra")
    parser.add_argument("--salida", default="datos/etiquetas/sin_clasificar")
    args = parser.parse_args()
    exportar_recortes(args.imagen, args.salida)


if __name__ == "__main__":
    main()
