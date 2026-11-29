"""Herramienta auxiliar: recorta contornos de una foto en carpetas manuales."""
import argparse
from pathlib import Path

import cv2

from segmentacion import segmentar_muestra


def exportar_recortes(imagen_ruta, salida):
    imagen = cv2.imread(str(imagen_ruta))
    if imagen is None:
        raise FileNotFoundError(imagen_ruta)
    _, _, _, mascaras, _ = segmentar_muestra(imagen)
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    for numero, mascara in enumerate(mascaras, start=1):
        x, y, ancho, alto = cv2.boundingRect(mascara)
        recorte = imagen[y:y + alto, x:x + ancho]
        cv2.imwrite(str(salida / f"grano_{numero:03d}.png"), recorte)
    print(f"{len(mascaras)} recortes guardados en {salida}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("imagen")
    parser.add_argument("--salida", default="datos/etiquetas/sin_clasificar")
    args = parser.parse_args()
    exportar_recortes(args.imagen, args.salida)


if __name__ == "__main__":
    main()
