from pathlib import Path

import cv2
import pandas as pd


def crear_reporte(ruta_excel, resumen_muestra, granos):
    ruta_excel = Path(ruta_excel)
    ruta_excel.parent.mkdir(parents=True, exist_ok=True)
    tabla_granos = pd.DataFrame(granos)
    tabla_resumen = pd.DataFrame(
        [{"categoria": categoria, "cantidad": cantidad} for categoria, cantidad in resumen_muestra.items()]
    )
    with pd.ExcelWriter(ruta_excel, engine="openpyxl") as escritor:
        tabla_granos.to_excel(escritor, sheet_name="Granos", index=False)
        tabla_resumen.to_excel(escritor, sheet_name="Resumen", index=False)
    return ruta_excel


def dibujar_resultados(bgr, contornos, clases):
    salida = bgr.copy()
    for numero, (contorno, clase) in enumerate(zip(contornos, clases), start=1):
        x, y, ancho, alto = cv2.boundingRect(contorno)
        cv2.drawContours(salida, [contorno], -1, (0, 255, 0), 2)
        cv2.putText(
            salida, f"{numero}: {clase}",
            (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2
        )
    return salida
