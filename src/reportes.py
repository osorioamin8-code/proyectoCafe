from pathlib import Path

import cv2
import pandas as pd


COLORES_BGR = {
    "bueno": (40, 180, 40),       # Verde
    "negro": (30, 30, 30),        # Negro/gris oscuro
    "brocado": (0, 140, 255),     # Naranja
    "quebrado": (220, 60, 180),   # Magenta
    "manchado": (0, 30, 230),     # Rojo
}


def crear_reportes(ruta_base_sin_ext, resumen_df, granos_df):
    """Genera tanto el reporte CSV (núcleo) como el Excel (nivel avanzado)."""
    base = Path(ruta_base_sin_ext)
    base.parent.mkdir(parents=True, exist_ok=True)

    ruta_csv = base.with_suffix(".csv")
    ruta_excel = base.with_suffix(".xlsx")

    granos_df.to_csv(ruta_csv, index=False, encoding="utf-8-sig")
    with pd.ExcelWriter(ruta_excel, engine="openpyxl") as escritor:
        resumen_df.to_excel(escritor, sheet_name="Resumen", index=False)
        granos_df.to_excel(escritor, sheet_name="Granos", index=False)

    return ruta_csv, ruta_excel


def crear_reporte(ruta_excel, resumen_muestra, granos):
    """Compatibilidad directa para generar el archivo Excel."""
    ruta_excel = Path(ruta_excel)
    tabla_granos = pd.DataFrame(granos)
    tabla_resumen = pd.DataFrame(
        [{"categoria": categoria, "cantidad": cantidad} for categoria, cantidad in resumen_muestra.items()]
    )
    _, ruta_out = crear_reportes(ruta_excel.with_suffix(""), tabla_resumen, tabla_granos)
    return ruta_out


def dibujar_resultados(bgr, contornos, clases, contorno_referencia=None):
    """Dibuja cada grano numerado, codificado por color según defecto, y el cuadro de referencia."""
    salida = bgr.copy()
    grosor = max(2, int(round(min(bgr.shape[:2]) / 400)))
    escala_texto = max(0.5, min(bgr.shape[:2]) / 1200.0)

    if contorno_referencia is not None:
        cv2.drawContours(salida, [contorno_referencia], -1, (255, 200, 0), grosor + 1)
        rx, ry, _, _ = cv2.boundingRect(contorno_referencia)
        cv2.putText(
            salida,
            "Ref 20x20mm",
            (rx, max(ry - 8, 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            escala_texto,
            (255, 200, 0),
            grosor,
        )

    for numero, (contorno, clase) in enumerate(zip(contornos, clases), start=1):
        color = COLORES_BGR.get(clase, (0, 255, 0))
        x, y, _, _ = cv2.boundingRect(contorno)
        cv2.drawContours(salida, [contorno], -1, color, grosor)
        cv2.putText(
            salida,
            f"{numero}:{clase[:3].upper()}",
            (x, max(y - 6, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            escala_texto,
            color,
            grosor,
        )

    return salida
