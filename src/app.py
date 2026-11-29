from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from captura import milimetros_por_pixel
from caracteristicas import extraer_caracteristicas
from clasificador import clasificar_por_reglas, vector_caracteristicas
from reportes import crear_reporte, dibujar_resultados
from segmentacion import segmentar_muestra


st.set_page_config(page_title="Clasificador de cafe", layout="wide")
st.title("Clasificador de calidad de cafe")

archivo = st.file_uploader("Suba una fotografia de cafe oro", type=["jpg", "jpeg", "png", "bmp"])
if archivo:
    datos = np.frombuffer(archivo.read(), np.uint8)
    bgr = cv2.imdecode(datos, cv2.IMREAD_COLOR)
    mm_por_pixel = milimetros_por_pixel(bgr)
    gris, binaria, marcadores, mascaras, contornos = segmentar_muestra(bgr)

    filas = []
    clases = []
    for numero, mascara in enumerate(mascaras, start=1):
        caracteristicas = extraer_caracteristicas(bgr, mascara, mm_por_pixel)
        if not caracteristicas:
            continue
        clase = clasificar_por_reglas(caracteristicas)
        clases.append(clase)
        filas.append({"grano": numero, "categoria": clase, **caracteristicas})

    resultado = dibujar_resultados(bgr, contornos, clases)
    resumen = Counter(filas_col["categoria"] for filas_col in filas)

    col1, col2 = st.columns(2)
    col1.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Imagen original")
    col2.image(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB), caption="Granos clasificados")

    st.subheader("Resumen")
    if filas:
        tabla = pd.DataFrame(filas)
        total = len(tabla)
        resumen_df = pd.DataFrame([
            {
                "Categoria": categoria,
                "Cantidad": tabla["categoria"].eq(categoria).sum(),
                "Porcentaje": round(100 * tabla["categoria"].eq(categoria).sum() / total, 2),
            }
            for categoria in ["bueno", "negro", "brocado", "quebrado", "manchado"]
        ])
        st.dataframe(resumen_df, use_container_width=True)
        st.dataframe(tabla, use_container_width=True)

        salidas = Path("salidas")
        salidas.mkdir(parents=True, exist_ok=True)
        excel = crear_reporte(salidas / "reporte_muestra.xlsx", resumen, filas)
        with open(excel, "rb") as archivo_excel:
            st.download_button(
                "Descargar reporte Excel",
                archivo_excel,
                file_name="reporte_muestra.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
    else:
        st.warning("No se encontraron granos suficientes.")
