from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from .captura import analizar_referencia
    from .caracteristicas import extraer_caracteristicas
    from .clasificador import (
        UMBRALES_DEFECTO,
        clasificar_con_modelo,
        clasificar_por_reglas,
    )
    from .reportes import crear_reportes, dibujar_resultados
    from .segmentacion import segmentar_muestra
except ImportError:
    from captura import analizar_referencia
    from caracteristicas import extraer_caracteristicas
    from clasificador import (
        UMBRALES_DEFECTO,
        clasificar_con_modelo,
        clasificar_por_reglas,
    )
    from reportes import crear_reportes, dibujar_resultados
    from segmentacion import segmentar_muestra


CATEGORIAS = ["bueno", "negro", "brocado", "quebrado", "manchado"]
RUTA_MODELO = Path("modelos/clasificador.joblib")

st.set_page_config(page_title="Clasificador de Calidad de Café", layout="wide")
st.title("Clasificador de Calidad de Café Oro")

# --- Barra lateral: Modo y calibración de parámetros ---
st.sidebar.header("Configuración del Sistema")
modelo_disponible = RUTA_MODELO.exists()

opciones_modo = ["Reglas del Núcleo (Umbrales)"]
if modelo_disponible:
    opciones_modo.extend([
        "Modelo ML (Nivel Avanzado)",
        "Comparar Ambos (Núcleo vs ML)",
    ])
else:
    st.sidebar.info("Entrene el modelo con `python -m src.entrenamiento` para habilitar el modo ML.")

modo = st.sidebar.radio("Método de clasificación", opciones_modo)

st.sidebar.subheader("Parámetros de Reglas (Núcleo)")
area_min_mm2 = st.sidebar.slider("Área mínima grano entero (mm²)", 20.0, 90.0, 50.0, 2.0)
v_bajo_negro = st.sidebar.slider("Fracción oscura mínima (Negro)", 0.40, 0.95, UMBRALES_DEFECTO["v_bajo_negro"], 0.05)
solidez_min = st.sidebar.slider("Solidez mínima (Quebrado)", 0.65, 0.95, UMBRALES_DEFECTO["solidez_minima"], 0.02)
frac_manchada = st.sidebar.slider("Fracción café/rojiza máx. (Manchado)", 0.05, 0.50, UMBRALES_DEFECTO["fraccion_manchada_max"], 0.02)

umbrales_usuario = {
    "area_normal_minima_mm2": area_min_mm2,
    "v_bajo_negro": v_bajo_negro,
    "solidez_minima": solidez_min,
    "fraccion_manchada_max": frac_manchada,
}

# --- Carga de imagen ---
archivo = st.file_uploader("Suba una fotografía de muestra de café oro", type=["jpg", "jpeg", "png", "bmp"])

if archivo:
    datos = np.frombuffer(archivo.read(), np.uint8)
    bgr = cv2.imdecode(datos, cv2.IMREAD_COLOR)

    mm_por_pixel, contorno_ref = analizar_referencia(bgr)
    gris, binaria, marcadores, mascaras, contornos = segmentar_muestra(
        bgr, contorno_referencia=contorno_ref
    )

    if mm_por_pixel is None:
        st.warning(
            "No se detectó el cuadro de referencia de 20 × 20 mm. "
            "Se usará tamaño relativo en píxeles. Incluya el cuadro completo para medidas físicas en mm."
        )
    else:
        st.success(f"Escala calibrada: {mm_por_pixel:.4f} mm/píxel ({round(20.0 / mm_por_pixel)} px = 20 mm)")

    caracteristicas_lista = []
    mascaras_validas = []
    contornos_validos = []

    for mascara, contorno in zip(mascaras, contornos):
        caract = extraer_caracteristicas(bgr, mascara, mm_por_pixel)
        if caract:
            caracteristicas_lista.append(caract)
            mascaras_validas.append(mascara)
            contornos_validos.append(contorno)

    if not caracteristicas_lista:
        st.error("No se detectaron granos de café en la imagen. Verifique el contraste con el fondo.")
    else:
        mediana_area_px = float(np.median([c["area_px2"] for c in caracteristicas_lista]))
        filas = []
        clases_principales = []

        for numero, caract in enumerate(caracteristicas_lista, start=1):
            clase_reglas = clasificar_por_reglas(
                caract,
                area_normal_minima=area_min_mm2,
                area_mediana_px=mediana_area_px,
                umbrales=umbrales_usuario,
            )

            clase_ml = None
            conf_ml = None
            if modelo_disponible:
                clase_ml, conf_ml = clasificar_con_modelo(RUTA_MODELO, caract)

            if modo == "Modelo ML (Nivel Avanzado)" and clase_ml is not None:
                clase_final = clase_ml
            else:
                clase_final = clase_reglas

            clases_principales.append(clase_final)
            fila = {
                "grano": numero,
                "categoria": clase_final,
                "reglas_nucleo": clase_reglas,
            }
            if clase_ml is not None:
                fila["modelo_ml"] = clase_ml
                fila["confianza_ml"] = round(conf_ml, 3) if conf_ml is not None else None
            fila.update(caract)
            filas.append(fila)

        tabla = pd.DataFrame(filas)
        total = len(tabla)

        resumen_filas = []
        for cat in CATEGORIAS:
            cant_principal = int(tabla["categoria"].eq(cat).sum())
            item = {
                "Categoría": cat.capitalize(),
                "Cantidad": cant_principal,
                "Porcentaje (%)": round(100.0 * cant_principal / total, 2),
            }
            if modo == "Comparar Ambos (Núcleo vs ML)" and "modelo_ml" in tabla.columns:
                cant_reglas = int(tabla["reglas_nucleo"].eq(cat).sum())
                cant_ml = int(tabla["modelo_ml"].eq(cat).sum())
                item["Reglas (Núcleo)"] = cant_reglas
                item["Modelo ML"] = cant_ml
            resumen_filas.append(item)

        resumen_df = pd.DataFrame(resumen_filas)
        defectuosos = total - int(tabla["categoria"].eq("bueno").sum())
        pct_defectos = round(100.0 * defectuosos / total, 2)

        # Pestañas organizadas para exposición y análisis técnico
        tab1, tab2, tab3 = st.tabs([
            "1. Resultados y Reportes",
            "2. Flujo del Núcleo e Histogramas",
            "3. Evaluación del Modelo ML",
        ])

        with tab1:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total de granos analizados", total)
            m2.metric("Granos buenos", int(tabla["categoria"].eq("bueno").sum()))
            m3.metric("Porcentaje de defectos", f"{pct_defectos} %")

            resultado_img = dibujar_resultados(bgr, contornos_validos, clases_principales, contorno_ref)
            col1, col2 = st.columns(2)
            col1.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Muestra original", use_container_width=True)
            col2.image(cv2.cvtColor(resultado_img, cv2.COLOR_BGR2RGB), caption="Clasificación por grano", use_container_width=True)

            st.subheader("Resumen de Calidad de la Muestra")
            st.dataframe(resumen_df, use_container_width=True, hide_index=True)

            with st.expander("Ver tabla detallada por grano"):
                st.dataframe(tabla, use_container_width=True, hide_index=True)

            ruta_csv, ruta_excel = crear_reportes(Path("salidas/reporte_muestra"), resumen_df, tabla)
            d1, d2 = st.columns(2)
            with open(ruta_csv, "rb") as f_csv:
                d1.download_button(
                    "Descargar reporte CSV (Núcleo)",
                    f_csv,
                    file_name="reporte_muestra.csv",
                    mime="text/csv",
                )
            with open(ruta_excel, "rb") as f_xlsx:
                d2.download_button(
                    "Descargar reporte Excel (Avanzado)",
                    f_xlsx,
                    file_name="reporte_muestra.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

        with tab2:
            st.subheader("Etapas de Visión Computacional (Temas del Parcial)")
            p1, p2, p3 = st.columns(3)
            p1.image(gris, caption="1. Escala de grises + Gaussiano", use_container_width=True)
            p2.image(binaria, caption="2. Otsu + Morfología (sin referencia)", use_container_width=True)

            # Colorear regiones watershed para inspección visual
            ws_vis = np.zeros_like(bgr)
            rng = np.random.default_rng(42)
            for etq in sorted(set(marcadores.ravel())):
                if etq > 1:
                    ws_vis[marcadores == etq] = rng.integers(50, 255, size=3).tolist()
            ws_vis[marcadores == -1] = [0, 0, 255]
            p3.image(cv2.cvtColor(ws_vis, cv2.COLOR_BGR2RGB), caption="3. Separación Watershed", use_container_width=True)

            st.subheader("Histogramas de Justificación de Umbrales")
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))

            axes[0].hist(tabla["h_mean"], bins=20, color="#4CAF50", edgecolor="black")
            axes[0].axvline(UMBRALES_DEFECTO["h_manchado_bajo"], color="red", linestyle="--", label="Umbral manchado")
            axes[0].set_title("Distribución de Matiz (Hue)")
            axes[0].set_xlabel("H (0 - 179)")
            axes[0].legend()

            axes[1].hist(tabla["v_mean"], bins=20, color="#2196F3", edgecolor="black")
            axes[1].axvline(UMBRALES_DEFECTO["v_mean_negro"], color="black", linestyle="--", label="Umbral negro")
            axes[1].set_title("Distribución de Brillo (Value)")
            axes[1].set_xlabel("V (0 - 255)")
            axes[1].legend()

            axes[2].hist(tabla["solidez"], bins=20, color="#FF9800", edgecolor="black")
            axes[2].axvline(solidez_min, color="purple", linestyle="--", label="Umbral quebrado")
            axes[2].set_title("Distribución de Solidez")
            axes[2].set_xlabel("Solidez (0 - 1)")
            axes[2].legend()

            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with tab3:
            st.subheader("Comparación: Reglas del Núcleo vs. Aprendizaje Automático")
            comp_csv = Path("modelos/comparacion_modelos.csv")
            matriz_png = Path("modelos/matriz_confusion.png")
            if comp_csv.exists():
                st.dataframe(pd.read_csv(comp_csv), use_container_width=True, hide_index=True)
            else:
                st.info("Aún no se ha generado `modelos/comparacion_modelos.csv`. Ejecute el entrenamiento.")

            if matriz_png.exists():
                st.image(str(matriz_png), caption="Matriz de confusión en conjunto de prueba", use_container_width=True)
