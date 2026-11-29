import argparse
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from .caracteristicas import extraer_caracteristicas


EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}
NOMBRES = [
    "area_mm2", "circularidad", "solidez", "eje_mayor_mm", "eje_menor_mm",
    "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",
    "agujeros_oscuros",
]


def cargar_recortes(carpeta):
    filas = []
    etiquetas = []
    carpeta = Path(carpeta)
    for carpeta_clase in sorted(p for p in carpeta.iterdir() if p.is_dir()):
        clase = carpeta_clase.name
        for archivo in sorted(p for p in carpeta_clase.iterdir() if p.suffix.lower() in EXTENSIONES):
            imagen = cv2.imread(str(archivo))
            if imagen is None:
                continue
            gris = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
            _, mascara = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            datos = extraer_caracteristicas(imagen, mascara)
            if datos:
                filas.append([datos[nombre] for nombre in NOMBRES])
                etiquetas.append(clase)
    if not filas:
        raise ValueError("No se encontraron recortes validos en la carpeta de etiquetas.")
    return np.asarray(filas), np.asarray(etiquetas)


def entrenar(carpeta_datos, salida):
    X, y = cargar_recortes(carpeta_datos)
    X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    modelos = {
        "knn": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "random_forest": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
    }

    resultados = []
    for nombre, modelo in modelos.items():
        modelo.fit(X_entrenamiento, y_entrenamiento)
        exactitud = modelo.score(X_prueba, y_prueba)
        validacion = cross_val_score(modelo, X, y, cv=5, scoring="accuracy")
        resultados.append((nombre, exactitud, float(np.mean(validacion))))

    mejor_nombre = max(resultados, key=lambda fila: fila[2])[0]
    mejor = modelos[mejor_nombre]
    y_predicho = mejor.predict(X_prueba)

    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": mejor,
        "modelo": mejor_nombre,
        "nombres": NOMBRES,
    }, salida)

    reporte = pd.DataFrame(resultados, columns=["modelo", "exactitud_prueba", "validacion_cruzada"])
    reporte.to_csv(salida.parent / "comparacion_modelos.csv", index=False)

    matriz = confusion_matrix(y_prueba, y_predicho, labels=sorted(set(y)))
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(matriz, display_labels=sorted(set(y))).plot(ax=ax)
    fig.tight_layout()
    fig.savefig(salida.parent / "matriz_confusion.png", dpi=150)

    print(reporte.to_string(index=False))
    print("\nReporte por clase:")
    print(classification_report(y_prueba, y_predicho))
    print(f"Modelo guardado: {salida}")
    return mejor, reporte


def main():
    parser = argparse.ArgumentParser(description="Entrena clasificadores de cafe")
    parser.add_argument("--datos", default="datos/etiquetas")
    parser.add_argument("--salida", default="modelos/clasificador.joblib")
    args = parser.parse_args()
    entrenar(args.datos, args.salida)


if __name__ == "__main__":
    main()
