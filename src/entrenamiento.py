import argparse
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .caracteristicas import extraer_caracteristicas
    from .clasificador import NOMBRES_CARACTERISTICAS, clasificar_por_reglas
    from .segmentacion import binarizar_muestra
except ImportError:
    from caracteristicas import extraer_caracteristicas
    from clasificador import NOMBRES_CARACTERISTICAS, clasificar_por_reglas
    from segmentacion import binarizar_muestra


EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp"}
CATEGORIAS_VALIDAS = {"bueno", "negro", "brocado", "quebrado", "manchado"}


def cargar_recortes(carpeta):
    filas_dict = []
    etiquetas = []
    grupos = []
    carpeta = Path(carpeta)

    for carpeta_clase in sorted(p for p in carpeta.iterdir() if p.is_dir()):
        clase = carpeta_clase.name.lower()
        if clase not in CATEGORIAS_VALIDAS:
            continue

        for archivo in sorted(p for p in carpeta_clase.iterdir() if p.suffix.lower() in EXTENSIONES):
            imagen = cv2.imread(str(archivo))
            if imagen is None:
                continue

            _, mascara = binarizar_muestra(imagen, forzar_fondo_oscuro=True)
            mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            datos = extraer_caracteristicas(imagen, mascara)
            if datos:
                filas_dict.append(datos)
                etiquetas.append(clase)
                # Agrupar por foto origen si el archivo sigue el formato fotoX_grano_001.png
                grupo = archivo.stem.split("_grano_")[0]
                grupos.append(grupo)

    if not filas_dict:
        raise ValueError(
            "No se encontraron recortes válidos en datos/etiquetas/<categoria>. "
            "Use src/etiquetado.py para generar los recortes y clasifíquelos en sus carpetas."
        )

    X = np.asarray(
        [[float(d[nombre]) for nombre in NOMBRES_CARACTERISTICAS] for d in filas_dict],
        dtype=np.float64,
    )
    return X, np.asarray(etiquetas), np.asarray(grupos), filas_dict


def entrenar(carpeta_datos, salida):
    X, y, grupos, filas_dict = cargar_recortes(carpeta_datos)
    clases_unicas = sorted(set(y))
    if len(clases_unicas) < 2:
        raise ValueError("Se necesitan al menos 2 categorías con imágenes para entrenar.")

    grupos_unicos = len(set(grupos))
    indices = np.arange(len(y))

    # Separar por foto origen (no por grano) cuando hay suficientes fotos distintas
    if grupos_unicos >= 5:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        idx_train, idx_test = next(gss.split(X, y, grupos))
        cv = GroupKFold(n_splits=min(5, grupos_unicos))
        cv_groups = grupos
    else:
        idx_train, idx_test = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=y
        )
        min_clase = min(np.sum(y == c) for c in clases_unicas)
        cv = StratifiedKFold(n_splits=max(2, min(5, int(min_clase))), shuffle=True, random_state=42)
        cv_groups = None

    X_entrenamiento, X_prueba = X[idx_train], X[idx_test]
    y_entrenamiento, y_prueba = y[idx_train], y[idx_test]

    modelos = {
        "k-NN (k=5)": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", KNeighborsClassifier(n_neighbors=min(5, len(X_entrenamiento)), weights="distance")),
        ]),
        "Random Forest": Pipeline([
            ("escalador", StandardScaler()),
            ("clasificador", RandomForestClassifier(
                n_estimators=250,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
    }

    resultados = []
    for nombre, modelo in modelos.items():
        modelo.fit(X_entrenamiento, y_entrenamiento)
        exactitud = float(modelo.score(X_prueba, y_prueba))
        validacion = cross_val_score(modelo, X, y, cv=cv, groups=cv_groups, scoring="accuracy")
        resultados.append({
            "modelo": nombre,
            "exactitud_prueba": round(exactitud, 4),
            "validacion_cruzada": round(float(np.mean(validacion)), 4),
        })

    # Evaluar también las reglas del núcleo obligatorio sobre el mismo conjunto de prueba
    mediana_area_px = float(np.median([d["area_px2"] for d in filas_dict]))
    pred_reglas_prueba = np.array([
        clasificar_por_reglas(filas_dict[i], area_mediana_px=mediana_area_px)
        for i in idx_test
    ])
    pred_reglas_total = np.array([
        clasificar_por_reglas(d, area_mediana_px=mediana_area_px)
        for d in filas_dict
    ])
    resultados.append({
        "modelo": "Reglas del Núcleo",
        "exactitud_prueba": round(float(np.mean(pred_reglas_prueba == y_prueba)), 4),
        "validacion_cruzada": round(float(np.mean(pred_reglas_total == y)), 4),
    })

    # Seleccionar el mejor modelo de aprendizaje automático
    ml_resultados = [r for r in resultados if r["modelo"] != "Reglas del Núcleo"]
    mejor_nombre = max(ml_resultados, key=lambda r: r["validacion_cruzada"])["modelo"]
    mejor = modelos[mejor_nombre]
    y_predicho = mejor.predict(X_prueba)

    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": mejor,
        "modelo": mejor_nombre,
        "nombres": NOMBRES_CARACTERISTICAS,
        "clases": clases_unicas,
    }, salida)

    reporte = pd.DataFrame(resultados)
    reporte.to_csv(salida.parent / "comparacion_modelos.csv", index=False)

    # Guardar matriz de confusión comparativa (Mejor ML vs Reglas)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_prueba, y_predicho, labels=clases_unicas),
        display_labels=clases_unicas,
    ).plot(ax=axes[0], colorbar=False)
    axes[0].set_title(f"Modelo Avanzado: {mejor_nombre}")

    ConfusionMatrixDisplay(
        confusion_matrix(y_prueba, pred_reglas_prueba, labels=clases_unicas),
        display_labels=clases_unicas,
    ).plot(ax=axes[1], colorbar=False)
    axes[1].set_title("Núcleo Obligatorio: Reglas")

    fig.tight_layout()
    fig.savefig(salida.parent / "matriz_confusion.png", dpi=150)
    plt.close(fig)

    print(reporte.to_string(index=False))
    print(f"\nReporte por clase ({mejor_nombre}):")
    print(classification_report(y_prueba, y_predicho, zero_division=0))
    print(f"Modelo guardado en: {salida}")
    return mejor, reporte


def main():
    parser = argparse.ArgumentParser(description="Entrena y compara clasificadores de café")
    parser.add_argument("--datos", default="datos/etiquetas")
    parser.add_argument("--salida", default="modelos/clasificador.joblib")
    args = parser.parse_args()
    entrenar(args.datos, args.salida)


if __name__ == "__main__":
    main()
