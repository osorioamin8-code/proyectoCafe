"""
Evalúa la exactitud de conteo y clasificación sobre el banco de fotos de muestras completas
comparando el sistema contra el conteo manual en datos/etiquetas/conteo_manual.csv.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .captura import analizar_referencia, leer_imagen
    from .caracteristicas import extraer_caracteristicas
    from .clasificador import clasificar_con_modelo, clasificar_por_reglas
    from .segmentacion import segmentar_muestra
except ImportError:
    from captura import analizar_referencia, leer_imagen
    from caracteristicas import extraer_caracteristicas
    from clasificador import clasificar_con_modelo, clasificar_por_reglas
    from segmentacion import segmentar_muestra


CATEGORIAS = ["bueno", "negro", "brocado", "quebrado", "manchado"]


def evaluar_banco(carpeta_entradas, csv_manual, ruta_modelo, salida_csv):
    csv_path = Path(csv_manual)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No se encontró {csv_path}. Debe tener columnas: archivo,bueno,negro,brocado,quebrado,manchado"
        )

    manual_df = pd.read_csv(csv_path)
    carpeta = Path(carpeta_entradas)
    modelo_path = Path(ruta_modelo)
    usar_ml = modelo_path.exists()

    registros = []
    for _, fila in manual_df.iterrows():
        ruta_foto = carpeta / str(fila["archivo"])
        if not ruta_foto.exists():
            continue

        bgr = leer_imagen(ruta_foto)
        mm_px, contorno_ref = analizar_referencia(bgr)
        _, _, _, mascaras, _ = segmentar_muestra(bgr, contorno_referencia=contorno_ref)

        lista_caract = [
            c for m in mascaras
            if (c := extraer_caracteristicas(bgr, m, mm_px)) is not None
        ]
        mediana_area = float(np.median([c["area_px2"] for c in lista_caract])) if lista_caract else None

        clases_reglas = [clasificar_por_reglas(c, area_mediana_px=mediana_area) for c in lista_caract]
        conteo_reglas = Counter(clases_reglas)

        if usar_ml:
            clases_ml = [clasificar_con_modelo(modelo_path, c)[0] for c in lista_caract]
            conteo_ml = Counter(clases_ml)
        else:
            conteo_ml = Counter()

        total_manual = int(sum(fila[cat] for cat in CATEGORIAS))
        total_detectado = len(lista_caract)
        error_conteo = abs(total_detectado - total_manual)
        exactitud_conteo = max(0.0, 1.0 - (error_conteo / max(total_manual, 1)))

        registro = {
            "archivo": fila["archivo"],
            "total_manual": total_manual,
            "total_detectado": total_detectado,
            "exactitud_conteo_pct": round(100.0 * exactitud_conteo, 2),
        }
        for cat in CATEGORIAS:
            registro[f"manual_{cat}"] = int(fila[cat])
            registro[f"reglas_{cat}"] = int(conteo_reglas[cat])
            if usar_ml:
                registro[f"ml_{cat}"] = int(conteo_ml[cat])
        registros.append(registro)

    if not registros:
        raise ValueError("No se procesaron fotografías válidas desde el CSV manual.")

    df_res = pd.DataFrame(registros)
    salida = Path(salida_csv)
    salida.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(salida, index=False)

    print(df_res.to_string(index=False))
    print(f"\nExactitud promedio de conteo: {df_res['exactitud_conteo_pct'].mean():.2f}%")
    print(f"Resultados guardados en: {salida}")
    return df_res


def main():
    parser = argparse.ArgumentParser(description="Evalúa muestras completas contra conteo manual")
    parser.add_argument("--entradas", default="datos/entradas")
    parser.add_argument("--manual", default="datos/etiquetas/conteo_manual.csv")
    parser.add_argument("--modelo", default="modelos/clasificador.joblib")
    parser.add_argument("--salida", default="salidas/evaluacion_muestras.csv")
    args = parser.parse_args()
    evaluar_banco(args.entradas, args.manual, args.modelo, args.salida)


if __name__ == "__main__":
    main()
