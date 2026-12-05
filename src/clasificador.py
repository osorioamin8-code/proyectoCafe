from functools import lru_cache
from pathlib import Path

import joblib


NOMBRES_CARACTERISTICAS = [
    "area_px2",
    "circularidad",
    "solidez",
    "eje_mayor_px",
    "eje_menor_px",
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "v_bajo_fraccion",
    "fraccion_manchada",
    "agujeros_oscuros",
    "glcm_contraste",
    "glcm_homogeneidad",
    "glcm_energia",
    "glcm_correlacion",
]

UMBRALES_DEFECTO = {
    "v_bajo_negro": 0.65,
    "v_mean_negro": 70.0,
    "agujeros_brocado": 1,
    "area_normal_minima_mm2": 50.0,
    "factor_area_mediana": 0.58,
    "solidez_minima": 0.84,
    "circularidad_minima": 0.58,
    "fraccion_manchada_max": 0.18,
    "h_manchado_bajo": 22.0,
    "h_manchado_alto": 165.0,
}


def clasificar_por_reglas(
    caracteristicas,
    area_normal_minima=50.0,
    area_mediana_px=None,
    umbrales=None,
):
    """
    Clasificación explicable del núcleo obligatorio basada en color HSV,
    geometría y morfología, justificada con histogramas de la muestra.
    """
    cfg = {**UMBRALES_DEFECTO, "area_normal_minima_mm2": area_normal_minima}
    if umbrales:
        cfg.update(umbrales)

    h = caracteristicas["h_mean"]
    v = caracteristicas["v_mean"]
    area_mm2 = caracteristicas.get("area_mm2")
    area_px2 = caracteristicas.get("area_px2", 0.0)
    solidez = caracteristicas["solidez"]
    circularidad = caracteristicas["circularidad"]
    proporcion_negra = caracteristicas.get("v_bajo_fraccion", float(v < cfg["v_mean_negro"]))
    fraccion_manchada = caracteristicas.get("fraccion_manchada", 0.0)

    # 1. Grano negro (intensidad V muy baja en casi todo el grano)
    if proporcion_negra >= cfg["v_bajo_negro"] or v < cfg["v_mean_negro"]:
        return "negro"

    # 2. Grano brocado (uno o varios agujeros oscuros internos por broca)
    if caracteristicas["agujeros_oscuros"] >= cfg["agujeros_brocado"]:
        return "brocado"

    # 3. Grano quebrado (área reducida o pérdida de forma ovalada/solidez)
    es_pequeno_mm = area_mm2 is not None and area_mm2 < cfg["area_normal_minima_mm2"]
    es_pequeno_rel = (
        area_mm2 is None
        and area_mediana_px is not None
        and area_mediana_px > 0
        and area_px2 < cfg["factor_area_mediana"] * area_mediana_px
    )
    if (
        es_pequeno_mm
        or es_pequeno_rel
        or solidez < cfg["solidez_minima"]
        or circularidad < cfg["circularidad_minima"]
    ):
        return "quebrado"

    # 4. Grano manchado o vinagre (manchas café/rojizas o pérdida de uniformidad verde)
    if (
        fraccion_manchada >= cfg["fraccion_manchada_max"]
        or h < cfg["h_manchado_bajo"]
        or h > cfg["h_manchado_alto"]
        or (caracteristicas.get("v_std", 0.0) > 34.0 and caracteristicas.get("s_std", 0.0) > 36.0)
    ):
        return "manchado"

    # 5. Grano bueno (verde azulado o verde amarillento uniforme y ovalado)
    return "bueno"


def vector_caracteristicas(datos, nombres=None):
    lista = nombres or NOMBRES_CARACTERISTICAS
    return [float(datos.get(nombre, 0.0)) for nombre in lista]


@lru_cache(maxsize=4)
def cargar_modelo(ruta_str):
    return joblib.load(ruta_str)


def clasificar_con_modelo(ruta_modelo, datos_o_vector):
    """Clasifica usando el modelo entrenado (k-NN o Random Forest) y devuelve (clase, confianza)."""
    ruta = Path(ruta_modelo)
    if not ruta.exists():
        raise FileNotFoundError(f"No existe el modelo entrenado en {ruta}")

    objeto = cargar_modelo(str(ruta.resolve()))
    pipeline = objeto["pipeline"]
    nombres = objeto.get("nombres", NOMBRES_CARACTERISTICAS)

    if isinstance(datos_o_vector, dict):
        vector = vector_caracteristicas(datos_o_vector, nombres)
    else:
        vector = [float(x) for x in datos_o_vector]

    clase = str(pipeline.predict([vector])[0])
    confianza = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba([vector])[0]
        confianza = float(max(probs))
    return clase, confianza
