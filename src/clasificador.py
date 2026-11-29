import joblib


def clasificar_por_reglas(caracteristicas, area_normal_minima=55.0):
    """Clasificacion explicable basada en color, forma y textura."""
    v = caracteristicas["v_mean"]
    h = caracteristicas["h_mean"]
    s = caracteristicas["s_mean"]
    area = caracteristicas["area_mm2"]
    solidez = caracteristicas["solidez"]
    circularidad = caracteristicas["circularidad"]

    if v < 75:
        return "negro"
    if caracteristicas["agujeros_oscuros"] >= 1:
        return "brocado"
    if area < area_normal_minima or solidez < 0.82 or circularidad < 0.55:
        return "quebrado"
    if h < 35 or h > 175 or s > 170:
        return "manchado"
    return "bueno"


def clasificar_con_modelo(ruta_modelo, vector):
    objeto = joblib.load(ruta_modelo)
    clase = objeto["pipeline"].predict([vector])[0]
    probabilidades = None
    if hasattr(objeto["pipeline"], "predict_proba"):
        probabilidades = objeto["pipeline"].predict_proba([vector])[0]
    return str(clase), probabilidades


def vector_caracteristicas(datos):
    nombres = [
        "area_mm2", "circularidad", "solidez", "eje_mayor_mm", "eje_menor_mm",
        "h_mean", "s_mean", "v_mean", "h_std", "s_std", "v_std",
        "agujeros_oscuros",
    ]
    return [float(datos[nombre]) for nombre in nombres]
