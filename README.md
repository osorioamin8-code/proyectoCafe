# Clasificador de Calidad de Cafe

Sistema en Python para segmentar granos de cafe oro, calcular caracteristicas, clasificarlos por reglas y comparar el resultado con modelos de aprendizaje automatico.

## Requisitos

- Python 3.12
- Windows 10/11
- Camara o fotos tomadas con iluminacion controlada

## Instalacion

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Si PowerShell bloquea el entorno:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## Uso

Interfaz web:

```powershell
streamlit run src/app.py
```

Entrenamiento con recortes etiquetados:

```powershell
python -m src.entrenamiento --datos datos/etiquetas --salida modelos/clasificador.joblib
```

La estructura esperada de etiquetas es:

```text
datos/etiquetas/
  bueno/
  negro/
  brocado/
  quebrado/
  manchado/
```

Cada archivo debe contener un recorte individual del grano.

## Resultados

- `datos/entradas/`: fotografias de muestras.
- `datos/etiquetas/`: banco etiquetado de granos.
- `modelos/`: modelo entrenado y calibracion.
- `salidas/`: CSV y Excel generados.

