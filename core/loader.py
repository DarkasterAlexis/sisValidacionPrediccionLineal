import pandas as pd

def cargar_csv(ruta):
    """Carga un CSV y devuelve un DataFrame."""
    return pd.read_csv(ruta)
