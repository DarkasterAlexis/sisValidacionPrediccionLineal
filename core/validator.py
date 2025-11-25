import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_white, het_breuschpagan, acorr_breusch_godfrey
from statsmodels.stats.stattools import jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pandas as pd

def ajustar_modelo(y, X):
    """Ajusta OLS y devuelve (modelo, residuos). X puede ser DataFrame."""
    Xc = sm.add_constant(X)
    modelo = sm.OLS(y, Xc).fit()
    errores = modelo.resid
    return modelo, errores

def prueba_white(modelo):
    """White test: retorna p-valor."""
    # het_white(resid, exog) -> (lm_stat, lm_pvalue, f_stat, f_pvalue)
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_white(modelo.resid, modelo.model.exog)
    return lm_pvalue

def prueba_breusch_pagan(modelo):
    """Breusch-Pagan test: retorna p-valor (Lagrange multiplier p-value)."""
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_breuschpagan(modelo.resid, modelo.model.exog)
    return lm_pvalue

def prueba_breusch_godfrey(modelo, nlags=1):
    """Breusch-Godfrey (acorr_breusch_godfrey) retorna p-valor"""
    # acorr_breusch_godfrey(model, nlags) -> (lm_stat, lm_pvalue, f_stat, f_pvalue)
    lm_stat, lm_pvalue, f_stat, f_pvalue = acorr_breusch_godfrey(modelo, nlags=nlags)
    return lm_pvalue

def calcular_vif(X):
    """Calcula VIF y devuelve DataFrame con columnas variable/VIF.
       X debe ser DataFrame (solo variables explicativas)"""
    Xc = sm.add_constant(X)
    vif_data = []
    for i in range(1, Xc.shape[1]):  # saltamos la constante en índice 0
        varname = Xc.columns[i]
        vif = variance_inflation_factor(Xc.values, i)
        vif_data.append({"variable": varname, "VIF": vif})
    return pd.DataFrame(vif_data)

def prueba_jarque_bera(residuos):
    """Retorna (JB statistic, p-value)"""
    jb_stat, jb_pvalue, skew, kurt = jarque_bera(residuos)
    return jb_stat, jb_pvalue
