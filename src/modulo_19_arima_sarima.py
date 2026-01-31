# -*- coding: utf-8 -*-
"""
Módulo 19: ARIMA/SARIMA
Autor: Luiz Tiago Wilcke

Modelos Autoregressivos Integrados de Média Móvel.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

def ajustar_arima(serie, ordem=(1,1,1)):
    """
    Ajusta modelo ARIMA(p,d,q).
    p: ordem AR
    d: ordem de diferenciação
    q: ordem MA
    """
    modelo = ARIMA(serie, order=ordem)
    resultado = modelo.fit()
    return resultado

def ajustar_sarima(serie, ordem=(1,1,1), ordem_sazonal=(1,1,1,12)):
    """
    Ajusta modelo SARIMA(p,d,q)(P,D,Q,s).
    """
    modelo = SARIMAX(serie, order=ordem, seasonal_order=ordem_sazonal)
    resultado = modelo.fit(disp=False)
    return resultado

def selecionar_ordem_arima(serie, max_p=3, max_d=2, max_q=3, criterio='aic'):
    """Seleção automática de ordem usando AIC/BIC."""
    melhor_aic = np.inf
    melhor_ordem = (0, 0, 0)
    
    for p in range(max_p + 1):
        for d in range(max_d + 1):
            for q in range(max_q + 1):
                try:
                    modelo = ARIMA(serie, order=(p, d, q))
                    resultado = modelo.fit()
                    
                    valor = resultado.aic if criterio == 'aic' else resultado.bic
                    
                    if valor < melhor_aic:
                        melhor_aic = valor
                        melhor_ordem = (p, d, q)
                except:
                    continue
    
    return melhor_ordem, melhor_aic

def prever_arima(modelo_ajustado, passos=12):
    """Gera previsões do modelo ARIMA."""
    previsao = modelo_ajustado.forecast(steps=passos)
    ic = modelo_ajustado.get_forecast(steps=passos).conf_int()
    
    return {
        'previsao': previsao,
        'ic_inferior': ic.iloc[:, 0],
        'ic_superior': ic.iloc[:, 1]
    }

def diagnostico_arima(modelo_ajustado):
    """Diagnóstico do modelo ARIMA."""
    residuos = modelo_ajustado.resid
    
    return {
        'aic': modelo_ajustado.aic,
        'bic': modelo_ajustado.bic,
        'ljung_box': modelo_ajustado.test_serial_correlation('ljungbox')[0, 1],
        'residuos_mean': np.mean(residuos),
        'residuos_std': np.std(residuos)
    }

if __name__ == "__main__":
    print("=== Módulo 19: ARIMA/SARIMA ===")
    np.random.seed(42)
    serie = pd.Series(np.cumsum(np.random.normal(0, 1, 100)) + 100)
    modelo = ajustar_arima(serie, ordem=(1,1,1))
    print(f"AIC: {modelo.aic:.2f}")
