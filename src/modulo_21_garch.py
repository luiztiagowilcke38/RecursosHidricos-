# -*- coding: utf-8 -*-
"""
Módulo 21: GARCH (Volatilidade)
Autor: Luiz Tiago Wilcke

σ²_t = ω + αε²_{t-1} + βσ²_{t-1}
"""

import numpy as np
import pandas as pd
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')

def ajustar_garch(serie, p=1, q=1):
    """Ajusta modelo GARCH(p,q)."""
    modelo = arch_model(serie, vol='Garch', p=p, q=q, rescale=False)
    resultado = modelo.fit(disp='off')
    return resultado

def ajustar_egarch(serie, p=1, o=1, q=1):
    """Ajusta modelo EGARCH (assimétrico)."""
    modelo = arch_model(serie, vol='EGARCH', p=p, o=o, q=q, rescale=False)
    resultado = modelo.fit(disp='off')
    return resultado

def prever_volatilidade(modelo_ajustado, horizonte=12):
    """Previsão de volatilidade."""
    previsao = modelo_ajustado.forecast(horizon=horizonte)
    return np.sqrt(previsao.variance.values[-1])

def volatilidade_condicional(modelo_ajustado):
    """Retorna variância condicional estimada."""
    return modelo_ajustado.conditional_volatility

def simular_garch(omega, alpha, beta, n, sigma0=1, semente=None):
    """Simula processo GARCH(1,1)."""
    if semente: np.random.seed(semente)
    
    sigma2 = np.zeros(n)
    epsilon = np.zeros(n)
    sigma2[0] = sigma0**2
    
    for t in range(1, n):
        z = np.random.normal()
        epsilon[t] = np.sqrt(sigma2[t-1]) * z
        sigma2[t] = omega + alpha * epsilon[t-1]**2 + beta * sigma2[t-1]
    
    return epsilon, np.sqrt(sigma2)

if __name__ == "__main__":
    print("=== Módulo 21: GARCH ===")
    np.random.seed(42)
    retornos = np.random.normal(0, 1, 500) + 0.1 * np.sin(np.arange(500)/10)
    modelo = ajustar_garch(retornos)
    print(f"AIC: {modelo.aic:.2f}")
