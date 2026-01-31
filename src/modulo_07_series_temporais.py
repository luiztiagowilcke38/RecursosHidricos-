# -*- coding: utf-8 -*-
"""
Módulo 07: Séries Temporais Base
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, pacf, adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose

def decomposicao_classica(serie, periodo=12, modelo='aditivo'):
    """Decomposição: Y = T + S + R"""
    resultado = seasonal_decompose(serie, model='additive' if modelo == 'aditivo' else 'multiplicative', period=periodo)
    return {'tendencia': resultado.trend, 'sazonalidade': resultado.seasonal, 'residuo': resultado.resid}

def tendencia_media_movel(serie, janela=12):
    """Tendência por média móvel centrada."""
    return serie.rolling(window=janela, center=True).mean()

def autocorrelacao(serie, nlags=40):
    """Função de Autocorrelação (ACF)."""
    serie_limpa = serie.dropna()
    return {'acf': acf(serie_limpa, nlags=nlags), 'ic': 1.96 / np.sqrt(len(serie_limpa))}

def autocorrelacao_parcial(serie, nlags=40):
    """Função de Autocorrelação Parcial (PACF)."""
    serie_limpa = serie.dropna()
    return {'pacf': pacf(serie_limpa, nlags=nlags), 'ic': 1.96 / np.sqrt(len(serie_limpa))}

def teste_adf(serie):
    """Teste Dickey-Fuller Aumentado. H0: não estacionária."""
    resultado = adfuller(serie.dropna(), autolag='AIC')
    return {'estatistica': resultado[0], 'p_valor': resultado[1], 'estacionaria': resultado[1] < 0.05}

def teste_kpss_est(serie):
    """Teste KPSS. H0: estacionária."""
    resultado = kpss(serie.dropna(), regression='c', nlags='auto')
    return {'estatistica': resultado[0], 'p_valor': resultado[1], 'estacionaria': resultado[1] > 0.05}

def diferenciar(serie, ordem=1):
    """Diferenciação: Δyₜ = yₜ - yₜ₋₁"""
    for _ in range(ordem):
        serie = serie.diff()
    return serie.dropna()

def suavizacao_exponencial(serie, alpha=0.3):
    """Suavização Exponencial Simples."""
    return serie.ewm(alpha=alpha, adjust=False).mean()

def erro_medio_absoluto(real, previsto):
    return np.mean(np.abs(real - previsto))

def rmse(real, previsto):
    return np.sqrt(np.mean((real - previsto)**2))

def mape(real, previsto):
    mask = real != 0
    return 100 * np.mean(np.abs((real[mask] - previsto[mask]) / real[mask]))

def nash_sutcliffe(real, previsto):
    return 1 - np.sum((real - previsto)**2) / np.sum((real - np.mean(real))**2)

if __name__ == "__main__":
    print("=== Módulo 07: Séries Temporais Base ===")
