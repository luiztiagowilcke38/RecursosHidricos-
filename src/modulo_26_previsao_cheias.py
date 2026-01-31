# -*- coding: utf-8 -*-
"""
Módulo 26: Previsão de Cheias
Autor: Luiz Tiago Wilcke

Distribuição de Gumbel e análise de extremos.
"""

import numpy as np
from scipy import stats

def ajustar_gumbel(maximos_anuais):
    """Ajusta distribuição de Gumbel aos máximos anuais."""
    loc, scale = stats.gumbel_r.fit(maximos_anuais)
    return {'locacao': loc, 'escala': scale}

def quantil_gumbel(tempo_retorno, loc, scale):
    """
    Calcula quantil para tempo de retorno T.
    Q_T = loc - scale * ln(-ln(1 - 1/T))
    """
    prob = 1 - 1/tempo_retorno
    return stats.gumbel_r.ppf(prob, loc=loc, scale=scale)

def tempo_retorno_gumbel(valor, loc, scale):
    """Calcula tempo de retorno para um dado valor."""
    prob = stats.gumbel_r.cdf(valor, loc=loc, scale=scale)
    return 1 / (1 - prob) if prob < 1 else np.inf

def ajustar_gev(maximos):
    """Ajusta Generalized Extreme Value (GEV)."""
    c, loc, scale = stats.genextreme.fit(maximos)
    return {'forma': c, 'locacao': loc, 'escala': scale}

def probabilidade_cheia(precipitacao, limiar):
    """Probabilidade de exceder limiar (P > limiar)."""
    return np.mean(precipitacao > limiar)

def periodo_retorno_empirico(dados):
    """Calcula período de retorno empírico (Weibull)."""
    n = len(dados)
    ordenados = np.sort(dados)[::-1]  # Ordem decrescente
    posicao = np.arange(1, n+1)
    T = (n + 1) / posicao
    return ordenados, T

def curva_permanencia(dados):
    """Calcula curva de permanência."""
    n = len(dados)
    ordenados = np.sort(dados)[::-1]
    permanencia = np.arange(1, n+1) / n * 100
    return permanencia, ordenados

def q7_10(vazoes_minimas_7dias):
    """
    Vazão Q7,10: mínima de 7 dias com período de retorno de 10 anos.
    Usada para outorga de recursos hídricos.
    """
    # Ajuste Weibull para mínimos
    c, loc, scale = stats.weibull_min.fit(vazoes_minimas_7dias)
    return stats.weibull_min.ppf(0.1, c, loc=loc, scale=scale)

def indice_cheia(vazao_atual, vazao_media, vazao_maxima):
    """Índice de cheia normalizado."""
    return (vazao_atual - vazao_media) / (vazao_maxima - vazao_media)

def alerta_cheia(vazao, limiar_atencao, limiar_alerta, limiar_emergencia):
    """Sistema de alertas de cheia."""
    if vazao >= limiar_emergencia: return 'EMERGÊNCIA'
    elif vazao >= limiar_alerta: return 'ALERTA'
    elif vazao >= limiar_atencao: return 'ATENÇÃO'
    else: return 'NORMAL'

if __name__ == "__main__":
    print("=== Módulo 26: Previsão de Cheias ===")
    np.random.seed(42)
    maximos = np.random.gumbel(loc=100, scale=20, size=30)
    params = ajustar_gumbel(maximos)
    Q100 = quantil_gumbel(100, params['locacao'], params['escala'])
    print(f"Q₁₀₀ (TR=100 anos): {Q100:.1f} mm")
