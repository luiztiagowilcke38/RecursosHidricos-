# -*- coding: utf-8 -*-
"""
Módulo 25: Previsão de Secas
Autor: Luiz Tiago Wilcke

Índice SPI (Standardized Precipitation Index) e classificação.
"""

import numpy as np
from scipy import stats

def calcular_spi(precipitacao, janela=3):
    """
    Calcula SPI (Standardized Precipitation Index).
    SPI = (P - μ) / σ
    
    Classificação:
    SPI ≥ 2.0: Extremamente úmido
    1.5 ≤ SPI < 2.0: Muito úmido
    1.0 ≤ SPI < 1.5: Moderadamente úmido
    -1.0 < SPI < 1.0: Normal
    -1.5 < SPI ≤ -1.0: Moderadamente seco
    -2.0 < SPI ≤ -1.5: Muito seco
    SPI ≤ -2.0: Extremamente seco
    """
    import pandas as pd
    P_acum = pd.Series(precipitacao).rolling(window=janela).sum()
    media = P_acum.mean()
    desvio = P_acum.std()
    spi = (P_acum - media) / desvio
    return spi.values

def classificar_spi(spi):
    """Classifica valor de SPI."""
    if spi >= 2.0: return 'Extremamente úmido'
    elif spi >= 1.5: return 'Muito úmido'
    elif spi >= 1.0: return 'Moderadamente úmido'
    elif spi > -1.0: return 'Normal'
    elif spi > -1.5: return 'Moderadamente seco'
    elif spi > -2.0: return 'Muito seco'
    else: return 'Extremamente seco'

def calcular_spei(precipitacao, evapotranspiracao, janela=3):
    """SPEI: SPI considerando balanço hídrico (P - ET)."""
    import pandas as pd
    balanco = precipitacao - evapotranspiracao
    B_acum = pd.Series(balanco).rolling(window=janela).sum()
    media = B_acum.mean()
    desvio = B_acum.std()
    return ((B_acum - media) / desvio).values

def indice_palmer(P, ET, armazenamento_max=100):
    """Índice de Severidade de Seca de Palmer simplificado (PDSI)."""
    n = len(P)
    pdsi = np.zeros(n)
    armazenamento = armazenamento_max * 0.5
    
    for t in range(n):
        balanco = P[t] - ET[t]
        armazenamento = np.clip(armazenamento + balanco, 0, armazenamento_max)
        deficit = max(0, ET[t] - P[t] - armazenamento)
        pdsi[t] = -deficit / armazenamento_max * 4
    
    return pdsi

def probabilidade_seca(spi_serie, limiar=-1.0):
    """Calcula probabilidade de seca (SPI < limiar)."""
    return np.mean(spi_serie < limiar)

def duracao_media_secas(spi, limiar=-1.0):
    """Calcula duração média dos eventos de seca."""
    em_seca = spi < limiar
    duracoes = []
    duracao_atual = 0
    
    for s in em_seca:
        if s:
            duracao_atual += 1
        elif duracao_atual > 0:
            duracoes.append(duracao_atual)
            duracao_atual = 0
    
    if duracao_atual > 0:
        duracoes.append(duracao_atual)
    
    return np.mean(duracoes) if duracoes else 0

def prever_seca_markov(spi, limiar=-1.0):
    """Modelo de Markov para transição seca/normal."""
    estados = (spi < limiar).astype(int)
    
    n00, n01, n10, n11 = 0, 0, 0, 0
    for i in range(len(estados)-1):
        if estados[i] == 0 and estados[i+1] == 0: n00 += 1
        elif estados[i] == 0 and estados[i+1] == 1: n01 += 1
        elif estados[i] == 1 and estados[i+1] == 0: n10 += 1
        else: n11 += 1
    
    p_seca_dado_normal = n01 / (n00 + n01) if (n00 + n01) > 0 else 0
    p_seca_dado_seca = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    
    return {'p_N_S': p_seca_dado_normal, 'p_S_S': p_seca_dado_seca}

if __name__ == "__main__":
    print("=== Módulo 25: Previsão de Secas ===")
    np.random.seed(42)
    P = np.random.gamma(2, 50, 120)
    spi = calcular_spi(P)
    print(f"Probabilidade de seca: {probabilidade_seca(spi[~np.isnan(spi)]):.1%}")
