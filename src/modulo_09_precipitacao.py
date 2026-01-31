# -*- coding: utf-8 -*-
"""
Módulo 09: Modelo de Precipitação
Autor: Luiz Tiago Wilcke

Modelo estocástico CIR para precipitação com sazonalidade.
"""

import numpy as np
import pandas as pd

def modelo_cir_precipitacao(n_meses, kappa=0.3, theta=100, sigma=20, P0=100, dt=1/12, semente=None):
    """
    Processo CIR (Cox-Ingersoll-Ross) para precipitação.
    dP(t) = κ(θ - P(t))dt + σ√P(t)dW(t)
    
    - κ: velocidade de reversão à média
    - θ: precipitação média de longo prazo
    - σ: volatilidade
    """
    if semente: np.random.seed(semente)
    
    P = np.zeros(n_meses)
    P[0] = P0
    
    for t in range(1, n_meses):
        # Sazonalidade (amplitude sazonal)
        sazonal = 50 * np.sin(2 * np.pi * t / 12)
        theta_t = theta + sazonal
        
        dW = np.random.normal(0, np.sqrt(dt))
        drift = kappa * (theta_t - P[t-1]) * dt
        difusao = sigma * np.sqrt(max(P[t-1], 0)) * dW
        
        P[t] = max(0, P[t-1] + drift + difusao)
    
    return P

def precipitacao_gamma(n_meses, forma=2.0, escala=50, semente=None):
    """
    Modelo de precipitação usando distribuição Gamma.
    A Gamma é muito usada para modelar precipitação.
    """
    if semente: np.random.seed(semente)
    
    P = np.zeros(n_meses)
    for t in range(n_meses):
        mes = t % 12
        # Fator sazonal (mais chuva no verão)
        fator_sazonal = 1 + 0.8 * np.sin(2 * np.pi * (mes - 3) / 12)
        P[t] = np.random.gamma(forma, escala * fator_sazonal)
    
    return P

def probabilidade_chuva(P_limiar, media, desvio):
    """Probabilidade de precipitação exceder limiar (assumindo lognormal)."""
    from scipy.stats import lognorm
    sigma_log = np.sqrt(np.log(1 + (desvio/media)**2))
    mu_log = np.log(media) - 0.5 * sigma_log**2
    return 1 - lognorm.cdf(P_limiar, s=sigma_log, scale=np.exp(mu_log))

def indice_precipitacao_padronizado(P, janela=3):
    """
    Calcula SPI (Standardized Precipitation Index).
    SPI = (P - μ) / σ
    """
    P_acumulada = pd.Series(P).rolling(window=janela).sum()
    media = P_acumulada.mean()
    desvio = P_acumulada.std()
    return (P_acumulada - media) / desvio

if __name__ == "__main__":
    print("=== Módulo 09: Modelo de Precipitação ===")
    P = modelo_cir_precipitacao(120, semente=42)
    print(f"Precipitação média: {np.mean(P):.1f} mm")
