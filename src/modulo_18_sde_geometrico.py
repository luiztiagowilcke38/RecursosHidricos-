# -*- coding: utf-8 -*-
"""
Módulo 18: Movimento Browniano Geométrico
Autor: Luiz Tiago Wilcke

dS(t) = μS(t)dt + σS(t)dW(t)
Solução: S(t) = S₀exp((μ-σ²/2)t + σW(t))
"""

import numpy as np

def movimento_browniano_geometrico(n_passos, mu=0.02, sigma=0.15, S0=100, dt=1, n_traj=1, semente=None):
    """
    Simula Movimento Browniano Geométrico.
    μ: drift (taxa de crescimento)
    σ: volatilidade
    """
    if semente: np.random.seed(semente)
    
    S = np.zeros((n_traj, n_passos+1))
    S[:, 0] = S0
    
    for t in range(n_passos):
        dW = np.random.normal(0, np.sqrt(dt), n_traj)
        # Discretização de Milstein (mais precisa)
        S[:, t+1] = S[:, t] * (1 + mu * dt + sigma * dW + 0.5 * sigma**2 * (dW**2 - dt))
    
    return S

def solucao_exata_gbm(S0, t, mu, sigma, n_traj=1, semente=None):
    """
    Solução exata do GBM:
    S(t) = S₀ exp((μ - σ²/2)t + σW(t))
    """
    if semente: np.random.seed(semente)
    
    W = np.random.normal(0, np.sqrt(t), n_traj)
    return S0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)

def media_gbm(S0, t, mu):
    """Valor esperado: E[S(t)] = S₀ exp(μt)"""
    return S0 * np.exp(mu * t)

def variancia_gbm(S0, t, mu, sigma):
    """Variância: Var[S(t)] = S₀² exp(2μt)(exp(σ²t) - 1)"""
    return S0**2 * np.exp(2 * mu * t) * (np.exp(sigma**2 * t) - 1)

def estimar_parametros_gbm(serie, dt=1):
    """Estima μ e σ do GBM usando retornos logarítmicos."""
    log_retornos = np.diff(np.log(serie))
    
    mu_log = np.mean(log_retornos) / dt
    sigma_log = np.std(log_retornos) / np.sqrt(dt)
    
    # Ajuste para drift real
    mu = mu_log + 0.5 * sigma_log**2
    
    return {'mu': mu, 'sigma': sigma_log}

def previsao_gbm(S_atual, horizonte, mu, sigma, n_sim=1000, semente=None):
    """Previsão do GBM com intervalos."""
    if semente: np.random.seed(semente)
    
    trajetorias = movimento_browniano_geometrico(horizonte, mu, sigma, S_atual, n_traj=n_sim)
    
    media = np.mean(trajetorias, axis=0)
    ic_05 = np.percentile(trajetorias, 5, axis=0)
    ic_95 = np.percentile(trajetorias, 95, axis=0)
    
    return media, ic_05, ic_95

if __name__ == "__main__":
    print("=== Módulo 18: Movimento Browniano Geométrico ===")
    S = movimento_browniano_geometrico(100, mu=0.05, sigma=0.2, semente=42)
    print(f"Valor final médio: {np.mean(S[:, -1]):.2f}")
