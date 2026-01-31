# -*- coding: utf-8 -*-
"""
Módulo 17: Processo Ornstein-Uhlenbeck
Autor: Luiz Tiago Wilcke

dX(t) = θ(μ - X(t))dt + σdW(t)
"""

import numpy as np
from scipy import stats

def ornstein_uhlenbeck(n_passos, theta=0.5, mu=100, sigma=15, x0=100, dt=1, n_traj=1, semente=None):
    """
    Simula processo Ornstein-Uhlenbeck.
    θ: velocidade de reversão à média
    μ: nível médio de longo prazo
    σ: volatilidade
    """
    if semente: np.random.seed(semente)
    
    X = np.zeros((n_traj, n_passos+1))
    X[:, 0] = x0
    
    for t in range(n_passos):
        dW = np.random.normal(0, np.sqrt(dt), n_traj)
        X[:, t+1] = X[:, t] + theta * (mu - X[:, t]) * dt + sigma * dW
    
    return X

def solucao_analitica_ou(x0, t, theta, mu, sigma):
    """
    Solução analítica do OU:
    X(t) = μ + (x₀ - μ)e^(-θt) + σ∫₀^t e^(-θ(t-s))dW(s)
    
    Média: E[X(t)] = μ + (x₀ - μ)e^(-θt)
    Variância: Var[X(t)] = σ²/(2θ)(1 - e^(-2θt))
    """
    media = mu + (x0 - mu) * np.exp(-theta * t)
    variancia = (sigma**2 / (2 * theta)) * (1 - np.exp(-2 * theta * t))
    return media, variancia

def estimar_parametros_ou(serie, dt=1):
    """Estima θ, μ, σ do processo OU a partir de dados."""
    n = len(serie) - 1
    
    # Estimador de mínimos quadrados
    x = serie[:-1]
    y = serie[1:]
    
    # Regressão: y = a + b*x + erro
    X = np.column_stack([np.ones(n), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    
    a, b = beta[0], beta[1]
    
    # Converter para parâmetros OU
    theta = -np.log(b) / dt if b > 0 else 1.0
    mu = a / (1 - b) if b != 1 else np.mean(serie)
    
    # Estimar sigma
    residuos = y - (a + b * x)
    sigma = np.std(residuos) * np.sqrt(2 * theta / (1 - np.exp(-2 * theta * dt)))
    
    return {'theta': theta, 'mu': mu, 'sigma': sigma}

def previsao_ou(x_atual, horizonte, theta, mu, sigma, n_sim=1000, semente=None):
    """Previsão com intervalos de confiança."""
    if semente: np.random.seed(semente)
    
    trajetorias = ornstein_uhlenbeck(horizonte, theta, mu, sigma, x_atual, n_traj=n_sim)
    
    media = np.mean(trajetorias, axis=0)
    ic_inferior = np.percentile(trajetorias, 5, axis=0)
    ic_superior = np.percentile(trajetorias, 95, axis=0)
    
    return media, ic_inferior, ic_superior

if __name__ == "__main__":
    print("=== Módulo 17: Ornstein-Uhlenbeck ===")
    X = ornstein_uhlenbeck(100, semente=42)
    print(f"Média simulada: {np.mean(X):.2f}")
