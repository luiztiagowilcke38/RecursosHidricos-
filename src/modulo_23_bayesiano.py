# -*- coding: utf-8 -*-
"""
Módulo 23: Regressão Bayesiana
Autor: Luiz Tiago Wilcke

P(θ|D) = P(D|θ)P(θ) / P(D)
"""

import numpy as np
from scipy import stats

def regressao_bayesiana_linear(X, y, alpha=1.0, beta=1.0):
    """
    Regressão Linear Bayesiana com prior Gaussiano.
    
    Prior: p(w) = N(0, α⁻¹I)
    Verossimilhança: p(y|X,w) = N(Xw, β⁻¹I)
    Posterior: p(w|y,X) = N(m_N, S_N)
    """
    n, d = X.shape
    
    # Prior
    S_0_inv = alpha * np.eye(d)
    m_0 = np.zeros(d)
    
    # Posterior
    S_N_inv = S_0_inv + beta * X.T @ X
    S_N = np.linalg.inv(S_N_inv)
    m_N = S_N @ (S_0_inv @ m_0 + beta * X.T @ y)
    
    return m_N, S_N

def prever_bayesiano(X_novo, m_N, S_N, beta=1.0):
    """Previsão com incerteza."""
    media = X_novo @ m_N
    variancia = 1/beta + np.sum((X_novo @ S_N) * X_novo, axis=1)
    return media, np.sqrt(variancia)

def log_evidencia(X, y, alpha, beta):
    """Log-marginal likelihood (evidência)."""
    n, d = X.shape
    m_N, S_N = regressao_bayesiana_linear(X, y, alpha, beta)
    
    E_mN = beta/2 * np.sum((y - X @ m_N)**2) + alpha/2 * m_N @ m_N
    log_ev = d/2 * np.log(alpha) + n/2 * np.log(beta) - E_mN
    log_ev -= 0.5 * np.linalg.slogdet(alpha * np.eye(d) + beta * X.T @ X)[1]
    log_ev -= n/2 * np.log(2 * np.pi)
    
    return log_ev

def intervalo_credibilidade(media, desvio, nivel=0.95):
    """Calcula intervalo de credibilidade."""
    z = stats.norm.ppf((1 + nivel) / 2)
    return media - z * desvio, media + z * desvio

def fator_bayes(log_ev1, log_ev2):
    """Fator de Bayes para comparação de modelos."""
    return np.exp(log_ev1 - log_ev2)

if __name__ == "__main__":
    print("=== Módulo 23: Regressão Bayesiana ===")
    np.random.seed(42)
    X = np.column_stack([np.ones(50), np.random.normal(0, 1, 50)])
    y = 2 + 3 * X[:, 1] + np.random.normal(0, 0.5, 50)
    m, S = regressao_bayesiana_linear(X, y)
    print(f"Posterior: β₀={m[0]:.2f}, β₁={m[1]:.2f}")
