# -*- coding: utf-8 -*-
"""
Módulo 05: Equações Diferenciais Estocásticas (SDEs) - Base
Autor: Luiz Tiago Wilcke

Implementação fundamental de processos estocásticos e métodos numéricos.
"""

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# PROCESSO DE WIENER (MOVIMENTO BROWNIANO)
# =============================================================================

def processo_wiener(n_passos, dt=1.0, n_trajetorias=1, semente=None):
    """
    Gera trajetórias do processo de Wiener (Movimento Browniano Padrão).
    
    dW(t) = ε√dt, onde ε ~ N(0,1)
    
    Parâmetros:
    -----------
    n_passos : int
        Número de passos temporais
    dt : float
        Incremento de tempo
    n_trajetorias : int
        Número de trajetórias a gerar
    semente : int
        Semente para reprodutibilidade
    
    Retorna:
    --------
    W : ndarray (n_trajetorias, n_passos+1)
        Trajetórias do processo de Wiener
    """
    if semente is not None:
        np.random.seed(semente)
    
    # Incrementos
    dW = np.random.normal(0, np.sqrt(dt), (n_trajetorias, n_passos))
    
    # W(0) = 0
    W = np.zeros((n_trajetorias, n_passos + 1))
    W[:, 1:] = np.cumsum(dW, axis=1)
    
    return W

def incrementos_wiener(n_passos, dt=1.0, n_trajetorias=1, semente=None):
    """
    Gera incrementos do processo de Wiener.
    dW ~ N(0, dt)
    """
    if semente is not None:
        np.random.seed(semente)
    
    return np.random.normal(0, np.sqrt(dt), (n_trajetorias, n_passos))

# =============================================================================
# MÉTODO DE EULER-MARUYAMA
# =============================================================================

def euler_maruyama(drift, difusao, x0, t, n_trajetorias=1, semente=None):
    """
    Método de Euler-Maruyama para resolver SDEs.
    
    dX(t) = μ(X,t)dt + σ(X,t)dW(t)
    
    Parâmetros:
    -----------
    drift : callable
        Função μ(X, t) - termo de drift
    difusao : callable
        Função σ(X, t) - termo de difusão
    x0 : float
        Condição inicial
    t : ndarray
        Vetor de tempos
    n_trajetorias : int
        Número de trajetórias
    semente : int
        Semente aleatória
    
    Retorna:
    --------
    X : ndarray (n_trajetorias, len(t))
        Trajetórias da solução
    """
    if semente is not None:
        np.random.seed(semente)
    
    n_passos = len(t) - 1
    dt = np.diff(t)
    
    X = np.zeros((n_trajetorias, len(t)))
    X[:, 0] = x0
    
    for i in range(n_passos):
        dW = np.random.normal(0, np.sqrt(dt[i]), n_trajetorias)
        X[:, i+1] = X[:, i] + drift(X[:, i], t[i]) * dt[i] + difusao(X[:, i], t[i]) * dW
    
    return X

def euler_maruyama_multidimensional(drift, difusao, x0, t, n_trajetorias=1, semente=None):
    """
    Euler-Maruyama para sistemas multidimensionais.
    
    dX⃗(t) = μ⃗(X⃗,t)dt + Σ(X⃗,t)dW⃗(t)
    """
    if semente is not None:
        np.random.seed(semente)
    
    d = len(x0)  # Dimensão
    n_passos = len(t) - 1
    dt = np.diff(t)
    
    X = np.zeros((n_trajetorias, len(t), d))
    X[:, 0, :] = x0
    
    for i in range(n_passos):
        dW = np.random.normal(0, np.sqrt(dt[i]), (n_trajetorias, d))
        X[:, i+1, :] = X[:, i, :] + drift(X[:, i, :], t[i]) * dt[i] + difusao(X[:, i, :], t[i]) * dW
    
    return X

# =============================================================================
# MÉTODO DE MILSTEIN
# =============================================================================

def milstein(drift, difusao, difusao_derivada, x0, t, n_trajetorias=1, semente=None):
    """
    Método de Milstein (ordem forte 1.0).
    
    X_{n+1} = X_n + μdt + σdW + 0.5σσ'((dW)² - dt)
    
    Parâmetros:
    -----------
    drift : callable
        Função μ(X, t)
    difusao : callable
        Função σ(X, t)
    difusao_derivada : callable
        Função σ'(X, t) = ∂σ/∂X
    """
    if semente is not None:
        np.random.seed(semente)
    
    n_passos = len(t) - 1
    dt = np.diff(t)
    
    X = np.zeros((n_trajetorias, len(t)))
    X[:, 0] = x0
    
    for i in range(n_passos):
        dW = np.random.normal(0, np.sqrt(dt[i]), n_trajetorias)
        
        mu = drift(X[:, i], t[i])
        sigma = difusao(X[:, i], t[i])
        sigma_prime = difusao_derivada(X[:, i], t[i])
        
        # Correção de Milstein
        correcao = 0.5 * sigma * sigma_prime * (dW**2 - dt[i])
        
        X[:, i+1] = X[:, i] + mu * dt[i] + sigma * dW + correcao
    
    return X

# =============================================================================
# MÉTODO DE RUNGE-KUTTA ESTOCÁSTICO
# =============================================================================

def runge_kutta_estocastico(drift, difusao, x0, t, n_trajetorias=1, semente=None):
    """
    Método de Runge-Kutta Estocástico de ordem 1.0.
    """
    if semente is not None:
        np.random.seed(semente)
    
    n_passos = len(t) - 1
    dt = np.diff(t)
    
    X = np.zeros((n_trajetorias, len(t)))
    X[:, 0] = x0
    
    for i in range(n_passos):
        dt_i = dt[i]
        sqrt_dt = np.sqrt(dt_i)
        
        dW = np.random.normal(0, sqrt_dt, n_trajetorias)
        
        # Estágio 1
        k1 = drift(X[:, i], t[i])
        g1 = difusao(X[:, i], t[i])
        
        # Estágio auxiliar
        X_aux = X[:, i] + k1 * dt_i + g1 * sqrt_dt
        
        # Estágio 2
        k2 = drift(X_aux, t[i] + dt_i)
        g2 = difusao(X_aux, t[i] + dt_i)
        
        # Atualização
        X[:, i+1] = X[:, i] + 0.5 * (k1 + k2) * dt_i + 0.5 * (g1 + g2) * dW
    
    return X

# =============================================================================
# INTEGRAL ESTOCÁSTICA DE ITÔ
# =============================================================================

def integral_ito(f, t, W):
    """
    Calcula a integral de Itô ∫f(t)dW(t).
    
    Usando aproximação de Riemann-Itô (ponto esquerdo).
    """
    n = len(t) - 1
    dW = np.diff(W)
    
    integral = 0
    for i in range(n):
        integral += f(t[i]) * dW[i]
    
    return integral

def integral_stratonovich(f, t, W):
    """
    Calcula a integral de Stratonovich ∫f(t)∘dW(t).
    
    Usando aproximação do ponto médio.
    """
    n = len(t) - 1
    dW = np.diff(W)
    
    integral = 0
    for i in range(n):
        t_meio = 0.5 * (t[i] + t[i+1])
        integral += f(t_meio) * dW[i]
    
    return integral

# =============================================================================
# FÓRMULA DE ITÔ
# =============================================================================

def lema_ito(f, df_dx, df_dt, d2f_dx2, X, t, sigma):
    """
    Aplica o Lema de Itô para calcular dY onde Y = f(X, t).
    
    dY = (∂f/∂t + μ∂f/∂X + 0.5σ²∂²f/∂X²)dt + σ∂f/∂X dW
    
    Retorna os coeficientes de drift e difusão de Y.
    """
    drift_Y = df_dt(X, t) + df_dx(X, t) * X + 0.5 * sigma**2 * d2f_dx2(X, t)
    difusao_Y = sigma * df_dx(X, t)
    
    return drift_Y, difusao_Y

# =============================================================================
# ESTATÍSTICAS DE PROCESSOS ESTOCÁSTICOS
# =============================================================================

def media_ensemble(trajetorias):
    """Calcula a média sobre as trajetórias (ensemble average)."""
    return np.mean(trajetorias, axis=0)

def variancia_ensemble(trajetorias):
    """Calcula a variância sobre as trajetórias."""
    return np.var(trajetorias, axis=0)

def desvio_padrao_ensemble(trajetorias):
    """Calcula o desvio padrão sobre as trajetórias."""
    return np.std(trajetorias, axis=0)

def intervalo_confianca_ensemble(trajetorias, alpha=0.05):
    """
    Calcula intervalos de confiança para as trajetórias.
    """
    media = media_ensemble(trajetorias)
    std = desvio_padrao_ensemble(trajetorias)
    n = trajetorias.shape[0]
    
    z = stats.norm.ppf(1 - alpha/2)
    erro = z * std / np.sqrt(n)
    
    return media - erro, media + erro

def percentis_ensemble(trajetorias, percentis=[5, 25, 50, 75, 95]):
    """
    Calcula percentis das trajetórias.
    """
    return {p: np.percentile(trajetorias, p, axis=0) for p in percentis}

# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def vetor_tempo(t_inicial, t_final, n_passos):
    """Gera vetor de tempo uniformemente espaçado."""
    return np.linspace(t_inicial, t_final, n_passos + 1)

def dt_de_tempo(t):
    """Calcula dt a partir do vetor de tempo."""
    return t[1] - t[0]

if __name__ == "__main__":
    print("=== Módulo 05: SDEs Base ===")
    
    # Teste: Processo de Wiener
    t = vetor_tempo(0, 1, 100)
    W = processo_wiener(100, dt=0.01, n_trajetorias=5, semente=42)
    print(f"Processo de Wiener gerado: {W.shape}")
    print(f"W(0) = {W[:, 0]}")
    print(f"W(T) média = {W[:, -1].mean():.4f}")
    
    # Teste: Euler-Maruyama simples
    def drift_teste(x, t):
        return 0.1 * x
    
    def difusao_teste(x, t):
        return 0.2 * x
    
    X = euler_maruyama(drift_teste, difusao_teste, 1.0, t, n_trajetorias=10, semente=42)
    print(f"\nEuler-Maruyama: X(0) = {X[:, 0].mean():.4f}, X(T) média = {X[:, -1].mean():.4f}")
