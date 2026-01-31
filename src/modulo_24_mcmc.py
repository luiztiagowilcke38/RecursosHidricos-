# -*- coding: utf-8 -*-
"""
Módulo 24: MCMC (Monte Carlo Markov Chain)
Autor: Luiz Tiago Wilcke

Algoritmo Metropolis-Hastings para amostragem de distribuições posteriores.
"""

import numpy as np

def metropolis_hastings(log_posterior, inicial, n_amostras, sigma_proposta=1.0, semente=None):
    """
    Algoritmo Metropolis-Hastings.
    
    log_posterior: função que retorna log(p(θ|dados))
    inicial: ponto inicial
    n_amostras: número de amostras
    sigma_proposta: desvio padrão da proposta (random walk)
    """
    if semente: np.random.seed(semente)
    
    d = len(inicial) if hasattr(inicial, '__len__') else 1
    amostras = np.zeros((n_amostras, d))
    aceitos = 0
    
    theta_atual = np.atleast_1d(inicial)
    log_p_atual = log_posterior(theta_atual)
    
    for i in range(n_amostras):
        # Proposta (random walk)
        theta_proposto = theta_atual + np.random.normal(0, sigma_proposta, d)
        log_p_proposto = log_posterior(theta_proposto)
        
        # Razão de aceitação
        log_alpha = log_p_proposto - log_p_atual
        
        # Aceitar/rejeitar
        if np.log(np.random.uniform()) < log_alpha:
            theta_atual = theta_proposto
            log_p_atual = log_p_proposto
            aceitos += 1
        
        amostras[i] = theta_atual
    
    taxa_aceitacao = aceitos / n_amostras
    return amostras, taxa_aceitacao

def gibbs_sampling(condicionais, inicial, n_amostras, semente=None):
    """
    Amostragem de Gibbs.
    
    condicionais: lista de funções p(θᵢ|θ₋ᵢ)
    """
    if semente: np.random.seed(semente)
    
    d = len(inicial)
    amostras = np.zeros((n_amostras, d))
    theta = np.array(inicial)
    
    for i in range(n_amostras):
        for j in range(d):
            theta[j] = condicionais[j](theta)
        amostras[i] = theta.copy()
    
    return amostras

def diagnostico_gelman_rubin(cadeias):
    """
    Estatística R̂ de Gelman-Rubin.
    Convergência: R̂ < 1.1
    """
    m = len(cadeias)  # Número de cadeias
    n = len(cadeias[0])  # Comprimento de cada cadeia
    
    medias_cadeias = [np.mean(c) for c in cadeias]
    variancias_cadeias = [np.var(c, ddof=1) for c in cadeias]
    
    media_geral = np.mean(medias_cadeias)
    B = n / (m - 1) * np.sum((np.array(medias_cadeias) - media_geral)**2)
    W = np.mean(variancias_cadeias)
    
    var_theta = (n - 1) / n * W + 1/n * B
    R_hat = np.sqrt(var_theta / W)
    
    return R_hat

def remover_burn_in(amostras, fracao=0.25):
    """Remove período de burn-in das amostras."""
    n_burn = int(len(amostras) * fracao)
    return amostras[n_burn:]

def intervalo_hpd(amostras, nivel=0.95):
    """Highest Posterior Density interval."""
    amostras_ord = np.sort(amostras)
    n = len(amostras_ord)
    n_int = int(np.floor(nivel * n))
    
    larguras = amostras_ord[n_int:] - amostras_ord[:n-n_int]
    idx = np.argmin(larguras)
    
    return amostras_ord[idx], amostras_ord[idx + n_int]

def autocorrelacao_amostras(amostras, max_lag=100):
    """Autocorrelação das amostras MCMC."""
    n = len(amostras)
    media = np.mean(amostras)
    var = np.var(amostras)
    
    acf = np.zeros(max_lag)
    for k in range(max_lag):
        acf[k] = np.sum((amostras[:n-k] - media) * (amostras[k:] - media)) / ((n-k) * var)
    
    return acf

if __name__ == "__main__":
    print("=== Módulo 24: MCMC ===")
    
    def log_normal(x):
        return -0.5 * np.sum(x**2)
    
    amostras, taxa = metropolis_hastings(log_normal, [0], 10000, semente=42)
    print(f"Taxa de aceitação: {taxa:.2%}")
    print(f"Média: {np.mean(amostras):.3f}, Std: {np.std(amostras):.3f}")
