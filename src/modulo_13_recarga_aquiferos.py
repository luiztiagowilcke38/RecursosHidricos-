# -*- coding: utf-8 -*-
"""
Módulo 13: Recarga de Aquíferos
Autor: Luiz Tiago Wilcke

Equação de difusão para fluxo em aquíferos e modelo de Theis.
"""

import numpy as np
from scipy.special import expi

def recarga_direta(precipitacao, evapotranspiracao, escoamento, coef_recarga=0.15):
    """
    Recarga direta: R = α(P - ET - Q)
    
    α: coeficiente de recarga (fração que infiltra até o aquífero)
    """
    excesso = np.maximum(precipitacao - evapotranspiracao - escoamento, 0)
    return coef_recarga * excesso

def equacao_boussinesq_1d(h, dx, T, S, R, dt):
    """
    Equação de Boussinesq linearizada (1D):
    S ∂h/∂t = T ∂²h/∂x² + R
    
    h: nível piezométrico
    T: transmissividade
    S: coeficiente de armazenamento
    R: recarga
    """
    n = len(h)
    h_novo = h.copy()
    
    alfa = T * dt / (S * dx**2)
    
    for i in range(1, n-1):
        h_novo[i] = h[i] + alfa * (h[i+1] - 2*h[i] + h[i-1]) + R * dt / S
    
    return h_novo

def solucao_theis(Q, T, S, r, t):
    """
    Solução de Theis para rebaixamento em aquífero confinado:
    s = Q/(4πT) * W(u)
    
    u = r²S/(4Tt)
    W(u) = -Ei(-u) (função de poço)
    """
    u = r**2 * S / (4 * T * t)
    W = -expi(-u)  # Função de poço
    s = Q / (4 * np.pi * T) * W
    return s

def nivel_aquifero_estocastico(n_meses, h0=50, theta=0.1, sigma=2, mu=50, dt=1, semente=None):
    """
    Modelo Ornstein-Uhlenbeck para nível de aquífero:
    dh = θ(μ - h)dt + σdW
    """
    if semente: np.random.seed(semente)
    
    h = np.zeros(n_meses)
    h[0] = h0
    
    for t in range(1, n_meses):
        # Sazonalidade da recarga
        sazonal = 5 * np.sin(2 * np.pi * t / 12)
        mu_t = mu + sazonal
        
        dW = np.random.normal(0, np.sqrt(dt))
        h[t] = h[t-1] + theta * (mu_t - h[t-1]) * dt + sigma * dW
    
    return h

def tempo_residencia(volume, vazao):
    """Tempo de residência: τ = V/Q"""
    return volume / vazao

def volume_armazenado(area, espessura, porosidade_efetiva):
    """Volume de água armazenado: V = A * b * n_e"""
    return area * espessura * porosidade_efetiva

def vazao_especifica(Q, area):
    """Vazão específica: q = Q/A"""
    return Q / area

if __name__ == "__main__":
    print("=== Módulo 13: Recarga de Aquíferos ===")
    h = nivel_aquifero_estocastico(120, semente=42)
    print(f"Nível médio: {np.mean(h):.1f} m, Variação: {np.std(h):.1f} m")
