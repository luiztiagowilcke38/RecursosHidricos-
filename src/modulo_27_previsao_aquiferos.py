# -*- coding: utf-8 -*-
"""
Módulo 27: Previsão de Aquíferos
Autor: Luiz Tiago Wilcke

Modelos para níveis piezométricos e Theis.
"""

import numpy as np
from scipy.special import expi

def modelo_nivel_aquifero(n_meses, h0=50, recarga_media=10, extracao_media=5, 
                          S=0.15, A=1000, semente=None):
    """
    Modelo simplificado de nível de aquífero.
    Δh = (R - Q) / (S * A)
    """
    if semente: np.random.seed(semente)
    
    h = np.zeros(n_meses)
    h[0] = h0
    
    for t in range(1, n_meses):
        # Variação sazonal
        recarga = recarga_media * (1 + 0.5 * np.sin(2 * np.pi * t / 12))
        recarga += np.random.normal(0, recarga_media * 0.2)
        
        extracao = extracao_media * (1 + 0.3 * np.sin(2 * np.pi * (t-6) / 12))
        
        dh = (recarga - extracao) / (S * A)
        h[t] = h[t-1] + dh
    
    return h

def solucao_theis(Q, T, S, r, t):
    """
    Rebaixamento de Theis para aquífero confinado.
    s = Q/(4πT) * W(u)
    u = r²S/(4Tt)
    """
    u = r**2 * S / (4 * T * t)
    W = -expi(-u)  # Função de poço
    return Q / (4 * np.pi * T) * W

def recuperacao_theis(Q, T, S, r, t, t_bombeamento):
    """Recuperação após bombeamento."""
    s_bombeamento = solucao_theis(Q, T, S, r, t)
    s_recuperado = solucao_theis(Q, T, S, r, t - t_bombeamento)
    return s_bombeamento - s_recuperado

def previsao_nivel_ou(h_atual, horizonte, theta=0.1, mu=50, sigma=2, n_sim=100, semente=None):
    """Previsão de nível usando Ornstein-Uhlenbeck."""
    if semente: np.random.seed(semente)
    
    trajetorias = np.zeros((n_sim, horizonte + 1))
    trajetorias[:, 0] = h_atual
    
    for sim in range(n_sim):
        for t in range(horizonte):
            sazonal = 3 * np.sin(2 * np.pi * t / 12)
            dW = np.random.normal(0, 1)
            trajetorias[sim, t+1] = trajetorias[sim, t] + theta * (mu + sazonal - trajetorias[sim, t]) + sigma * dW
    
    return {
        'media': np.mean(trajetorias, axis=0),
        'ic_05': np.percentile(trajetorias, 5, axis=0),
        'ic_95': np.percentile(trajetorias, 95, axis=0)
    }

def volume_armazenado(area_km2, espessura_m, porosidade_efetiva):
    """Volume de água armazenado no aquífero (km³)."""
    return area_km2 * espessura_m / 1000 * porosidade_efetiva

def tempo_residencia(volume, vazao_base):
    """Tempo de residência médio (anos)."""
    return volume / vazao_base

if __name__ == "__main__":
    print("=== Módulo 27: Previsão de Aquíferos ===")
    h = modelo_nivel_aquifero(120, semente=42)
    print(f"Nível médio: {np.mean(h):.1f} m, Variação: {np.std(h):.1f} m")
