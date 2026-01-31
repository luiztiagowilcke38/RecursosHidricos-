# -*- coding: utf-8 -*-
"""
Módulo 12: Infiltração
Autor: Luiz Tiago Wilcke

Modelos de Horton e Green-Ampt para infiltração.
"""

import numpy as np
from scipy.optimize import fsolve

def infiltracao_horton(t, f0, fc, k):
    """
    Modelo de Horton:
    f(t) = fc + (f0 - fc) * exp(-kt)
    
    f0: capacidade de infiltração inicial (mm/h)
    fc: capacidade de infiltração final (mm/h)
    k: constante de decaimento (1/h)
    """
    return fc + (f0 - fc) * np.exp(-k * t)

def infiltracao_acumulada_horton(t, f0, fc, k):
    """
    Infiltração acumulada pelo modelo de Horton:
    F(t) = fc*t + (f0 - fc)/k * (1 - exp(-kt))
    """
    return fc * t + (f0 - fc) / k * (1 - np.exp(-k * t))

def infiltracao_green_ampt(t, Ks, psi, delta_theta, F_inicial=0):
    """
    Modelo de Green-Ampt (solução implícita):
    F(t) = Ks*t + ψΔθ*ln(1 + F(t)/(ψΔθ))
    
    Ks: condutividade hidráulica saturada (mm/h)
    ψ: sucção matricial na frente de umedecimento (mm)
    Δθ: variação de umidade
    """
    psi_theta = psi * delta_theta
    
    def equacao(F):
        return F - Ks * t - psi_theta * np.log(1 + F / psi_theta) - F_inicial
    
    F = fsolve(equacao, Ks * t + F_inicial)[0]
    return max(0, F)

def taxa_infiltracao_green_ampt(F, Ks, psi, delta_theta):
    """
    Taxa de infiltração Green-Ampt:
    f = Ks * (1 + ψΔθ/F)
    """
    psi_theta = psi * delta_theta
    if F <= 0:
        return float('inf')
    return Ks * (1 + psi_theta / F)

def capacidade_campo(textura):
    """Retorna capacidade de campo aproximada por textura."""
    valores = {
        'arenoso': 0.10, 'franco_arenoso': 0.18, 'franco': 0.27,
        'franco_argiloso': 0.32, 'argiloso': 0.40
    }
    return valores.get(textura, 0.25)

def ponto_murcha(textura):
    """Retorna ponto de murcha permanente por textura."""
    valores = {
        'arenoso': 0.05, 'franco_arenoso': 0.08, 'franco': 0.12,
        'franco_argiloso': 0.18, 'argiloso': 0.25
    }
    return valores.get(textura, 0.15)

def condutividade_hidraulica(textura):
    """Condutividade hidráulica saturada (mm/h) por textura."""
    valores = {
        'arenoso': 120, 'franco_arenoso': 30, 'franco': 12,
        'franco_argiloso': 6, 'argiloso': 2
    }
    return valores.get(textura, 10)

def simular_infiltracao(precipitacao, dt, modelo='horton', **params):
    """
    Simula infiltração ao longo do tempo.
    Retorna infiltração e excesso (escoamento).
    """
    n = len(precipitacao)
    infiltracao = np.zeros(n)
    excesso = np.zeros(n)
    
    if modelo == 'horton':
        f0 = params.get('f0', 50)
        fc = params.get('fc', 10)
        k = params.get('k', 2)
        
        for t in range(n):
            f = infiltracao_horton(t * dt, f0, fc, k)
            infiltracao[t] = min(precipitacao[t], f * dt)
            excesso[t] = precipitacao[t] - infiltracao[t]
    
    return infiltracao, excesso

if __name__ == "__main__":
    print("=== Módulo 12: Infiltração ===")
    f = infiltracao_horton(t=1, f0=50, fc=10, k=2)
    print(f"Infiltração Horton (t=1h): {f:.2f} mm/h")
