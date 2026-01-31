# -*- coding: utf-8 -*-
"""
Módulo 11: Escoamento Superficial
Autor: Luiz Tiago Wilcke

Modelos de escoamento: SCS-CN, concentração e Saint-Venant simplificado.
"""

import numpy as np

def escoamento_scs_cn(precipitacao, CN, Ia_fator=0.2):
    """
    Método SCS-CN (Soil Conservation Service - Curve Number).
    
    Q = (P - Ia)² / (P - Ia + S)  se P > Ia
    Q = 0  se P ≤ Ia
    
    S = 25400/CN - 254 (mm)
    Ia = λS (abstração inicial, tipicamente λ=0.2)
    """
    S = 25400 / CN - 254  # Potencial máximo de retenção (mm)
    Ia = Ia_fator * S     # Abstração inicial
    
    Q = np.where(precipitacao > Ia,
                 (precipitacao - Ia)**2 / (precipitacao - Ia + S),
                 0)
    return Q

def tempo_concentracao_kirpich(L, H):
    """
    Tempo de concentração (Kirpich):
    tc = 0.0195 * L^0.77 * S^(-0.385)
    
    L: comprimento do talvegue (m)
    H: desnível (m)
    S = H/L: declividade
    """
    S = H / L
    return 0.0195 * L**0.77 * S**(-0.385)  # minutos

def hidrograma_unitario_triangular(Q_pico, tp, tb):
    """
    Hidrograma Unitário Triangular.
    tp: tempo ao pico
    tb: tempo de base (tb ≈ 2.67 * tp)
    """
    t = np.linspace(0, tb, 100)
    Q = np.where(t <= tp,
                 Q_pico * t / tp,
                 Q_pico * (tb - t) / (tb - tp))
    return t, np.maximum(Q, 0)

def coeficiente_escoamento(uso_solo, tipo_solo):
    """
    Coeficiente de escoamento C para método racional.
    Q = C * i * A
    """
    tabela = {
        ('urbano', 'impermeável'): 0.90,
        ('urbano', 'permeável'): 0.50,
        ('agricola', 'argiloso'): 0.45,
        ('agricola', 'arenoso'): 0.25,
        ('floresta', 'argiloso'): 0.30,
        ('floresta', 'arenoso'): 0.15,
        ('pastagem', 'argiloso'): 0.40,
        ('pastagem', 'arenoso'): 0.20
    }
    return tabela.get((uso_solo, tipo_solo), 0.35)

def vazao_manning(A, R, S, n=0.035):
    """
    Equação de Manning: Q = (1/n) * A * R^(2/3) * S^(1/2)
    
    A: área da seção (m²)
    R: raio hidráulico (m)
    S: declividade (m/m)
    n: coeficiente de rugosidade de Manning
    """
    return (1/n) * A * R**(2/3) * S**0.5

def propagacao_muskingum(Q_entrada, K, x, dt, n_passos):
    """
    Método de Muskingum para propagação de cheias.
    S = K[xI + (1-x)Q]
    """
    C1 = (dt - 2*K*x) / (2*K*(1-x) + dt)
    C2 = (dt + 2*K*x) / (2*K*(1-x) + dt)
    C3 = (2*K*(1-x) - dt) / (2*K*(1-x) + dt)
    
    Q = np.zeros(n_passos)
    Q[0] = Q_entrada[0] if hasattr(Q_entrada, '__len__') else Q_entrada
    
    for t in range(1, n_passos):
        I1 = Q_entrada[t] if hasattr(Q_entrada, '__len__') else Q_entrada
        I0 = Q_entrada[t-1] if hasattr(Q_entrada, '__len__') else Q_entrada
        Q[t] = C1*I1 + C2*I0 + C3*Q[t-1]
    
    return Q

if __name__ == "__main__":
    print("=== Módulo 11: Escoamento Superficial ===")
    Q = escoamento_scs_cn(precipitacao=50, CN=75)
    print(f"Escoamento SCS-CN (P=50mm, CN=75): {Q:.2f} mm")
