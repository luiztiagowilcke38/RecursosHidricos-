# -*- coding: utf-8 -*-
"""
Módulo 14: Balanço Hídrico
Autor: Luiz Tiago Wilcke

Equação fundamental: P - ET - Q - ΔS = 0
"""

import numpy as np
import pandas as pd

def balanco_hidrico_simples(precipitacao, evapotranspiracao, escoamento):
    """
    Balanço hídrico simplificado:
    ΔS = P - ET - Q
    """
    return precipitacao - evapotranspiracao - escoamento

def balanco_hidrico_completo(P, ET, Q_superficial, Q_subterraneo, delta_S_superficial, delta_S_subterraneo):
    """
    Balanço hídrico completo:
    P - ET - Q_sup - Q_sub - ΔS_sup - ΔS_sub = erro
    """
    erro = P - ET - Q_superficial - Q_subterraneo - delta_S_superficial - delta_S_subterraneo
    return erro

def armazenamento_solo(capacidade, armazenamento_atual, entrada, saida):
    """
    Atualiza o armazenamento de água no solo.
    S(t+1) = min(Smax, max(0, S(t) + entrada - saida))
    """
    novo = armazenamento_atual + entrada - saida
    return np.clip(novo, 0, capacidade)

def deficit_hidrico(precipitacao, evapotranspiracao_potencial, capacidade_agua=100):
    """
    Calcula déficit hídrico mensal usando método de Thornthwaite-Mather.
    """
    n = len(precipitacao)
    armazenamento = np.zeros(n)
    ET_real = np.zeros(n)
    deficit = np.zeros(n)
    excesso = np.zeros(n)
    
    armazenamento[0] = capacidade_agua
    
    for t in range(n):
        P_menos_ET = precipitacao[t] - evapotranspiracao_potencial[t]
        
        if P_menos_ET >= 0:
            # Excesso de água
            armazenamento[t] = min(capacidade_agua, armazenamento[t-1] + P_menos_ET) if t > 0 else min(capacidade_agua, armazenamento[0] + P_menos_ET)
            ET_real[t] = evapotranspiracao_potencial[t]
            excesso[t] = max(0, armazenamento[t-1] + P_menos_ET - capacidade_agua) if t > 0 else 0
        else:
            # Déficit de água
            S_anterior = armazenamento[t-1] if t > 0 else armazenamento[0]
            fator = np.exp(P_menos_ET / capacidade_agua)
            armazenamento[t] = S_anterior * fator
            ET_real[t] = precipitacao[t] + (S_anterior - armazenamento[t])
            deficit[t] = evapotranspiracao_potencial[t] - ET_real[t]
    
    return {
        'armazenamento': armazenamento,
        'et_real': ET_real,
        'deficit': deficit,
        'excesso': excesso
    }

def indice_aridez(precipitacao_anual, evapotranspiracao_potencial_anual):
    """
    Índice de Aridez (UNEP):
    IA = P / ETP
    < 0.05: Hiperárido
    0.05-0.20: Árido
    0.20-0.50: Semiárido
    0.50-0.65: Subúmido seco
    > 0.65: Úmido
    """
    return precipitacao_anual / evapotranspiracao_potencial_anual

def classificar_aridez(indice):
    """Classifica o clima baseado no índice de aridez."""
    if indice < 0.05: return 'Hiperárido'
    elif indice < 0.20: return 'Árido'
    elif indice < 0.50: return 'Semiárido'
    elif indice < 0.65: return 'Subúmido seco'
    else: return 'Úmido'

def simular_balanco_mensal(P, ET_pot, capacidade=100, n_meses=120, semente=None):
    """Simula balanço hídrico mensal com dados."""
    resultado = deficit_hidrico(P, ET_pot, capacidade)
    
    df = pd.DataFrame({
        'precipitacao_mm': P,
        'et_potencial_mm': ET_pot,
        'et_real_mm': resultado['et_real'],
        'armazenamento_mm': resultado['armazenamento'],
        'deficit_mm': resultado['deficit'],
        'excesso_mm': resultado['excesso']
    })
    
    return df

if __name__ == "__main__":
    print("=== Módulo 14: Balanço Hídrico ===")
    P = np.array([200, 180, 150, 80, 50, 30, 20, 30, 50, 100, 150, 200])
    ET = np.array([140, 130, 120, 100, 80, 70, 75, 90, 110, 130, 140, 145])
    resultado = deficit_hidrico(P, ET)
    print(f"Déficit máximo: {np.max(resultado['deficit']):.1f} mm")
