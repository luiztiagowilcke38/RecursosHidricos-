# -*- coding: utf-8 -*-
"""
Módulo 28: Disponibilidade Hídrica
Autor: Luiz Tiago Wilcke

Q7,10 e curvas de permanência.
"""

import numpy as np
from scipy import stats

def curva_permanencia(vazoes):
    """Calcula curva de permanência."""
    n = len(vazoes)
    ordenadas = np.sort(vazoes)[::-1]
    permanencia = np.arange(1, n+1) / n * 100
    return permanencia, ordenadas

def q_permanencia(vazoes, percentil=95):
    """Vazão com permanência de X%."""
    perm, q = curva_permanencia(vazoes)
    idx = np.argmin(np.abs(perm - percentil))
    return q[idx]

def q7(vazoes_diarias, janela=7):
    """Calcula mínimas de 7 dias."""
    import pandas as pd
    media_movel = pd.Series(vazoes_diarias).rolling(window=janela).mean()
    # Mínimo anual
    return media_movel.min()

def q7_10(minimos_q7_anuais):
    """Q7,10: mínima 7 dias com TR=10 anos."""
    # Ajuste Log-normal
    log_q = np.log(minimos_q7_anuais)
    media_log = np.mean(log_q)
    std_log = np.std(log_q)
    
    # Quantil 10% (TR=10)
    z = stats.norm.ppf(0.1)
    return np.exp(media_log + z * std_log)

def vazao_outorgavel(q7_10, fator=0.5):
    """Vazão outorgável (tipicamente 50% do Q7,10)."""
    return q7_10 * fator

def indice_disponibilidade(demanda, disponibilidade):
    """Índice de disponibilidade hídrica."""
    return disponibilidade / demanda if demanda > 0 else np.inf

def classificar_disponibilidade(indice):
    """Classifica situação hídrica."""
    if indice >= 2.0: return 'Excelente'
    elif indice >= 1.5: return 'Confortável'
    elif indice >= 1.0: return 'Preocupante'
    elif indice >= 0.5: return 'Crítica'
    else: return 'Muito Crítica'

def balanco_oferta_demanda(oferta_m3_s, demanda_m3_s):
    """Balanço entre oferta e demanda."""
    return {'oferta': oferta_m3_s,
            'demanda': demanda_m3_s,
            'saldo': oferta_m3_s - demanda_m3_s,
            'situacao': 'Superávit' if oferta_m3_s > demanda_m3_s else 'Déficit'}

def regularizacao_reservatorio(vazoes, volume_util, vazao_regularizada):
    """Simula regularização de vazões por reservatório."""
    n = len(vazoes)
    armazenamento = np.zeros(n)
    vertimento = np.zeros(n)
    vazao_liberada = np.zeros(n)
    
    armazenamento[0] = volume_util * 0.5
    
    for t in range(1, n):
        entrada = vazoes[t]
        demanda = vazao_regularizada
        
        armazenamento[t] = armazenamento[t-1] + entrada
        
        if armazenamento[t] > volume_util:
            vertimento[t] = armazenamento[t] - volume_util
            armazenamento[t] = volume_util
        
        if armazenamento[t] >= demanda:
            vazao_liberada[t] = demanda
            armazenamento[t] -= demanda
        else:
            vazao_liberada[t] = armazenamento[t]
            armazenamento[t] = 0
    
    return armazenamento, vazao_liberada, vertimento

if __name__ == "__main__":
    print("=== Módulo 28: Disponibilidade Hídrica ===")
    np.random.seed(42)
    vazoes = np.random.lognormal(5, 0.5, 365*10)
    q95 = q_permanencia(vazoes, 95)
    print(f"Q95: {q95:.1f} m³/s")
