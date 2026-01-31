# -*- coding: utf-8 -*-
"""
Módulo 29: Cenários Climáticos
Autor: Luiz Tiago Wilcke

Projeções RCP para recursos hídricos.
"""

import numpy as np

CENARIOS_RCP = {
    'rcp26': {'nome': 'RCP 2.6', 'delta_temp_2050': 1.0, 'delta_precip': -0.05},
    'rcp45': {'nome': 'RCP 4.5', 'delta_temp_2050': 1.8, 'delta_precip': -0.10},
    'rcp60': {'nome': 'RCP 6.0', 'delta_temp_2050': 2.2, 'delta_precip': -0.12},
    'rcp85': {'nome': 'RCP 8.5', 'delta_temp_2050': 3.5, 'delta_precip': -0.20}
}

def projetar_temperatura(T_base, ano_base=2020, ano_alvo=2050, cenario='rcp45'):
    """Projeta temperatura para ano futuro."""
    params = CENARIOS_RCP[cenario]
    delta_ano = (ano_alvo - ano_base) / (2050 - ano_base)
    delta_T = params['delta_temp_2050'] * delta_ano
    return T_base + delta_T

def projetar_precipitacao(P_base, ano_base=2020, ano_alvo=2050, cenario='rcp45'):
    """Projeta precipitação considerando mudanças climáticas."""
    params = CENARIOS_RCP[cenario]
    delta_ano = (ano_alvo - ano_base) / (2050 - ano_base)
    fator = 1 + params['delta_precip'] * delta_ano
    return P_base * fator

def projetar_evapotranspiracao(ET_base, delta_temperatura):
    """Aumento de ET com temperatura (aprox. 3% por °C)."""
    return ET_base * (1 + 0.03 * delta_temperatura)

def gerar_cenarios_estocasticos(serie_base, n_cenarios=100, variabilidade=0.15, semente=None):
    """Gera cenários estocásticos com Monte Carlo."""
    if semente: np.random.seed(semente)
    
    n = len(serie_base)
    cenarios = np.zeros((n_cenarios, n))
    
    for i in range(n_cenarios):
        ruido = np.random.normal(1, variabilidade, n)
        cenarios[i] = serie_base * ruido
    
    return cenarios

def percentis_cenarios(cenarios, percentis=[5, 25, 50, 75, 95]):
    """Calcula percentis dos cenários."""
    return {p: np.percentile(cenarios, p, axis=0) for p in percentis}

def impacto_recursos_hidricos(delta_P_pct, delta_ET_pct):
    """Estima impacto na disponibilidade hídrica."""
    impacto = delta_P_pct - delta_ET_pct
    
    if impacto < -20: classificacao = 'Crítico'
    elif impacto < -10: classificacao = 'Severo'
    elif impacto < 0: classificacao = 'Moderado'
    else: classificacao = 'Favorável'
    
    return {'impacto_pct': impacto, 'classificacao': classificacao}

def simular_mudanca_climatica(P, ET, anos_projecao=30, cenario='rcp45'):
    """Simula impacto de mudanças climáticas."""
    params = CENARIOS_RCP[cenario]
    
    P_futuro = P * (1 + params['delta_precip'])
    delta_T = params['delta_temp_2050'] * anos_projecao / 30
    ET_futuro = ET * (1 + 0.03 * delta_T)
    
    return P_futuro, ET_futuro

if __name__ == "__main__":
    print("=== Módulo 29: Cenários Climáticos ===")
    for cenario in CENARIOS_RCP:
        T = projetar_temperatura(25, cenario=cenario)
        print(f"{CENARIOS_RCP[cenario]['nome']}: T2050 = {T:.1f}°C")
