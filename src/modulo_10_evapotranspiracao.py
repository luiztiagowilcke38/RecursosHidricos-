# -*- coding: utf-8 -*-
"""
Módulo 10: Evapotranspiração
Autor: Luiz Tiago Wilcke

Equação de Penman-Monteith para evapotranspiração de referência.
"""

import numpy as np

# Constantes
CALOR_LATENTE = 2.45  # MJ/kg
CONSTANTE_PSICROMETRICA = 0.067  # kPa/°C

def pressao_vapor_saturacao(temperatura):
    """Pressão de vapor de saturação: eₛ = 0.6108 * exp(17.27T / (T + 237.3))"""
    return 0.6108 * np.exp(17.27 * temperatura / (temperatura + 237.3))

def inclinacao_curva_vapor(temperatura):
    """Δ = 4098 * eₛ / (T + 237.3)²"""
    es = pressao_vapor_saturacao(temperatura)
    return 4098 * es / (temperatura + 237.3)**2

def evapotranspiracao_penman_monteith(Rn, G, temperatura, umidade_relativa, velocidade_vento):
    """
    Equação de Penman-Monteith (FAO-56):
    ET₀ = [0.408Δ(Rn-G) + γ(900/(T+273))u₂(eₛ-eₐ)] / [Δ + γ(1 + 0.34u₂)]
    
    Parâmetros:
    - Rn: radiação líquida (MJ/m²/dia)
    - G: fluxo de calor no solo (MJ/m²/dia)
    - temperatura: °C
    - umidade_relativa: % (0-100)
    - velocidade_vento: m/s
    
    Retorna: ET₀ em mm/dia
    """
    delta = inclinacao_curva_vapor(temperatura)
    gamma = CONSTANTE_PSICROMETRICA
    es = pressao_vapor_saturacao(temperatura)
    ea = es * umidade_relativa / 100  # Pressão de vapor real
    deficit_vapor = es - ea
    
    numerador = 0.408 * delta * (Rn - G) + gamma * (900 / (temperatura + 273)) * velocidade_vento * deficit_vapor
    denominador = delta + gamma * (1 + 0.34 * velocidade_vento)
    
    return numerador / denominador

def evapotranspiracao_hargreaves(T_min, T_max, T_media, Ra):
    """
    Método de Hargreaves-Samani (quando dados são limitados):
    ET₀ = 0.0023 * Ra * (T + 17.8) * √(T_max - T_min)
    
    Ra: radiação extraterrestre (mm/dia equivalente)
    """
    return 0.0023 * Ra * (T_media + 17.8) * np.sqrt(T_max - T_min)

def evapotranspiracao_thornthwaite(temperatura, latitude, mes):
    """
    Método de Thornthwaite para ET mensal.
    ET = 16 * (10T/I)^a * f(latitude, mês)
    """
    # Índice de calor anual simplificado
    I = 12 * (temperatura / 5)**1.514
    a = 6.75e-7 * I**3 - 7.71e-5 * I**2 + 1.79e-2 * I + 0.49
    
    ET_base = 16 * (10 * temperatura / I)**a
    
    # Fator de correção para duração do dia (simplificado)
    fator_dia = 1 + 0.1 * np.sin(2 * np.pi * (mes - 3) / 12) * np.sign(latitude)
    
    return ET_base * fator_dia

def gerar_serie_et(n_meses, regiao='sudeste', semente=None):
    """Gera série sintética de ET baseada em padrões regionais."""
    if semente: np.random.seed(semente)
    
    padroes = {
        'norte': [130, 120, 120, 125, 130, 135, 145, 155, 160, 155, 140, 135],
        'sudeste': [140, 130, 120, 100, 80, 70, 75, 90, 110, 130, 140, 145],
        'sul': [150, 140, 120, 90, 60, 50, 55, 70, 100, 130, 145, 155]
    }
    padrao = padroes.get(regiao, padroes['sudeste'])
    
    ET = []
    for t in range(n_meses):
        ET.append(max(0, np.random.normal(padrao[t % 12], padrao[t % 12] * 0.1)))
    return np.array(ET)

if __name__ == "__main__":
    print("=== Módulo 10: Evapotranspiração ===")
    ET0 = evapotranspiracao_penman_monteith(Rn=15, G=1, temperatura=25, umidade_relativa=60, velocidade_vento=2)
    print(f"ET₀ Penman-Monteith: {ET0:.2f} mm/dia")
