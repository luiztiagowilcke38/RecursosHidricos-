# -*- coding: utf-8 -*-
"""
Módulo 30: Quantificação de Incertezas
Autor: Luiz Tiago Wilcke

Bootstrap, análise de sensibilidade e intervalos de confiança.
"""

import numpy as np
from scipy import stats

def bootstrap(dados, estatistica, n_bootstrap=1000, ic_nivel=0.95, semente=None):
    """Bootstrap para estimação de incerteza."""
    if semente: np.random.seed(semente)
    
    n = len(dados)
    estimativas = np.zeros(n_bootstrap)
    
    for i in range(n_bootstrap):
        amostra = np.random.choice(dados, size=n, replace=True)
        estimativas[i] = estatistica(amostra)
    
    alpha = 1 - ic_nivel
    ic_inferior = np.percentile(estimativas, 100 * alpha / 2)
    ic_superior = np.percentile(estimativas, 100 * (1 - alpha / 2))
    
    return {'media': np.mean(estimativas),
            'desvio': np.std(estimativas),
            'ic_inferior': ic_inferior,
            'ic_superior': ic_superior}

def monte_carlo(funcao, parametros_dist, n_sim=1000, semente=None):
    """Propagação de incerteza via Monte Carlo."""
    if semente: np.random.seed(semente)
    
    resultados = np.zeros(n_sim)
    
    for i in range(n_sim):
        params_amostra = {}
        for nome, (media, desvio) in parametros_dist.items():
            params_amostra[nome] = np.random.normal(media, desvio)
        resultados[i] = funcao(**params_amostra)
    
    return {'media': np.mean(resultados),
            'desvio': np.std(resultados),
            'percentis': {5: np.percentile(resultados, 5),
                         50: np.percentile(resultados, 50),
                         95: np.percentile(resultados, 95)}}

def analise_sensibilidade(funcao, parametros_base, fator_variacao=0.1):
    """Análise de sensibilidade local (derivadas parciais)."""
    resultado_base = funcao(**parametros_base)
    sensibilidades = {}
    
    for nome, valor in parametros_base.items():
        delta = valor * fator_variacao
        
        params_mais = parametros_base.copy()
        params_mais[nome] = valor + delta
        
        params_menos = parametros_base.copy()
        params_menos[nome] = valor - delta
        
        derivada = (funcao(**params_mais) - funcao(**params_menos)) / (2 * delta)
        elasticidade = derivada * valor / resultado_base if resultado_base != 0 else 0
        
        sensibilidades[nome] = {'derivada': derivada, 'elasticidade': elasticidade}
    
    return sensibilidades

def intervalo_confianca_media(dados, nivel=0.95):
    """Intervalo de confiança para a média."""
    n = len(dados)
    media = np.mean(dados)
    se = stats.sem(dados)
    
    t_critico = stats.t.ppf((1 + nivel) / 2, n - 1)
    margem = t_critico * se
    
    return (media - margem, media + margem)

def intervalo_predicao(modelo_residuos, y_pred, nivel=0.95):
    """Intervalo de predição."""
    n = len(modelo_residuos)
    rmse = np.sqrt(np.mean(modelo_residuos**2))
    
    t_critico = stats.t.ppf((1 + nivel) / 2, n - 2)
    margem = t_critico * rmse * np.sqrt(1 + 1/n)
    
    return y_pred - margem, y_pred + margem

def coeficiente_variacao(dados):
    """CV = σ/μ"""
    return np.std(dados) / np.mean(dados) if np.mean(dados) != 0 else np.inf

if __name__ == "__main__":
    print("=== Módulo 30: Incertezas ===")
    np.random.seed(42)
    dados = np.random.normal(100, 15, 100)
    result = bootstrap(dados, np.mean)
    print(f"IC 95%: [{result['ic_inferior']:.1f}, {result['ic_superior']:.1f}]")
