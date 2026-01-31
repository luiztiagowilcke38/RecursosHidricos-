# -*- coding: utf-8 -*-
"""
Módulo 31: Validação e Métricas
Autor: Luiz Tiago Wilcke

RMSE, MAE, NSE, validação cruzada.
"""

import numpy as np

def rmse(observado, previsto):
    """Root Mean Square Error."""
    return np.sqrt(np.mean((observado - previsto)**2))

def mae(observado, previsto):
    """Mean Absolute Error."""
    return np.mean(np.abs(observado - previsto))

def mape(observado, previsto):
    """Mean Absolute Percentage Error."""
    mask = observado != 0
    return 100 * np.mean(np.abs((observado[mask] - previsto[mask]) / observado[mask]))

def nash_sutcliffe(observado, previsto):
    """Nash-Sutcliffe Efficiency: NSE = 1 - Σ(O-P)²/Σ(O-Ō)²"""
    return 1 - np.sum((observado - previsto)**2) / np.sum((observado - np.mean(observado))**2)

def r_quadrado(observado, previsto):
    """Coeficiente de determinação R²."""
    correlacao = np.corrcoef(observado, previsto)[0, 1]
    return correlacao**2 if not np.isnan(correlacao) else 0

def pbias(observado, previsto):
    """Percent Bias: PBIAS = 100 * Σ(P-O)/Σ(O)"""
    return 100 * np.sum(previsto - observado) / np.sum(observado)

def kge(observado, previsto):
    """Kling-Gupta Efficiency."""
    r = np.corrcoef(observado, previsto)[0, 1]
    alpha = np.std(previsto) / np.std(observado)
    beta = np.mean(previsto) / np.mean(observado)
    return 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

def validacao_cruzada_kfold(dados, modelo_func, k=5, semente=None):
    """Validação cruzada k-fold."""
    if semente: np.random.seed(semente)
    
    n = len(dados)
    indices = np.random.permutation(n)
    tamanho_fold = n // k
    
    metricas = []
    
    for i in range(k):
        inicio = i * tamanho_fold
        fim = (i + 1) * tamanho_fold if i < k - 1 else n
        
        idx_teste = indices[inicio:fim]
        idx_treino = np.concatenate([indices[:inicio], indices[fim:]])
        
        treino = dados[idx_treino]
        teste = dados[idx_teste]
        
        previsao = modelo_func(treino, len(teste))
        metricas.append(rmse(teste, previsao))
    
    return {'media_rmse': np.mean(metricas), 'std_rmse': np.std(metricas)}

def metricas_completas(observado, previsto):
    """Calcula todas as métricas de validação."""
    return {
        'RMSE': rmse(observado, previsto),
        'MAE': mae(observado, previsto),
        'MAPE': mape(observado, previsto),
        'NSE': nash_sutcliffe(observado, previsto),
        'R²': r_quadrado(observado, previsto),
        'PBIAS': pbias(observado, previsto),
        'KGE': kge(observado, previsto)
    }

def classificar_modelo(nse):
    """Classifica qualidade do modelo pelo NSE."""
    if nse > 0.75: return 'Muito Bom'
    elif nse > 0.65: return 'Bom'
    elif nse > 0.50: return 'Satisfatório'
    else: return 'Insatisfatório'

if __name__ == "__main__":
    print("=== Módulo 31: Validação ===")
    np.random.seed(42)
    obs = np.random.normal(100, 15, 50)
    prev = obs + np.random.normal(0, 5, 50)
    metricas = metricas_completas(obs, prev)
    print(f"NSE: {metricas['NSE']:.3f} ({classificar_modelo(metricas['NSE'])})")
