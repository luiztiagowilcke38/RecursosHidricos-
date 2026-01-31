# -*- coding: utf-8 -*-
"""
Módulo 20: VAR (Vetorial Autoregressivo)
Autor: Luiz Tiago Wilcke

Y_t = c + A₁Y_{t-1} + ... + A_pY_{t-p} + ε_t
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
import warnings
warnings.filterwarnings('ignore')

def ajustar_var(dados, max_lags=12, criterio='aic'):
    """Ajusta modelo VAR com seleção automática de ordem."""
    modelo = VAR(dados)
    resultado = modelo.fit(maxlags=max_lags, ic=criterio)
    return resultado

def prever_var(modelo_ajustado, passos=12):
    """Previsão do modelo VAR."""
    return modelo_ajustado.forecast(modelo_ajustado.endog[-modelo_ajustado.k_ar:], steps=passos)

def causalidade_granger(modelo_ajustado, variavel_causadora, variavel_causada):
    """Teste de causalidade de Granger."""
    resultado = modelo_ajustado.test_causality(variavel_causada, [variavel_causadora])
    return {'estatistica': resultado.test_statistic, 'p_valor': resultado.pvalue}

def funcao_resposta_impulso(modelo_ajustado, periodos=24):
    """Calcula funções de resposta a impulso."""
    return modelo_ajustado.irf(periodos)

def decomposicao_variancia(modelo_ajustado, periodos=24):
    """Decomposição da variância do erro de previsão."""
    return modelo_ajustado.fevd(periodos)

if __name__ == "__main__":
    print("=== Módulo 20: VAR ===")
    np.random.seed(42)
    dados = pd.DataFrame({'y1': np.cumsum(np.random.normal(0, 1, 100)),
                          'y2': np.cumsum(np.random.normal(0, 1, 100))})
    modelo = ajustar_var(dados, max_lags=5)
    print(f"Ordem selecionada: {modelo.k_ar}")
