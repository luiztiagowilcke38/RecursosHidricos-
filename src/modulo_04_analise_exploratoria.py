# -*- coding: utf-8 -*-
"""
Módulo 04: Análise Exploratória
Autor: Luiz Tiago Wilcke

Estatísticas descritivas, testes de normalidade e análise de correlação.
"""

import numpy as np
import pandas as pd
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# ESTATÍSTICAS DESCRITIVAS
# =============================================================================

def estatisticas_descritivas(serie, nome='variavel'):
    """
    Calcula estatísticas descritivas completas de uma série.
    """
    estatisticas = {
        'variavel': nome,
        'contagem': len(serie),
        'faltantes': serie.isna().sum(),
        'media': serie.mean(),
        'mediana': serie.median(),
        'moda': serie.mode().iloc[0] if len(serie.mode()) > 0 else np.nan,
        'variancia': serie.var(),
        'desvio_padrao': serie.std(),
        'minimo': serie.min(),
        'maximo': serie.max(),
        'amplitude': serie.max() - serie.min(),
        'q1': serie.quantile(0.25),
        'q3': serie.quantile(0.75),
        'iqr': serie.quantile(0.75) - serie.quantile(0.25),
        'assimetria': float(stats.skew(serie.dropna())),
        'curtose': float(stats.kurtosis(serie.dropna())),
        'coef_variacao': serie.std() / serie.mean() if serie.mean() != 0 else np.nan
    }
    
    return estatisticas

def resumo_estatistico(dados, colunas=None):
    """
    Gera resumo estatístico para múltiplas colunas.
    """
    if colunas is None:
        colunas = dados.select_dtypes(include=[np.number]).columns
    
    resumos = []
    for coluna in colunas:
        if coluna in dados.columns:
            resumos.append(estatisticas_descritivas(dados[coluna], coluna))
    
    return pd.DataFrame(resumos)

# =============================================================================
# TESTES DE NORMALIDADE
# =============================================================================

def teste_shapiro_wilk(serie, alpha=0.05):
    """
    Teste de Shapiro-Wilk para normalidade.
    H0: A distribuição é normal.
    """
    serie_limpa = serie.dropna()
    
    # Shapiro-Wilk funciona melhor com n <= 5000
    if len(serie_limpa) > 5000:
        serie_limpa = serie_limpa.sample(5000, random_state=42)
    
    estatistica, p_valor = stats.shapiro(serie_limpa)
    
    return {
        'teste': 'Shapiro-Wilk',
        'estatistica': estatistica,
        'p_valor': p_valor,
        'alpha': alpha,
        'normal': p_valor > alpha,
        'interpretacao': 'Distribuição Normal' if p_valor > alpha else 'Distribuição Não-Normal'
    }

def teste_kolmogorov_smirnov(serie, alpha=0.05):
    """
    Teste de Kolmogorov-Smirnov para normalidade.
    H0: A distribuição é normal.
    """
    serie_limpa = serie.dropna()
    
    # Padroniza para comparar com N(0,1)
    serie_padronizada = (serie_limpa - serie_limpa.mean()) / serie_limpa.std()
    
    estatistica, p_valor = stats.kstest(serie_padronizada, 'norm')
    
    return {
        'teste': 'Kolmogorov-Smirnov',
        'estatistica': estatistica,
        'p_valor': p_valor,
        'alpha': alpha,
        'normal': p_valor > alpha,
        'interpretacao': 'Distribuição Normal' if p_valor > alpha else 'Distribuição Não-Normal'
    }

def teste_anderson_darling(serie):
    """
    Teste de Anderson-Darling para normalidade.
    """
    serie_limpa = serie.dropna()
    resultado = stats.anderson(serie_limpa, dist='norm')
    
    # Usar nível de significância de 5%
    nivel_critico = resultado.critical_values[2]  # 5%
    
    return {
        'teste': 'Anderson-Darling',
        'estatistica': resultado.statistic,
        'valor_critico_5pct': nivel_critico,
        'normal': resultado.statistic < nivel_critico,
        'interpretacao': 'Distribuição Normal' if resultado.statistic < nivel_critico else 'Distribuição Não-Normal'
    }

def teste_dagostino_pearson(serie, alpha=0.05):
    """
    Teste de D'Agostino-Pearson para normalidade.
    Combina assimetria e curtose.
    """
    serie_limpa = serie.dropna()
    
    if len(serie_limpa) < 20:
        return {
            'teste': "D'Agostino-Pearson",
            'estatistica': np.nan,
            'p_valor': np.nan,
            'interpretacao': 'Amostra muito pequena (n < 20)'
        }
    
    estatistica, p_valor = stats.normaltest(serie_limpa)
    
    return {
        'teste': "D'Agostino-Pearson",
        'estatistica': estatistica,
        'p_valor': p_valor,
        'alpha': alpha,
        'normal': p_valor > alpha,
        'interpretacao': 'Distribuição Normal' if p_valor > alpha else 'Distribuição Não-Normal'
    }

def todos_testes_normalidade(serie, alpha=0.05):
    """
    Executa todos os testes de normalidade disponíveis.
    """
    resultados = [
        teste_shapiro_wilk(serie, alpha),
        teste_kolmogorov_smirnov(serie, alpha),
        teste_anderson_darling(serie),
        teste_dagostino_pearson(serie, alpha)
    ]
    
    return pd.DataFrame(resultados)

# =============================================================================
# ANÁLISE DE CORRELAÇÃO
# =============================================================================

def correlacao_pearson(serie1, serie2):
    """
    Calcula correlação de Pearson.
    Mede a relação linear entre duas variáveis.
    """
    mask = serie1.notna() & serie2.notna()
    corr, p_valor = stats.pearsonr(serie1[mask], serie2[mask])
    
    return {
        'tipo': 'Pearson',
        'correlacao': corr,
        'p_valor': p_valor,
        'significativo_5pct': p_valor < 0.05
    }

def correlacao_spearman(serie1, serie2):
    """
    Calcula correlação de Spearman.
    Mede a relação monotônica entre duas variáveis.
    """
    mask = serie1.notna() & serie2.notna()
    corr, p_valor = stats.spearmanr(serie1[mask], serie2[mask])
    
    return {
        'tipo': 'Spearman',
        'correlacao': corr,
        'p_valor': p_valor,
        'significativo_5pct': p_valor < 0.05
    }

def correlacao_kendall(serie1, serie2):
    """
    Calcula correlação de Kendall Tau.
    Mais robusto para amostras pequenas.
    """
    mask = serie1.notna() & serie2.notna()
    corr, p_valor = stats.kendalltau(serie1[mask], serie2[mask])
    
    return {
        'tipo': 'Kendall',
        'correlacao': corr,
        'p_valor': p_valor,
        'significativo_5pct': p_valor < 0.05
    }

def matriz_correlacao(dados, metodo='pearson'):
    """
    Calcula matriz de correlação.
    """
    colunas_numericas = dados.select_dtypes(include=[np.number]).columns
    return dados[colunas_numericas].corr(method=metodo)

def correlacoes_significativas(dados, alpha=0.05):
    """
    Identifica correlações estatisticamente significativas.
    """
    colunas = dados.select_dtypes(include=[np.number]).columns
    resultados = []
    
    for i, col1 in enumerate(colunas):
        for col2 in colunas[i+1:]:
            corr_pearson = correlacao_pearson(dados[col1], dados[col2])
            
            if corr_pearson['significativo_5pct']:
                resultados.append({
                    'variavel_1': col1,
                    'variavel_2': col2,
                    'correlacao': corr_pearson['correlacao'],
                    'p_valor': corr_pearson['p_valor'],
                    'forca': classificar_correlacao(corr_pearson['correlacao'])
                })
    
    return pd.DataFrame(resultados)

def classificar_correlacao(r):
    """
    Classifica a força da correlação.
    """
    r_abs = abs(r)
    
    if r_abs < 0.1:
        return 'Desprezível'
    elif r_abs < 0.3:
        return 'Fraca'
    elif r_abs < 0.5:
        return 'Moderada'
    elif r_abs < 0.7:
        return 'Forte'
    else:
        return 'Muito Forte'

# =============================================================================
# TESTES DE ESTACIONARIEDADE
# =============================================================================

def teste_adf(serie, maxlag=None):
    """
    Teste Augmented Dickey-Fuller para estacionariedade.
    H0: A série tem raiz unitária (não estacionária).
    """
    from statsmodels.tsa.stattools import adfuller
    
    serie_limpa = serie.dropna()
    resultado = adfuller(serie_limpa, maxlag=maxlag, autolag='AIC')
    
    return {
        'teste': 'ADF',
        'estatistica': resultado[0],
        'p_valor': resultado[1],
        'lags_usados': resultado[2],
        'observacoes': resultado[3],
        'valores_criticos': resultado[4],
        'estacionaria': resultado[1] < 0.05,
        'interpretacao': 'Estacionária' if resultado[1] < 0.05 else 'Não-Estacionária'
    }

def teste_kpss(serie):
    """
    Teste KPSS para estacionariedade.
    H0: A série é estacionária.
    """
    from statsmodels.tsa.stattools import kpss
    
    serie_limpa = serie.dropna()
    resultado = kpss(serie_limpa, regression='c', nlags='auto')
    
    return {
        'teste': 'KPSS',
        'estatistica': resultado[0],
        'p_valor': resultado[1],
        'lags_usados': resultado[2],
        'valores_criticos': resultado[3],
        'estacionaria': resultado[1] > 0.05,
        'interpretacao': 'Estacionária' if resultado[1] > 0.05 else 'Não-Estacionária'
    }

# =============================================================================
# ANÁLISE DE TENDÊNCIA
# =============================================================================

def teste_mann_kendall(serie):
    """
    Teste de Mann-Kendall para tendência.
    H0: Não há tendência monótona.
    """
    n = len(serie)
    s = 0
    
    for k in range(n-1):
        for j in range(k+1, n):
            s += np.sign(serie.iloc[j] - serie.iloc[k])
    
    # Variância
    var_s = (n * (n-1) * (2*n+5)) / 18
    
    # Estatística Z
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    
    p_valor = 2 * (1 - stats.norm.cdf(abs(z)))
    
    if z > 0:
        tendencia = 'Crescente'
    elif z < 0:
        tendencia = 'Decrescente'
    else:
        tendencia = 'Sem Tendência'
    
    return {
        'teste': 'Mann-Kendall',
        'estatistica_s': s,
        'estatistica_z': z,
        'p_valor': p_valor,
        'tendencia': tendencia,
        'significativo_5pct': p_valor < 0.05
    }

def calcular_sen_slope(serie):
    """
    Calcula a inclinação de Sen (estimador robusto de tendência).
    """
    n = len(serie)
    inclinacoes = []
    
    for i in range(n):
        for j in range(i+1, n):
            inclinacao = (serie.iloc[j] - serie.iloc[i]) / (j - i)
            inclinacoes.append(inclinacao)
    
    return np.median(inclinacoes)

# =============================================================================
# ANÁLISE EXPLORATÓRIA COMPLETA
# =============================================================================

def analise_exploratoria_completa(dados, colunas=None):
    """
    Executa análise exploratória completa.
    """
    if colunas is None:
        colunas = dados.select_dtypes(include=[np.number]).columns
    
    resultados = {
        'estatisticas': resumo_estatistico(dados, colunas),
        'correlacoes': matriz_correlacao(dados),
        'testes_normalidade': {},
        'testes_estacionariedade': {}
    }
    
    for coluna in colunas:
        if coluna in dados.columns:
            # Testes de normalidade
            resultados['testes_normalidade'][coluna] = todos_testes_normalidade(dados[coluna])
            
            # Testes de estacionariedade
            try:
                resultados['testes_estacionariedade'][coluna] = teste_adf(dados[coluna])
            except:
                resultados['testes_estacionariedade'][coluna] = None
    
    return resultados

if __name__ == "__main__":
    print("=== Módulo 04: Análise Exploratória ===")
    
    # Teste com dados sintéticos
    np.random.seed(42)
    dados_teste = pd.DataFrame({
        'precipitacao': np.random.normal(100, 30, 100),
        'vazao': np.random.normal(500, 100, 100) + np.random.normal(100, 30, 100) * 0.5
    })
    
    print("\nEstatísticas Descritivas:")
    print(resumo_estatistico(dados_teste))
    
    print("\nMatriz de Correlação:")
    print(matriz_correlacao(dados_teste))
    
    print("\nTeste de Normalidade (Precipitação):")
    print(teste_shapiro_wilk(dados_teste['precipitacao']))
