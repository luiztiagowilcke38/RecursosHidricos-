# -*- coding: utf-8 -*-
"""
Módulo 03: Pré-processamento e Limpeza de Dados
Autor: Luiz Tiago Wilcke

Tratamento de valores faltantes, normalização e detecção de outliers.
"""

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# TRATAMENTO DE VALORES FALTANTES
# =============================================================================

def interpolar_valores_faltantes(serie, metodo='linear'):
    """
    Interpola valores faltantes em uma série temporal.
    
    Métodos: 'linear', 'quadratico', 'cubico', 'spline'
    """
    if metodo == 'linear':
        return serie.interpolate(method='linear')
    elif metodo == 'quadratico':
        return serie.interpolate(method='quadratic')
    elif metodo == 'cubico':
        return serie.interpolate(method='cubic')
    elif metodo == 'spline':
        return serie.interpolate(method='spline', order=3)
    else:
        return serie.interpolate(method='linear')

def preencher_media_movel(serie, janela=3):
    """
    Preenche valores faltantes com média móvel.
    """
    media_movel = serie.rolling(window=janela, min_periods=1, center=True).mean()
    return serie.fillna(media_movel)

def preencher_sazonal(serie, periodo=12):
    """
    Preenche valores faltantes usando média sazonal.
    """
    serie_preenchida = serie.copy()
    medias_sazonais = serie.groupby(serie.index % periodo).transform('mean')
    serie_preenchida = serie_preenchida.fillna(medias_sazonais)
    return serie_preenchida

# =============================================================================
# DETECÇÃO DE OUTLIERS
# =============================================================================

def detectar_outliers_zscore(serie, limiar=3):
    """
    Detecta outliers usando Z-score.
    Retorna máscara booleana dos outliers.
    """
    z_scores = np.abs(stats.zscore(serie.dropna()))
    outliers = np.zeros(len(serie), dtype=bool)
    outliers[serie.notna()] = z_scores > limiar
    return outliers

def detectar_outliers_iqr(serie, fator=1.5):
    """
    Detecta outliers usando Intervalo Interquartil (IQR).
    """
    Q1 = serie.quantile(0.25)
    Q3 = serie.quantile(0.75)
    IQR = Q3 - Q1
    
    limite_inferior = Q1 - fator * IQR
    limite_superior = Q3 + fator * IQR
    
    return (serie < limite_inferior) | (serie > limite_superior)

def detectar_outliers_mad(serie, limiar=3.5):
    """
    Detecta outliers usando Median Absolute Deviation (MAD).
    Mais robusto que Z-score.
    """
    mediana = serie.median()
    mad = np.median(np.abs(serie - mediana))
    
    # Fator de escala para distribuição normal
    mad_normalizado = 1.4826 * mad
    
    z_modificado = np.abs(serie - mediana) / mad_normalizado
    return z_modificado > limiar

def tratar_outliers(serie, metodo='winsorize', limite_percentil=0.05):
    """
    Trata outliers na série.
    
    Métodos: 'winsorize', 'remover', 'substituir_mediana'
    """
    if metodo == 'winsorize':
        return pd.Series(
            stats.mstats.winsorize(serie, limits=[limite_percentil, limite_percentil]),
            index=serie.index
        )
    elif metodo == 'remover':
        outliers = detectar_outliers_iqr(serie)
        serie_tratada = serie.copy()
        serie_tratada[outliers] = np.nan
        return serie_tratada
    elif metodo == 'substituir_mediana':
        outliers = detectar_outliers_iqr(serie)
        serie_tratada = serie.copy()
        serie_tratada[outliers] = serie.median()
        return serie_tratada
    else:
        return serie

# =============================================================================
# NORMALIZAÇÃO E PADRONIZAÇÃO
# =============================================================================

def normalizar_min_max(serie, minimo=0, maximo=1):
    """
    Normaliza série para o intervalo [minimo, maximo].
    
    X_norm = (X - X_min) / (X_max - X_min) * (max - min) + min
    """
    x_min = serie.min()
    x_max = serie.max()
    
    if x_max == x_min:
        return pd.Series(np.full(len(serie), (minimo + maximo) / 2), index=serie.index)
    
    return (serie - x_min) / (x_max - x_min) * (maximo - minimo) + minimo

def padronizar_zscore(serie):
    """
    Padroniza série usando Z-score.
    
    X_pad = (X - μ) / σ
    """
    media = serie.mean()
    desvio = serie.std()
    
    if desvio == 0:
        return pd.Series(np.zeros(len(serie)), index=serie.index)
    
    return (serie - media) / desvio

def normalizar_robust(serie):
    """
    Normalização robusta usando mediana e IQR.
    
    X_rob = (X - mediana) / IQR
    """
    mediana = serie.median()
    Q1 = serie.quantile(0.25)
    Q3 = serie.quantile(0.75)
    IQR = Q3 - Q1
    
    if IQR == 0:
        return pd.Series(np.zeros(len(serie)), index=serie.index)
    
    return (serie - mediana) / IQR

def desnormalizar_min_max(serie_norm, original_min, original_max, norm_min=0, norm_max=1):
    """
    Reverte normalização min-max.
    """
    return (serie_norm - norm_min) / (norm_max - norm_min) * (original_max - original_min) + original_min

def despadronizar_zscore(serie_pad, media_original, desvio_original):
    """
    Reverte padronização Z-score.
    """
    return serie_pad * desvio_original + media_original

# =============================================================================
# TRANSFORMAÇÕES
# =============================================================================

def transformar_log(serie, epsilon=1e-6):
    """
    Aplica transformação logarítmica.
    Adiciona epsilon para evitar log(0).
    """
    return np.log(serie + epsilon)

def transformar_raiz(serie, raiz=2):
    """
    Aplica transformação de raiz.
    """
    return np.power(np.maximum(serie, 0), 1/raiz)

def transformar_box_cox(serie, lmbda=None):
    """
    Aplica transformação Box-Cox.
    """
    serie_positiva = serie - serie.min() + 1
    
    if lmbda is None:
        # Encontra lambda ótimo
        transformada, lmbda_otimo = stats.boxcox(serie_positiva)
        return pd.Series(transformada, index=serie.index), lmbda_otimo
    else:
        if lmbda == 0:
            return np.log(serie_positiva), lmbda
        else:
            return (np.power(serie_positiva, lmbda) - 1) / lmbda, lmbda

# =============================================================================
# SUAVIZAÇÃO
# =============================================================================

def suavizar_media_movel(serie, janela=3):
    """
    Suaviza série usando média móvel.
    """
    return serie.rolling(window=janela, center=True).mean()

def suavizar_exponencial(serie, alpha=0.3):
    """
    Suaviza série usando média exponencial.
    """
    return serie.ewm(alpha=alpha, adjust=False).mean()

def suavizar_savgol(serie, janela=5, ordem=2):
    """
    Suaviza série usando filtro Savitzky-Golay.
    """
    from scipy.signal import savgol_filter
    
    if janela % 2 == 0:
        janela += 1  # Janela deve ser ímpar
    
    return pd.Series(
        savgol_filter(serie.values, janela, ordem),
        index=serie.index
    )

# =============================================================================
# PIPELINE DE PRÉ-PROCESSAMENTO
# =============================================================================

def preprocessar_dados(dados, colunas_numericas=None, tratar_faltantes=True,
                       tratar_outliers_flag=True, normalizar=False):
    """
    Pipeline completo de pré-processamento.
    """
    dados_processados = dados.copy()
    
    if colunas_numericas is None:
        colunas_numericas = dados.select_dtypes(include=[np.number]).columns.tolist()
    
    estatisticas = {}
    
    for coluna in colunas_numericas:
        if coluna not in dados.columns:
            continue
            
        serie = dados_processados[coluna]
        
        # Guardar estatísticas originais
        estatisticas[coluna] = {
            'media_original': serie.mean(),
            'desvio_original': serie.std(),
            'min_original': serie.min(),
            'max_original': serie.max(),
            'faltantes_original': serie.isna().sum()
        }
        
        # Tratar valores faltantes
        if tratar_faltantes:
            serie = interpolar_valores_faltantes(serie)
        
        # Tratar outliers
        if tratar_outliers_flag:
            serie = tratar_outliers(serie, metodo='winsorize')
        
        # Normalizar
        if normalizar:
            serie = padronizar_zscore(serie)
        
        dados_processados[coluna] = serie
    
    return dados_processados, estatisticas

if __name__ == "__main__":
    print("=== Módulo 03: Pré-processamento ===")
    
    # Teste com dados sintéticos
    np.random.seed(42)
    dados_teste = pd.DataFrame({
        'precipitacao': np.random.normal(100, 30, 100),
        'vazao': np.random.normal(500, 100, 100)
    })
    
    # Inserir alguns outliers e valores faltantes
    dados_teste.loc[10, 'precipitacao'] = 500  # Outlier
    dados_teste.loc[20, 'vazao'] = np.nan  # Faltante
    
    print(f"Dados originais:\n{dados_teste.describe()}")
    
    dados_proc, stats = preprocessar_dados(dados_teste)
    print(f"\nDados processados:\n{dados_proc.describe()}")
