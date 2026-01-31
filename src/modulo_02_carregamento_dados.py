# -*- coding: utf-8 -*-
"""
Módulo 02: Carregamento de Dados
Autor: Luiz Tiago Wilcke

Geração de dados sintéticos baseados em padrões reais da ANA.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# =============================================================================
# GERAÇÃO DE DADOS SINTÉTICOS BASEADOS EM PADRÕES REAIS
# =============================================================================

def gerar_serie_precipitacao(anos=20, regiao='sudeste'):
    """
    Gera série temporal de precipitação mensal.
    Baseado em padrões médios de precipitação brasileira.
    """
    np.random.seed(42)
    
    # Padrões sazonais por região
    padroes_sazonais = {
        'norte': [280, 320, 350, 290, 180, 80, 40, 30, 50, 120, 200, 260],
        'nordeste': [150, 180, 220, 200, 120, 60, 30, 20, 25, 50, 80, 120],
        'sudeste': [250, 200, 180, 80, 50, 30, 25, 30, 60, 120, 180, 240],
        'sul': [150, 140, 130, 130, 120, 130, 140, 120, 150, 160, 140, 130],
        'centro_oeste': [250, 220, 200, 100, 30, 10, 10, 20, 50, 140, 200, 260]
    }
    
    padrao = padroes_sazonais.get(regiao, padroes_sazonais['sudeste'])
    
    n_meses = anos * 12
    datas = pd.date_range(start='2004-01-01', periods=n_meses, freq='MS')
    
    precipitacao = []
    for i in range(n_meses):
        mes = i % 12
        media = padrao[mes]
        # Adiciona variabilidade (desvio padrão ~30% da média)
        valor = max(0, np.random.normal(media, media * 0.3))
        precipitacao.append(valor)
    
    # Adiciona tendência climática (aumento de variabilidade)
    tendencia = np.linspace(0, 10, n_meses)
    variabilidade = np.random.normal(0, tendencia)
    precipitacao = np.array(precipitacao) + variabilidade
    precipitacao = np.maximum(0, precipitacao)
    
    return pd.DataFrame({
        'data': datas,
        'precipitacao_mm': precipitacao,
        'regiao': regiao
    })

def gerar_serie_vazao(anos=20):
    """
    Gera série temporal de vazão (m³/s).
    """
    np.random.seed(43)
    
    n_meses = anos * 12
    datas = pd.date_range(start='2004-01-01', periods=n_meses, freq='MS')
    
    # Padrão sazonal de vazão
    padrao_vazao = [1200, 1400, 1500, 1100, 800, 500, 400, 350, 400, 600, 800, 1000]
    
    vazao = []
    for i in range(n_meses):
        mes = i % 12
        media = padrao_vazao[mes]
        valor = max(100, np.random.normal(media, media * 0.25))
        vazao.append(valor)
    
    return pd.DataFrame({
        'data': datas,
        'vazao_m3_s': vazao
    })

def gerar_serie_nivel_aquifero(anos=20, aquifero='guarani'):
    """
    Gera série temporal de nível piezométrico de aquífero.
    """
    np.random.seed(44)
    
    niveis_base = {
        'guarani': 50,        # metros
        'alter_do_chao': 30,
        'urucuia': 40,
        'bambui': 60,
        'cabeças': 45
    }
    
    nivel_base = niveis_base.get(aquifero, 50)
    
    n_meses = anos * 12
    datas = pd.date_range(start='2004-01-01', periods=n_meses, freq='MS')
    
    # Processo de reversão à média (Ornstein-Uhlenbeck discretizado)
    theta = 0.1  # Velocidade de reversão
    sigma = 2.0  # Volatilidade
    dt = 1/12    # Passo mensal
    
    nivel = [nivel_base]
    for i in range(1, n_meses):
        # Componente sazonal
        sazonal = 5 * np.sin(2 * np.pi * i / 12)
        
        # Processo OU
        dn = theta * (nivel_base + sazonal - nivel[-1]) * dt + sigma * np.sqrt(dt) * np.random.normal()
        novo_nivel = nivel[-1] + dn
        nivel.append(novo_nivel)
    
    return pd.DataFrame({
        'data': datas,
        'nivel_m': nivel,
        'aquifero': aquifero
    })

def gerar_serie_evapotranspiracao(anos=20, regiao='sudeste'):
    """
    Gera série temporal de evapotranspiração potencial (mm/mês).
    """
    np.random.seed(45)
    
    # Padrões sazonais de ET por região
    padroes_et = {
        'norte': [130, 120, 120, 125, 130, 135, 145, 155, 160, 155, 140, 135],
        'nordeste': [150, 140, 130, 125, 120, 110, 115, 130, 150, 165, 165, 155],
        'sudeste': [140, 130, 120, 100, 80, 70, 75, 90, 110, 130, 140, 145],
        'sul': [150, 140, 120, 90, 60, 50, 55, 70, 100, 130, 145, 155],
        'centro_oeste': [140, 130, 125, 115, 100, 95, 100, 120, 145, 155, 150, 145]
    }
    
    padrao = padroes_et.get(regiao, padroes_et['sudeste'])
    
    n_meses = anos * 12
    datas = pd.date_range(start='2004-01-01', periods=n_meses, freq='MS')
    
    evapotranspiracao = []
    for i in range(n_meses):
        mes = i % 12
        media = padrao[mes]
        valor = max(0, np.random.normal(media, media * 0.1))
        evapotranspiracao.append(valor)
    
    return pd.DataFrame({
        'data': datas,
        'et_mm': evapotranspiracao,
        'regiao': regiao
    })

def gerar_serie_temperatura(anos=20, regiao='sudeste'):
    """
    Gera série temporal de temperatura média (°C).
    """
    np.random.seed(46)
    
    # Temperaturas médias mensais por região
    temp_media = {
        'norte': [26, 26, 26, 26, 26, 26, 27, 28, 28, 28, 27, 26],
        'nordeste': [27, 27, 27, 27, 26, 25, 24, 25, 26, 27, 27, 27],
        'sudeste': [25, 25, 24, 22, 19, 17, 17, 18, 20, 22, 23, 24],
        'sul': [24, 24, 22, 19, 15, 13, 13, 14, 16, 19, 21, 23],
        'centro_oeste': [25, 25, 25, 24, 22, 21, 21, 23, 26, 26, 25, 25]
    }
    
    padrao = temp_media.get(regiao, temp_media['sudeste'])
    
    n_meses = anos * 12
    datas = pd.date_range(start='2004-01-01', periods=n_meses, freq='MS')
    
    temperatura = []
    for i in range(n_meses):
        mes = i % 12
        media = padrao[mes]
        valor = np.random.normal(media, 1.5)  # Desvio de 1.5°C
        temperatura.append(valor)
    
    return pd.DataFrame({
        'data': datas,
        'temperatura_c': temperatura,
        'regiao': regiao
    })

def carregar_dados_completos(anos=20, regiao='sudeste', aquifero='guarani'):
    """
    Carrega conjunto completo de dados hidrológicos.
    """
    precipitacao = gerar_serie_precipitacao(anos, regiao)
    vazao = gerar_serie_vazao(anos)
    nivel_aquifero = gerar_serie_nivel_aquifero(anos, aquifero)
    evapotranspiracao = gerar_serie_evapotranspiracao(anos, regiao)
    temperatura = gerar_serie_temperatura(anos, regiao)
    
    # Merge de todos os dados
    dados = precipitacao.copy()
    dados['vazao_m3_s'] = vazao['vazao_m3_s']
    dados['nivel_aquifero_m'] = nivel_aquifero['nivel_m']
    dados['et_mm'] = evapotranspiracao['et_mm']
    dados['temperatura_c'] = temperatura['temperatura_c']
    dados['aquifero'] = aquifero
    
    return dados

def salvar_dados_csv(dados, caminho):
    """Salva dados em arquivo CSV."""
    dados.to_csv(caminho, index=False, encoding='utf-8')
    print(f"Dados salvos em: {caminho}")

def carregar_dados_csv(caminho):
    """Carrega dados de arquivo CSV."""
    dados = pd.read_csv(caminho, parse_dates=['data'], encoding='utf-8')
    return dados

if __name__ == "__main__":
    print("=== Módulo 02: Carregamento de Dados ===")
    
    dados = carregar_dados_completos(anos=20, regiao='sudeste', aquifero='guarani')
    print(f"\nDados gerados: {len(dados)} registros")
    print(f"Período: {dados['data'].min()} a {dados['data'].max()}")
    print(f"\nEstatísticas:")
    print(dados.describe())
