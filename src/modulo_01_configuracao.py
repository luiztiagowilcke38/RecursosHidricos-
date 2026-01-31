# -*- coding: utf-8 -*-
"""
Módulo 01: Configuração e Constantes
Autor: Luiz Tiago Wilcke

Constantes físicas, hidrológicas e parâmetros dos aquíferos brasileiros.
"""

import numpy as np

# =============================================================================
# CONSTANTES FÍSICAS
# =============================================================================

GRAVIDADE = 9.81  # m/s²
DENSIDADE_AGUA = 1000  # kg/m³
CALOR_ESPECIFICO_AGUA = 4186  # J/(kg·K)
CALOR_LATENTE_VAPORIZACAO = 2.45e6  # J/kg
CONSTANTE_PSICROMETRICA = 0.067  # kPa/°C

# =============================================================================
# PARÂMETROS DOS AQUÍFEROS BRASILEIROS
# =============================================================================

AQUIFEROS = {
    'guarani': {
        'nome': 'Aquífero Guarani',
        'area_km2': 1_200_000,
        'volume_km3': 37_000,
        'transmissividade_m2_dia': 200,
        'coeficiente_armazenamento': 0.15,
        'profundidade_media_m': 250,
        'recarga_anual_mm': 150,
        'estados': ['SP', 'PR', 'SC', 'RS', 'MS', 'GO', 'MG', 'MT']
    },
    'alter_do_chao': {
        'nome': 'Aquífero Alter do Chão',
        'area_km2': 320_000,
        'volume_km3': 86_400,
        'transmissividade_m2_dia': 500,
        'coeficiente_armazenamento': 0.20,
        'profundidade_media_m': 180,
        'recarga_anual_mm': 400,
        'estados': ['PA', 'AM']
    },
    'urucuia': {
        'nome': 'Aquífero Urucuia',
        'area_km2': 120_000,
        'volume_km3': 3_500,
        'transmissividade_m2_dia': 150,
        'coeficiente_armazenamento': 0.12,
        'profundidade_media_m': 150,
        'recarga_anual_mm': 200,
        'estados': ['BA', 'TO', 'PI', 'MA', 'GO']
    },
    'cabeças': {
        'nome': 'Aquífero Cabeças',
        'area_km2': 55_000,
        'volume_km3': 2_500,
        'transmissividade_m2_dia': 100,
        'coeficiente_armazenamento': 0.10,
        'profundidade_media_m': 200,
        'recarga_anual_mm': 100,
        'estados': ['PI', 'MA']
    },
    'bambui': {
        'nome': 'Aquífero Bambuí',
        'area_km2': 450_000,
        'volume_km3': 5_000,
        'transmissividade_m2_dia': 50,
        'coeficiente_armazenamento': 0.08,
        'profundidade_media_m': 300,
        'recarga_anual_mm': 80,
        'estados': ['MG', 'BA', 'GO', 'TO']
    }
}

# =============================================================================
# REGIÕES HIDROGRÁFICAS BRASILEIRAS
# =============================================================================

REGIOES_HIDROGRAFICAS = {
    'amazonica': {
        'nome': 'Região Hidrográfica Amazônica',
        'area_km2': 3_869_953,
        'precipitacao_media_mm': 2300,
        'vazao_media_m3_s': 131_947
    },
    'tocantins_araguaia': {
        'nome': 'Região Hidrográfica Tocantins-Araguaia',
        'area_km2': 921_921,
        'precipitacao_media_mm': 1700,
        'vazao_media_m3_s': 13_624
    },
    'atlantico_nordeste_ocidental': {
        'nome': 'Região Hidrográfica Atlântico Nordeste Ocidental',
        'area_km2': 274_301,
        'precipitacao_media_mm': 1800,
        'vazao_media_m3_s': 2_514
    },
    'parnaiba': {
        'nome': 'Região Hidrográfica do Parnaíba',
        'area_km2': 333_056,
        'precipitacao_media_mm': 1100,
        'vazao_media_m3_s': 763
    },
    'atlantico_nordeste_oriental': {
        'nome': 'Região Hidrográfica Atlântico Nordeste Oriental',
        'area_km2': 286_802,
        'precipitacao_media_mm': 1200,
        'vazao_media_m3_s': 774
    },
    'sao_francisco': {
        'nome': 'Região Hidrográfica do São Francisco',
        'area_km2': 638_576,
        'precipitacao_media_mm': 1000,
        'vazao_media_m3_s': 2_850
    },
    'atlantico_leste': {
        'nome': 'Região Hidrográfica Atlântico Leste',
        'area_km2': 388_160,
        'precipitacao_media_mm': 1100,
        'vazao_media_m3_s': 1_400
    },
    'atlantico_sudeste': {
        'nome': 'Região Hidrográfica Atlântico Sudeste',
        'area_km2': 229_972,
        'precipitacao_media_mm': 1400,
        'vazao_media_m3_s': 3_179
    },
    'parana': {
        'nome': 'Região Hidrográfica do Paraná',
        'area_km2': 879_873,
        'precipitacao_media_mm': 1500,
        'vazao_media_m3_s': 11_453
    },
    'uruguai': {
        'nome': 'Região Hidrográfica do Uruguai',
        'area_km2': 174_533,
        'precipitacao_media_mm': 1700,
        'vazao_media_m3_s': 4_121
    },
    'atlantico_sul': {
        'nome': 'Região Hidrográfica Atlântico Sul',
        'area_km2': 185_856,
        'precipitacao_media_mm': 1600,
        'vazao_media_m3_s': 2_368
    },
    'paraguai': {
        'nome': 'Região Hidrográfica do Paraguai',
        'area_km2': 363_446,
        'precipitacao_media_mm': 1400,
        'vazao_media_m3_s': 1_293
    }
}

# =============================================================================
# PARÂMETROS DE SIMULAÇÃO
# =============================================================================

CONFIGURACAO_SIMULACAO = {
    'semente_aleatoria': 42,
    'numero_simulacoes_monte_carlo': 1000,
    'horizonte_previsao_meses': 24,
    'nivel_confianca': 0.95,
    'tamanho_janela_validacao': 12,
    'tolerancia_convergencia': 1e-6,
    'maximo_iteracoes': 10000
}

# =============================================================================
# PARÂMETROS DOS MODELOS ESTOCÁSTICOS
# =============================================================================

PARAMETROS_SDE = {
    'ornstein_uhlenbeck': {
        'theta': 0.5,  # Velocidade de reversão à média
        'mu': 100.0,   # Nível médio de longo prazo
        'sigma': 15.0  # Volatilidade
    },
    'browniano_geometrico': {
        'mu': 0.02,    # Drift
        'sigma': 0.15  # Volatilidade
    },
    'cir': {
        'kappa': 0.3,  # Velocidade de reversão
        'theta': 150.0, # Média de longo prazo
        'sigma': 20.0  # Volatilidade
    }
}

# =============================================================================
# CLASSIFICAÇÃO DE SECAS (SPI)
# =============================================================================

CLASSIFICACAO_SPI = {
    'extremamente_umido': (2.0, np.inf),
    'muito_umido': (1.5, 2.0),
    'moderadamente_umido': (1.0, 1.5),
    'normal': (-1.0, 1.0),
    'moderadamente_seco': (-1.5, -1.0),
    'muito_seco': (-2.0, -1.5),
    'extremamente_seco': (-np.inf, -2.0)
}

# =============================================================================
# CONSTANTES PARA SÉRIES TEMPORAIS
# =============================================================================

MESES_ANO = ['Jan', 'Fev', 'Mar', 'Abr', 'Mai', 'Jun', 
             'Jul', 'Ago', 'Set', 'Out', 'Nov', 'Dez']

ESTACOES = {
    'verao': [12, 1, 2],
    'outono': [3, 4, 5],
    'inverno': [6, 7, 8],
    'primavera': [9, 10, 11]
}

# =============================================================================
# FUNÇÕES AUXILIARES DE CONFIGURAÇÃO
# =============================================================================

def obter_parametros_aquifero(nome_aquifero):
    """Retorna os parâmetros de um aquífero específico."""
    nome_normalizado = nome_aquifero.lower().replace(' ', '_')
    return AQUIFEROS.get(nome_normalizado, None)

def obter_parametros_regiao(nome_regiao):
    """Retorna os parâmetros de uma região hidrográfica."""
    nome_normalizado = nome_regiao.lower().replace(' ', '_').replace('-', '_')
    return REGIOES_HIDROGRAFICAS.get(nome_normalizado, None)

def configurar_semente_aleatoria():
    """Configura a semente aleatória para reprodutibilidade."""
    np.random.seed(CONFIGURACAO_SIMULACAO['semente_aleatoria'])

if __name__ == "__main__":
    print("=== Módulo 01: Configuração e Constantes ===")
    print(f"Aquíferos cadastrados: {len(AQUIFEROS)}")
    print(f"Regiões hidrográficas: {len(REGIOES_HIDROGRAFICAS)}")
    configurar_semente_aleatoria()
    print("Semente aleatória configurada.")
