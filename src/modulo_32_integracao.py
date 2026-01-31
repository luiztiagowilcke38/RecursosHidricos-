# -*- coding: utf-8 -*-
"""
Módulo 32: Integração Principal
Autor: Luiz Tiago Wilcke

Módulo que integra todos os componentes do modelo de recursos hídricos.
"""

import numpy as np
import pandas as pd
import sys
import os

# Adiciona o diretório src ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Importa todos os módulos
from modulo_01_configuracao import *
from modulo_02_carregamento_dados import carregar_dados_completos
from modulo_03_preprocessamento import preprocessar_dados
from modulo_04_analise_exploratoria import analise_exploratoria_completa
from modulo_09_precipitacao import modelo_cir_precipitacao, indice_precipitacao_padronizado
from modulo_10_evapotranspiracao import gerar_serie_et
from modulo_13_recarga_aquiferos import nivel_aquifero_estocastico
from modulo_14_balanco_hidrico import deficit_hidrico
from modulo_15_ciclo_hidrologico import CicloHidrologico
from modulo_17_sde_ornstein import ornstein_uhlenbeck, previsao_ou
from modulo_25_previsao_secas import calcular_spi, probabilidade_seca
from modulo_26_previsao_cheias import ajustar_gumbel, quantil_gumbel
from modulo_27_previsao_aquiferos import previsao_nivel_ou
from modulo_30_incertezas import bootstrap, monte_carlo
from modulo_31_validacao import metricas_completas, classificar_modelo

class ModeloRecursosHidricos:
    """Modelo integrado de recursos hídricos brasileiros."""
    
    def __init__(self, anos=20, regiao='sudeste', aquifero='guarani', semente=42):
        self.anos = anos
        self.regiao = regiao
        self.aquifero = aquifero
        self.semente = semente
        self.dados = None
        self.resultados = {}
        
        np.random.seed(semente)
        print(f"Inicializando modelo para {regiao}/{aquifero}")
    
    def carregar_dados(self):
        """Carrega e prepara dados."""
        print("Carregando dados hidrológicos...")
        self.dados = carregar_dados_completos(self.anos, self.regiao, self.aquifero)
        self.dados, _ = preprocessar_dados(self.dados)
        print(f"  Período: {self.dados['data'].min()} a {self.dados['data'].max()}")
        return self.dados
    
    def executar_analise_exploratoria(self):
        """Executa análise exploratória."""
        print("Executando análise exploratória...")
        colunas = ['precipitacao_mm', 'vazao_m3_s', 'nivel_aquifero_m', 'et_mm']
        self.resultados['exploratoria'] = analise_exploratoria_completa(self.dados, colunas)
        return self.resultados['exploratoria']
    
    def simular_ciclo_hidrologico(self):
        """Simula o ciclo hidrológico completo."""
        print("Simulando ciclo hidrológico...")
        ciclo = CicloHidrologico(area_bacia_km2=1000, capacidade_solo=100, CN=75)
        P = self.dados['precipitacao_mm'].values
        ET = self.dados['et_mm'].values
        self.resultados['ciclo'] = ciclo.simular_periodo(P, ET)
        return self.resultados['ciclo']
    
    def calcular_balanco_hidrico(self):
        """Calcula balanço hídrico."""
        print("Calculando balanço hídrico...")
        P = self.dados['precipitacao_mm'].values
        ET = self.dados['et_mm'].values
        self.resultados['balanco'] = deficit_hidrico(P, ET)
        return self.resultados['balanco']
    
    def prever_secas(self, janela=3):
        """Calcula e prevê índices de seca."""
        print("Analisando secas (SPI)...")
        P = self.dados['precipitacao_mm'].values
        spi = calcular_spi(P, janela)
        prob_seca = probabilidade_seca(spi[~np.isnan(spi)])
        
        self.resultados['secas'] = {
            'spi': spi,
            'probabilidade': prob_seca
        }
        print(f"  Probabilidade de seca: {prob_seca:.1%}")
        return self.resultados['secas']
    
    def prever_cheias(self):
        """Análise de extremos para cheias."""
        print("Analisando cheias (Gumbel)...")
        P = self.dados['precipitacao_mm'].values
        maximos_anuais = [P[i*12:(i+1)*12].max() for i in range(len(P)//12)]
        
        params = ajustar_gumbel(maximos_anuais)
        Q100 = quantil_gumbel(100, params['locacao'], params['escala'])
        
        self.resultados['cheias'] = {
            'maximos_anuais': maximos_anuais,
            'params_gumbel': params,
            'Q100': Q100
        }
        print(f"  Q100: {Q100:.1f} mm")
        return self.resultados['cheias']
    
    def prever_aquiferos(self, horizonte=24):
        """Previsão de níveis de aquíferos."""
        print("Prevendo níveis de aquíferos...")
        h_atual = self.dados['nivel_aquifero_m'].iloc[-1]
        previsao = previsao_nivel_ou(h_atual, horizonte, n_sim=100, semente=self.semente)
        
        self.resultados['aquiferos'] = previsao
        print(f"  Previsão média: {previsao['media'][-1]:.1f} m")
        return self.resultados['aquiferos']
    
    def simular_monte_carlo(self, n_sim=100):
        """Simulações de Monte Carlo."""
        print(f"Executando {n_sim} simulações Monte Carlo...")
        trajetorias = ornstein_uhlenbeck(
            len(self.dados), theta=0.1, mu=50, sigma=5, 
            n_traj=n_sim, semente=self.semente
        )
        
        self.resultados['monte_carlo'] = {
            'trajetorias': trajetorias,
            'media': np.mean(trajetorias, axis=0),
            'ic_05': np.percentile(trajetorias, 5, axis=0),
            'ic_95': np.percentile(trajetorias, 95, axis=0)
        }
        return self.resultados['monte_carlo']
    
    def executar_modelo_completo(self):
        """Executa todas as análises."""
        print("="*60)
        print("MODELO DE RECURSOS HÍDRICOS BRASILEIROS")
        print("Autor: Luiz Tiago Wilcke")
        print("="*60)
        
        self.carregar_dados()
        self.executar_analise_exploratoria()
        self.simular_ciclo_hidrologico()
        self.calcular_balanco_hidrico()
        self.prever_secas()
        self.prever_cheias()
        self.prever_aquiferos()
        self.simular_monte_carlo()
        
        print("="*60)
        print("Modelo executado com sucesso!")
        print("="*60)
        
        return self.resultados

def executar_modelo(anos=20, regiao='sudeste', aquifero='guarani'):
    """Função principal de execução."""
    modelo = ModeloRecursosHidricos(anos, regiao, aquifero)
    return modelo.executar_modelo_completo(), modelo

if __name__ == "__main__":
    resultados, modelo = executar_modelo()
    print(f"\nPrecipitação média: {modelo.dados['precipitacao_mm'].mean():.1f} mm/mês")
    print(f"Nível médio aquífero: {modelo.dados['nivel_aquifero_m'].mean():.1f} m")
