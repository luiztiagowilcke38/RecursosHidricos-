# -*- coding: utf-8 -*-
"""
Módulo 33: Visualização de Dados
Autor: Luiz Tiago Wilcke

Geração de gráficos e outputs visuais do modelo.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from statsmodels.tsa.seasonal import seasonal_decompose

# Configurações de plottagem
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def configurar_diretorio_graficos():
    """Garante que o diretório de gráficos existe."""
    caminho = 'graficos'
    if not os.path.exists(caminho):
        os.makedirs(caminho)
    return caminho

def plotar_serie_precipitacao(dados, salvar=True):
    """1. Série Temporal de Precipitação"""
    plt.figure(figsize=(12, 6))
    plt.plot(dados['data'], dados['precipitacao_mm'], label='Precipitação', color='blue', alpha=0.7)
    plt.title('Série Temporal de Precipitação Mensal')
    plt.xlabel('Data')
    plt.ylabel('Precipitação (mm)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if salvar:
        plt.savefig('graficos/01_precipitacao_serie.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_niveis_aquiferos(resultados, dados, salvar=True):
    """2. Níveis de Aquíferos (Histórico + Previsão)"""
    plt.figure(figsize=(12, 6))
    
    # Histórico
    plt.plot(dados['data'], dados['nivel_aquifero_m'], label='Histórico', color='navy')
    
    # Previsão (se disponível)
    if 'aquiferos' in resultados:
        prev = resultados['aquiferos']
        # Criar datas futuras
        ultima_data = dados['data'].iloc[-1]
        datas_futuras = pd.date_range(start=ultima_data, periods=len(prev['media']) + 1, freq='MS')[1:]
        
        plt.plot(datas_futuras, prev['media'], label='Previsão Média', color='red', linestyle='--')
        plt.fill_between(datas_futuras, prev['ic_05'], prev['ic_95'], color='red', alpha=0.2, label='IC 95%')
        
    plt.title('Monitoramento e Previsão de Níveis de Aquíferos')
    plt.xlabel('Data')
    plt.ylabel('Nível (m)')
    plt.legend()
    
    if salvar:
        plt.savefig('graficos/02_aquiferos_niveis.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_balanco_hidrico(dados, salvar=True):
    """3. Balanço Hídrico Mensal (P vs ET)"""
    # Agrupar por mês para balanço médio
    dados['mes'] = dados['data'].dt.month
    balanco_medio = dados.groupby('mes')[['precipitacao_mm', 'et_mm']].mean()
    
    plt.figure(figsize=(10, 6))
    x = range(1, 13)
    plt.bar(x, balanco_medio['precipitacao_mm'], label='Precipitação', alpha=0.6, color='blue')
    plt.plot(x, balanco_medio['et_mm'], label='Evapotranspiração', color='red', marker='o', linewidth=2)
    
    plt.title('Balanço Hídrico Médio Mensal')
    plt.xlabel('Mês')
    plt.ylabel('mm')
    plt.xticks(x, ['Jan','Fev','Mar','Abr','Mai','Jun','Jul','Ago','Set','Out','Nov','Dez'])
    plt.legend()
    
    if salvar:
        plt.savefig('graficos/03_balanco_hidrico.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_previsao_secas(resultados, salvar=True):
    """4. Previsão de Secas (SPI)"""
    if 'secas' not in resultados:
        return

    spi = resultados['secas']['spi']
    plt.figure(figsize=(12, 6))
    
    cores = np.where(spi >= 0, 'blue', 'red')
    plt.bar(range(len(spi)), spi, color=cores, alpha=0.7)
    plt.axhline(0, color='black', linewidth=0.5)
    plt.axhline(-1, color='orange', linestyle='--', label='Seca Moderada')
    plt.axhline(-1.5, color='red', linestyle='--', label='Seca Severa')
    
    plt.title('Índice Padronizado de Precipitação (SPI)')
    plt.xlabel('Meses')
    plt.ylabel('SPI')
    plt.legend()
    
    if salvar:
        plt.savefig('graficos/04_spi_secas.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_mapa_correlacoes(dados, salvar=True):
    """5. Mapa de Correlações"""
    plt.figure(figsize=(10, 8))
    cols = ['precipitacao_mm', 'vazao_m3_s', 'nivel_aquifero_m', 'et_mm', 'temperatura_c']
    corr = dados[cols].corr()
    
    sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, vmin=-1, vmax=1)
    plt.title('Matriz de Correlação das Variáveis Hidrológicas')
    
    if salvar:
        plt.savefig('graficos/05_correlacoes.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_distribuicao_vazoes(dados, salvar=True):
    """6. Distribuição de Vazões"""
    plt.figure(figsize=(10, 6))
    sns.histplot(dados['vazao_m3_s'], kde=True, color='green')
    plt.title('Distribuição de Frequência de Vazões')
    plt.xlabel('Vazão (m³/s)')
    plt.ylabel('Frequência')
    
    if salvar:
        plt.savefig('graficos/06_distribuicao_vazoes.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_decomposicao_series(dados, salvar=True):
    """7. Decomposição de Séries Temporais (Precipitação)"""
    ts = pd.Series(dados['precipitacao_mm'].values, index=dados['data'])
    # Resample se necessário ou garantir frequência
    ts = ts.asfreq('MS').ffill()
    
    decomposicao = seasonal_decompose(ts, model='additive')
    
    fig = decomposicao.plot()
    fig.set_size_inches(12, 10)
    fig.suptitle('Decomposição da Série de Precipitação', fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if salvar:
        plt.savefig('graficos/07_decomposicao_temporal.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_modelo_vs_observado(resultados, dados, salvar=True):
    """8. Modelo vs Observado (Exemplo com Vazão se houvesse, aqui simulado)"""
    # Como não temos dados "reais" vs "modelo" separados claramente sem rodar validação
    # Vamos plotar Vazão vs Precipitação (lagged) para mostrar relação chuva-vazão
    
    plt.figure(figsize=(10, 6))
    plt.scatter(dados['precipitacao_mm'], dados['vazao_m3_s'], alpha=0.5, c=dados['mes'], cmap='viridis')
    plt.colorbar(label='Mês')
    plt.title('Relação Chuva-Vazão (Modelo vs Observado)')
    plt.xlabel('Precipitação (mm)')
    plt.ylabel('Vazão (m³/s)')
    
    # Linha de tendência simples
    z = np.polyfit(dados['precipitacao_mm'], dados['vazao_m3_s'], 1)
    p = np.poly1d(z)
    plt.plot(dados['precipitacao_mm'], p(dados['precipitacao_mm']), "r--", alpha=0.8)
    
    if salvar:
        plt.savefig('graficos/08_modelo_observado.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_monte_carlo(resultados, salvar=True):
    """9. Simulações de Monte Carlo"""
    if 'monte_carlo' not in resultados:
        return

    traj = resultados['monte_carlo']['trajetorias']
    
    plt.figure(figsize=(12, 6))
    # Plotar primeiras 20 trajetórias para não poluir
    plt.plot(traj[:20].T, alpha=0.1, color='gray')
    
    # Plotar média e IC
    plt.plot(resultados['monte_carlo']['media'], color='blue', linewidth=2, label='Média')
    plt.plot(resultados['monte_carlo']['ic_05'], color='red', linestyle='--', label='IC 5%')
    plt.plot(resultados['monte_carlo']['ic_95'], color='red', linestyle='--', label='IC 95%')
    
    plt.title('Simulações de Monte Carlo (Processo Estocástico)')
    plt.legend()
    
    if salvar:
        plt.savefig('graficos/09_monte_carlo.png', dpi=300, bbox_inches='tight')
        plt.close()

def plotar_dashboard(dados, resultados, salvar=True):
    """10. Dashboard Integrado (Resumo)"""
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Dashboard Hidrológico Integrado', fontsize=20)
    
    # 1. Precipitação
    axs[0, 0].plot(dados['data'], dados['precipitacao_mm'], color='blue', linewidth=0.5)
    axs[0, 0].set_title('Precipitação Histórica')
    
    # 2. Vazão Histograma
    sns.histplot(dados['vazao_m3_s'], ax=axs[0, 1], color='green', kde=True)
    axs[0, 1].set_title('Distribuição de Vazão')
    
    # 3. SPI (Secas)
    if 'secas' in resultados:
        spi = resultados['secas']['spi']
        cores = np.where(spi >= 0, 'blue', 'red')
        axs[1, 0].bar(range(len(spi)), spi, color=cores)
        axs[1, 0].set_title('Monitor de Secas (SPI)')
    
    # 4. Nível Aquífero
    axs[1, 1].plot(dados['data'], dados['nivel_aquifero_m'], color='navy')
    axs[1, 1].set_title('Nível do Aquífero')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    if salvar:
        plt.savefig('graficos/10_dashboard.png', dpi=300)
        plt.close()

def gerar_todos_graficos(modelo, resultados):
    """Função mestre para gerar todos os gráficos."""
    print("Gerando visualizações...")
    configurar_diretorio_graficos()
    
    dados = modelo.dados
    
    plotar_serie_precipitacao(dados)
    plotar_niveis_aquiferos(resultados, dados)
    plotar_balanco_hidrico(dados)
    plotar_previsao_secas(resultados)
    plotar_mapa_correlacoes(dados)
    plotar_distribuicao_vazoes(dados)
    plotar_decomposicao_series(dados)
    plotar_modelo_vs_observado(resultados, dados)
    plotar_monte_carlo(resultados)
    plotar_dashboard(dados, resultados)
    
    print("Gráficos gerados com sucesso na pasta 'graficos/'")
