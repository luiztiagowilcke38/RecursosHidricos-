# -*- coding: utf-8 -*-
"""
Módulo 06: Modelos Lineares
Autor: Luiz Tiago Wilcke

Implementação de regressão linear simples, múltipla e diagnósticos.
"""

import numpy as np
import pandas as pd
from scipy import stats

# =============================================================================
# REGRESSÃO LINEAR SIMPLES
# =============================================================================

def regressao_linear_simples(x, y):
    """
    Regressão Linear Simples: y = β₀ + β₁x + ε
    
    Solução por Mínimos Quadrados Ordinários (MQO).
    
    β₁ = Σ(xᵢ - x̄)(yᵢ - ȳ) / Σ(xᵢ - x̄)²
    β₀ = ȳ - β₁x̄
    """
    n = len(x)
    x = np.asarray(x)
    y = np.asarray(y)
    
    media_x = np.mean(x)
    media_y = np.mean(y)
    
    # Coeficientes
    numerador = np.sum((x - media_x) * (y - media_y))
    denominador = np.sum((x - media_x)**2)
    
    beta_1 = numerador / denominador
    beta_0 = media_y - beta_1 * media_x
    
    # Valores preditos
    y_pred = beta_0 + beta_1 * x
    
    # Resíduos
    residuos = y - y_pred
    
    # Soma dos Quadrados
    SQT = np.sum((y - media_y)**2)  # Total
    SQR = np.sum((y_pred - media_y)**2)  # Regressão
    SQE = np.sum(residuos**2)  # Erro
    
    # R² (Coeficiente de Determinação)
    r_quadrado = SQR / SQT
    
    # R² Ajustado
    r_quadrado_ajustado = 1 - (1 - r_quadrado) * (n - 1) / (n - 2)
    
    # Erro padrão dos coeficientes
    s2 = SQE / (n - 2)  # Variância do erro
    se_beta_1 = np.sqrt(s2 / denominador)
    se_beta_0 = np.sqrt(s2 * (1/n + media_x**2 / denominador))
    
    # Estatística t
    t_beta_1 = beta_1 / se_beta_1
    t_beta_0 = beta_0 / se_beta_0
    
    # P-valores
    p_beta_1 = 2 * (1 - stats.t.cdf(abs(t_beta_1), n - 2))
    p_beta_0 = 2 * (1 - stats.t.cdf(abs(t_beta_0), n - 2))
    
    # Estatística F
    F = (SQR / 1) / (SQE / (n - 2))
    p_F = 1 - stats.f.cdf(F, 1, n - 2)
    
    return {
        'modelo': 'Regressão Linear Simples',
        'beta_0': beta_0,
        'beta_1': beta_1,
        'se_beta_0': se_beta_0,
        'se_beta_1': se_beta_1,
        't_beta_0': t_beta_0,
        't_beta_1': t_beta_1,
        'p_beta_0': p_beta_0,
        'p_beta_1': p_beta_1,
        'r_quadrado': r_quadrado,
        'r_quadrado_ajustado': r_quadrado_ajustado,
        'estatistica_F': F,
        'p_valor_F': p_F,
        'SQT': SQT,
        'SQR': SQR,
        'SQE': SQE,
        'y_pred': y_pred,
        'residuos': residuos
    }

# =============================================================================
# REGRESSÃO LINEAR MÚLTIPLA
# =============================================================================

def regressao_linear_multipla(X, y):
    """
    Regressão Linear Múltipla: y = Xβ + ε
    
    Solução MQO: β = (X'X)⁻¹X'y
    
    Parâmetros:
    -----------
    X : ndarray (n, p)
        Matriz de preditores (sem coluna de 1s para intercepto)
    y : ndarray (n,)
        Variável resposta
    """
    n = len(y)
    X = np.asarray(X)
    y = np.asarray(y)
    
    # Adiciona coluna de 1s para intercepto
    X_design = np.column_stack([np.ones(n), X])
    p = X_design.shape[1]  # Número de parâmetros (incluindo intercepto)
    
    # Coeficientes: β = (X'X)⁻¹X'y
    XtX = X_design.T @ X_design
    XtX_inv = np.linalg.inv(XtX)
    Xty = X_design.T @ y
    beta = XtX_inv @ Xty
    
    # Valores preditos
    y_pred = X_design @ beta
    
    # Resíduos
    residuos = y - y_pred
    
    # Soma dos Quadrados
    media_y = np.mean(y)
    SQT = np.sum((y - media_y)**2)
    SQE = np.sum(residuos**2)
    SQR = SQT - SQE
    
    # Graus de liberdade
    gl_regressao = p - 1
    gl_erro = n - p
    gl_total = n - 1
    
    # R²
    r_quadrado = SQR / SQT
    r_quadrado_ajustado = 1 - (SQE / gl_erro) / (SQT / gl_total)
    
    # Variância do erro
    s2 = SQE / gl_erro
    se_residuos = np.sqrt(s2)
    
    # Erro padrão dos coeficientes
    var_beta = s2 * np.diag(XtX_inv)
    se_beta = np.sqrt(var_beta)
    
    # Estatística t
    t_beta = beta / se_beta
    
    # P-valores
    p_beta = 2 * (1 - stats.t.cdf(np.abs(t_beta), gl_erro))
    
    # Estatística F
    MSR = SQR / gl_regressao
    MSE = SQE / gl_erro
    F = MSR / MSE
    p_F = 1 - stats.f.cdf(F, gl_regressao, gl_erro)
    
    return {
        'modelo': 'Regressão Linear Múltipla',
        'beta': beta,
        'se_beta': se_beta,
        't_beta': t_beta,
        'p_beta': p_beta,
        'r_quadrado': r_quadrado,
        'r_quadrado_ajustado': r_quadrado_ajustado,
        'estatistica_F': F,
        'p_valor_F': p_F,
        'gl_regressao': gl_regressao,
        'gl_erro': gl_erro,
        'SQT': SQT,
        'SQR': SQR,
        'SQE': SQE,
        'MSR': MSR,
        'MSE': MSE,
        'se_residuos': se_residuos,
        'y_pred': y_pred,
        'residuos': residuos
    }

# =============================================================================
# DIAGNÓSTICOS DE REGRESSÃO
# =============================================================================

def diagnostico_residuos(residuos, y_pred):
    """
    Análise diagnóstica dos resíduos.
    """
    n = len(residuos)
    
    # Resíduos padronizados
    se = np.std(residuos, ddof=1)
    residuos_padronizados = residuos / se
    
    # Teste de normalidade dos resíduos
    stat_shapiro, p_shapiro = stats.shapiro(residuos)
    
    # Teste de homocedasticidade (Breusch-Pagan simplificado)
    # H0: Variância constante
    correlacao, p_correlacao = stats.pearsonr(y_pred, residuos**2)
    
    # Durbin-Watson (autocorrelação)
    dw = np.sum(np.diff(residuos)**2) / np.sum(residuos**2)
    
    return {
        'residuos_padronizados': residuos_padronizados,
        'media_residuos': np.mean(residuos),
        'variancia_residuos': np.var(residuos),
        'shapiro_estatistica': stat_shapiro,
        'shapiro_p_valor': p_shapiro,
        'normalidade': p_shapiro > 0.05,
        'durbin_watson': dw,
        'autocorrelacao': 'Positiva' if dw < 1.5 else ('Negativa' if dw > 2.5 else 'Ausente'),
        'correlacao_heteroscedasticidade': correlacao,
        'p_heteroscedasticidade': p_correlacao,
        'homocedasticidade': p_correlacao > 0.05
    }

def influencia_observacoes(X, y, beta):
    """
    Calcula medidas de influência das observações.
    """
    n = len(y)
    X = np.asarray(X)
    y = np.asarray(y)
    
    # Adiciona intercepto
    X_design = np.column_stack([np.ones(n), X])
    
    # Hat matrix: H = X(X'X)⁻¹X'
    H = X_design @ np.linalg.inv(X_design.T @ X_design) @ X_design.T
    
    # Leverage (diagonal de H)
    leverage = np.diag(H)
    
    # Resíduos
    y_pred = X_design @ beta
    residuos = y - y_pred
    
    # Resíduos studentizados
    s2 = np.sum(residuos**2) / (n - X_design.shape[1])
    residuos_studentizados = residuos / np.sqrt(s2 * (1 - leverage))
    
    # Distância de Cook
    p = X_design.shape[1]
    cook = (residuos_studentizados**2 / p) * (leverage / (1 - leverage))
    
    return {
        'leverage': leverage,
        'residuos_studentizados': residuos_studentizados,
        'distancia_cook': cook,
        'pontos_influentes': np.where(cook > 4/n)[0]
    }

# =============================================================================
# INTERVALOS DE CONFIANÇA E PREDIÇÃO
# =============================================================================

def intervalo_confianca_coeficientes(resultado, alpha=0.05):
    """
    Calcula intervalos de confiança para os coeficientes.
    """
    beta = resultado['beta']
    se_beta = resultado['se_beta']
    gl = resultado['gl_erro']
    
    t_critico = stats.t.ppf(1 - alpha/2, gl)
    
    ic_inferior = beta - t_critico * se_beta
    ic_superior = beta + t_critico * se_beta
    
    return {
        'alpha': alpha,
        'beta': beta,
        'ic_inferior': ic_inferior,
        'ic_superior': ic_superior
    }

def intervalo_predicao(X_novo, resultado, alpha=0.05):
    """
    Calcula intervalo de predição para novas observações.
    """
    X_novo = np.asarray(X_novo)
    if X_novo.ndim == 1:
        X_novo = np.column_stack([np.ones(len(X_novo)), X_novo])
    
    beta = resultado['beta']
    MSE = resultado['MSE']
    gl = resultado['gl_erro']
    
    y_pred = X_novo @ beta
    
    # Para cada observação
    # var(ŷ + e) = var(ŷ) + var(e)
    t_critico = stats.t.ppf(1 - alpha/2, gl)
    se_pred = np.sqrt(MSE * (1 + np.sum(X_novo**2, axis=1)))  # Simplificado
    
    ic_inferior = y_pred - t_critico * se_pred
    ic_superior = y_pred + t_critico * se_pred
    
    return {
        'y_pred': y_pred,
        'ic_inferior': ic_inferior,
        'ic_superior': ic_superior
    }

# =============================================================================
# CRITÉRIOS DE SELEÇÃO DE MODELOS
# =============================================================================

def criterio_aic(n, k, SQE):
    """
    Calcula o Critério de Informação de Akaike (AIC).
    AIC = n*ln(SQE/n) + 2k
    """
    return n * np.log(SQE/n) + 2 * k

def criterio_bic(n, k, SQE):
    """
    Calcula o Critério de Informação Bayesiano (BIC).
    BIC = n*ln(SQE/n) + k*ln(n)
    """
    return n * np.log(SQE/n) + k * np.log(n)

def comparar_modelos(*resultados):
    """
    Compara múltiplos modelos usando R², AIC e BIC.
    """
    comparacao = []
    
    for i, res in enumerate(resultados):
        n = len(res['y_pred'])
        if 'beta' in res:
            k = len(res['beta'])
        else:
            k = 2  # Simples
        
        comparacao.append({
            'modelo': i + 1,
            'r_quadrado': res['r_quadrado'],
            'r_quadrado_ajustado': res['r_quadrado_ajustado'],
            'AIC': criterio_aic(n, k, res['SQE']),
            'BIC': criterio_bic(n, k, res['SQE'])
        })
    
    return pd.DataFrame(comparacao)

# =============================================================================
# MÍNIMOS QUADRADOS PONDERADOS
# =============================================================================

def regressao_ponderada(X, y, pesos):
    """
    Regressão Linear Ponderada: minimiza Σwᵢ(yᵢ - ŷᵢ)²
    
    β = (X'WX)⁻¹X'Wy
    """
    n = len(y)
    X = np.asarray(X)
    y = np.asarray(y)
    pesos = np.asarray(pesos)
    
    # Adiciona intercepto
    X_design = np.column_stack([np.ones(n), X])
    
    # Matriz de pesos
    W = np.diag(pesos)
    
    # Coeficientes
    XtWX = X_design.T @ W @ X_design
    XtWy = X_design.T @ W @ y
    beta = np.linalg.inv(XtWX) @ XtWy
    
    # Valores preditos
    y_pred = X_design @ beta
    
    # Resíduos ponderados
    residuos = y - y_pred
    SQE_ponderado = np.sum(pesos * residuos**2)
    
    return {
        'modelo': 'Regressão Ponderada',
        'beta': beta,
        'y_pred': y_pred,
        'residuos': residuos,
        'SQE_ponderado': SQE_ponderado
    }

if __name__ == "__main__":
    print("=== Módulo 06: Modelos Lineares ===")
    
    # Teste com dados sintéticos
    np.random.seed(42)
    n = 100
    x = np.random.uniform(0, 10, n)
    y = 2 + 3 * x + np.random.normal(0, 2, n)
    
    resultado = regressao_linear_simples(x, y)
    
    print("\nRegressão Linear Simples:")
    print(f"  β₀ (intercepto) = {resultado['beta_0']:.4f}")
    print(f"  β₁ (inclinação) = {resultado['beta_1']:.4f}")
    print(f"  R² = {resultado['r_quadrado']:.4f}")
    print(f"  p-valor (F) = {resultado['p_valor_F']:.6f}")
    
    diag = diagnostico_residuos(resultado['residuos'], resultado['y_pred'])
    print(f"\nDiagnósticos:")
    print(f"  Normalidade: {'Sim' if diag['normalidade'] else 'Não'}")
    print(f"  Durbin-Watson = {diag['durbin_watson']:.4f}")
