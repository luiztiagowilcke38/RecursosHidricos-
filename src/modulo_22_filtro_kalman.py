# -*- coding: utf-8 -*-
"""
Módulo 22: Filtro de Kalman
Autor: Luiz Tiago Wilcke

Predição: x̂_{t|t-1} = F_t x̂_{t-1|t-1}
Atualização: x̂_{t|t} = x̂_{t|t-1} + K_t(z_t - H_t x̂_{t|t-1})
"""

import numpy as np

class FiltroKalman:
    """Implementação do Filtro de Kalman."""
    
    def __init__(self, dim_estado, dim_obs):
        self.n = dim_estado
        self.m = dim_obs
        
        # Matrizes do modelo
        self.F = np.eye(dim_estado)      # Transição de estado
        self.H = np.eye(dim_obs, dim_estado)  # Observação
        self.Q = np.eye(dim_estado) * 0.1    # Covariância do processo
        self.R = np.eye(dim_obs) * 0.5       # Covariância da observação
        
        # Estado inicial
        self.x = np.zeros(dim_estado)
        self.P = np.eye(dim_estado)
    
    def predizer(self):
        """Etapa de predição."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()
    
    def atualizar(self, z):
        """Etapa de atualização."""
        y = z - self.H @ self.x  # Inovação
        S = self.H @ self.P @ self.H.T + self.R  # Covariância da inovação
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Ganho de Kalman
        
        self.x = self.x + K @ y
        self.P = (np.eye(self.n) - K @ self.H) @ self.P
        return self.x.copy()
    
    def filtrar(self, observacoes):
        """Aplica o filtro a uma série de observações."""
        n_obs = len(observacoes)
        estados_filtrados = np.zeros((n_obs, self.n))
        
        for t, z in enumerate(observacoes):
            self.predizer()
            estados_filtrados[t] = self.atualizar(np.atleast_1d(z))
        
        return estados_filtrados

def filtro_kalman_simples(observacoes, Q=0.1, R=0.5, x0=0, P0=1):
    """Filtro de Kalman 1D simplificado para séries temporais."""
    n = len(observacoes)
    x_filtrado = np.zeros(n)
    P = np.zeros(n)
    
    x = x0
    P_atual = P0
    
    for t in range(n):
        # Predição
        x_pred = x
        P_pred = P_atual + Q
        
        # Atualização
        K = P_pred / (P_pred + R)
        x = x_pred + K * (observacoes[t] - x_pred)
        P_atual = (1 - K) * P_pred
        
        x_filtrado[t] = x
        P[t] = P_atual
    
    return x_filtrado, P

def suavizador_rts(x_filtrado, P_filtrado, F, Q):
    """Suavizador de Rauch-Tung-Striebel (backward pass)."""
    n = len(x_filtrado)
    x_suavizado = np.zeros(n)
    x_suavizado[-1] = x_filtrado[-1]
    
    for t in range(n-2, -1, -1):
        P_pred = F * P_filtrado[t] * F + Q
        J = P_filtrado[t] * F / P_pred
        x_suavizado[t] = x_filtrado[t] + J * (x_suavizado[t+1] - F * x_filtrado[t])
    
    return x_suavizado

if __name__ == "__main__":
    print("=== Módulo 22: Filtro de Kalman ===")
    np.random.seed(42)
    obs = 50 + np.cumsum(np.random.normal(0, 1, 100)) + np.random.normal(0, 2, 100)
    filtrado, _ = filtro_kalman_simples(obs)
    print(f"RMSE: {np.sqrt(np.mean((obs - filtrado)**2)):.2f}")
