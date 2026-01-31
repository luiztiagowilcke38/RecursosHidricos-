# -*- coding: utf-8 -*-
"""
Módulo 15: Ciclo Hidrológico Completo
Autor: Luiz Tiago Wilcke

Integração de todos os componentes do ciclo hidrológico.
"""

import numpy as np

class CicloHidrologico:
    """Modelo integrado do ciclo hidrológico."""
    
    def __init__(self, area_bacia_km2=1000, capacidade_solo=100, CN=75):
        self.area = area_bacia_km2
        self.capacidade_solo = capacidade_solo
        self.CN = CN
        self.armazenamento_solo = capacidade_solo * 0.5
        self.nivel_aquifero = 50
    
    def processar_precipitacao(self, P):
        """Processa precipitação e calcula partição."""
        # Infiltração vs escoamento (SCS-CN simplificado)
        S = 25400 / self.CN - 254
        Ia = 0.2 * S
        
        if P > Ia:
            escoamento = (P - Ia)**2 / (P - Ia + S)
        else:
            escoamento = 0
        
        infiltracao = P - escoamento
        return infiltracao, escoamento
    
    def calcular_evapotranspiracao(self, ET_potencial):
        """Calcula ET real baseada no armazenamento do solo."""
        fator = min(1, self.armazenamento_solo / (self.capacidade_solo * 0.5))
        return ET_potencial * fator
    
    def atualizar_armazenamento_solo(self, entrada, saida):
        """Atualiza o armazenamento do solo."""
        self.armazenamento_solo = np.clip(
            self.armazenamento_solo + entrada - saida,
            0, self.capacidade_solo
        )
        # Percolação para aquífero (excesso)
        percolacao = max(0, self.armazenamento_solo - self.capacidade_solo * 0.8) * 0.1
        return percolacao
    
    def atualizar_aquifero(self, recarga, extracao=0):
        """Atualiza nível do aquífero."""
        self.nivel_aquifero += (recarga - extracao) * 0.01
    
    def simular_mes(self, P, ET_pot):
        """Simula um mês do ciclo hidrológico."""
        # Partição da precipitação
        infiltracao, escoamento = self.processar_precipitacao(P)
        
        # Evapotranspiração real
        ET_real = self.calcular_evapotranspiracao(ET_pot)
        
        # Atualizar solo
        percolacao = self.atualizar_armazenamento_solo(infiltracao, ET_real)
        
        # Atualizar aquífero
        self.atualizar_aquifero(percolacao)
        
        return {
            'precipitacao': P,
            'infiltracao': infiltracao,
            'escoamento': escoamento,
            'et_real': ET_real,
            'percolacao': percolacao,
            'armazenamento_solo': self.armazenamento_solo,
            'nivel_aquifero': self.nivel_aquifero
        }
    
    def simular_periodo(self, P_serie, ET_serie):
        """Simula múltiplos meses."""
        resultados = []
        for P, ET in zip(P_serie, ET_serie):
            resultados.append(self.simular_mes(P, ET))
        return resultados

def calcular_vazao_base(nivel_aquifero, coef_recessao=0.05):
    """Vazão de base: Qb = k * h"""
    return coef_recessao * nivel_aquifero

def tempo_resposta_bacia(area_km2, declividade_media):
    """Tempo de resposta estimado da bacia."""
    return 0.5 * (area_km2 ** 0.4) / (declividade_media ** 0.3)

if __name__ == "__main__":
    print("=== Módulo 15: Ciclo Hidrológico ===")
    ciclo = CicloHidrologico()
    P = [200, 180, 150, 80, 50, 30, 20, 30, 50, 100, 150, 200]
    ET = [140, 130, 120, 100, 80, 70, 75, 90, 110, 130, 140, 145]
    resultados = ciclo.simular_periodo(P, ET)
    print(f"Nível aquífero final: {resultados[-1]['nivel_aquifero']:.1f} m")
