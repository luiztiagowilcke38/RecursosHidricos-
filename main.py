# -*- coding: utf-8 -*-
"""
Arquivo Principal de Execução
Modelo de Recursos Hídricos Brasileiros
Autor: Luiz Tiago Wilcke
"""

import sys
import os

# Adiciona o diretório src ao path para garantir importação correta
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

try:
    from modulo_32_integracao import executar_modelo
    from modulo_33_visualizacao import gerar_todos_graficos
except ImportError as e:
    print(f"Erro ao importar módulos: {e}")
    print("Verifique se a estrutura de diretórios está correta.")
    sys.exit(1)

def main():
    """
    Função principal que orquestra a execução do modelo.
    """
    print("Iniciando simulação do Modelo Hidrológico...")
    
    try:
        # Executa o modelo integrado (20 anos, região sudeste, aquífero guarani)
        resultados, modelo = executar_modelo(anos=20, regiao='sudeste', aquifero='guarani')
        
        print("\n" + "="*60)
        print("RESUMO DOS RESULTADOS")
        print("="*60)
        
        # Exibe algumas métricas principais
        dados = modelo.dados
        print(f"Volume médio de chuvas: {dados['precipitacao_mm'].mean():.2f} mm")
        print(f"Vazão média simulada: {dados['vazao_m3_s'].mean():.2f} m³/s")
        
        # Resultados de seca
        if 'secas' in resultados:
            prob_seca = resultados['secas']['probabilidade']
            print(f"Probabilidade estimada de seca: {prob_seca:.1%}")
            
        # Resultados de aquíferos
        if 'aquiferos' in resultados:
            nivel_final = resultados['aquiferos']['media'][-1]
            print(f"Nível projetado do aquífero (final): {nivel_final:.2f} m")
            
        print("="*60)
        
        # Geração de Gráficos
        gerar_todos_graficos(modelo, resultados)
        print("="*60)
        
    except Exception as e:
        print(f"Ocorreu um erro durante a execução: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
