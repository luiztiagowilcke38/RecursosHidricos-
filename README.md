# Modelo Estatístico de Recursos Hídricos Brasileiros

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Autor

**Luiz Tiago Wilcke**

## Descrição

Modelo matemático-estatístico completo para análise e previsão de recursos hídricos brasileiros, utilizando:

- **Equações Diferenciais Estocásticas (SDEs)**: Ornstein-Uhlenbeck, Movimento Browniano Geométrico, CIR
- **Modelos Lineares**: Regressão Linear, Mínimos Quadrados Ordinários
- **Séries Temporais**: ARIMA/SARIMA, VAR, GARCH, Filtro de Kalman
- **Métodos Bayesianos**: MCMC, Inferência Bayesiana

## Estrutura do Projeto

```
ReservasHidricas/
├── README.md
├── requirements.txt
├── main.py
├── src/                          # 32 módulos
│   ├── modulo_01_configuracao.py
│   ├── modulo_02_carregamento_dados.py
│   ├── ...
│   └── modulo_32_integracao.py
├── dados/                        # Dados hidrológicos
└── graficos/                     # 10 gráficos gerados
```

## Módulos

### Base (1-8)
| Módulo | Descrição |
|--------|-----------|
| 01 | Configuração e Constantes |
| 02 | Carregamento de Dados |
| 03 | Pré-processamento |
| 04 | Análise Exploratória |
| 05 | SDEs Base |
| 06 | Modelos Lineares |
| 07 | Séries Temporais |
| 08 | Utilitários Matemáticos |

### Hidrológicos (9-16)
| Módulo | Descrição |
|--------|-----------|
| 09 | Modelo de Precipitação |
| 10 | Evapotranspiração (Penman-Monteith) |
| 11 | Escoamento Superficial |
| 12 | Infiltração (Horton/Green-Ampt) |
| 13 | Recarga de Aquíferos |
| 14 | Balanço Hídrico |
| 15 | Ciclo Hidrológico |
| 16 | Sazonalidade |

### Estatísticos Avançados (17-24)
| Módulo | Descrição |
|--------|-----------|
| 17 | SDE Ornstein-Uhlenbeck |
| 18 | Movimento Browniano Geométrico |
| 19 | ARIMA/SARIMA |
| 20 | VAR (Vetorial Autoregressivo) |
| 21 | GARCH |
| 22 | Filtro de Kalman |
| 23 | Regressão Bayesiana |
| 24 | MCMC |

### Previsão (25-32)
| Módulo | Descrição |
|--------|-----------|
| 25 | Previsão de Secas (SPI) |
| 26 | Previsão de Cheias |
| 27 | Previsão de Aquíferos |
| 28 | Disponibilidade Hídrica |
| 29 | Cenários Climáticos |
| 30 | Quantificação de Incertezas |
| 31 | Validação e Métricas |
| 32 | Integração Principal |

## Equações Principais

### Processo Ornstein-Uhlenbeck
```
dX(t) = θ(μ - X(t))dt + σdW(t)
```

### Balanço Hídrico
```
P - ET - Q - ΔS = 0
```

### Índice SPI (Secas)
```
SPI = (P - μ) / σ
```

### Penman-Monteith (Evapotranspiração)
```
ET = [Δ(Rn-G) + ρₐcₚ(eₛ-eₐ)/rₐ] / [Δ + γ(1 + rₛ/rₐ)]
```

## Instalação

```bash
pip install -r requirements.txt
```

## Execução

```bash
python main.py
```

## Gráficos Gerados

1. Série Temporal de Precipitação
2. Níveis de Aquíferos
3. Balanço Hídrico Mensal
4. Previsão de Secas (SPI)
5. Mapa de Correlações
6. Distribuição de Vazões
7. Decomposição de Séries Temporais
8. Modelo vs Observado
9. Simulações de Monte Carlo
10. Dashboard Integrado

## Licença

MIT License

## Contato

Luiz Tiago Wilcke
