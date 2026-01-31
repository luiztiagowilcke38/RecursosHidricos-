# -*- coding: utf-8 -*-
"""
Módulo 16: Sazonalidade e Periodicidade
Autor: Luiz Tiago Wilcke

Análise de Fourier e decomposição sazonal.
"""

import numpy as np
from scipy import fft

def decomposicao_fourier(serie, n_harmonicos=3):
    """
    Decomposição de Fourier:
    X(t) = a₀ + Σ[aₙcos(nωt) + bₙsin(nωt)]
    """
    n = len(serie)
    t = np.arange(n)
    omega = 2 * np.pi / n
    
    # Coeficiente médio
    a0 = np.mean(serie)
    
    # Coeficientes de Fourier
    coeficientes = {'a0': a0, 'harmonicos': []}
    reconstruida = np.full(n, a0)
    
    for k in range(1, n_harmonicos + 1):
        an = (2/n) * np.sum(serie * np.cos(k * omega * t))
        bn = (2/n) * np.sum(serie * np.sin(k * omega * t))
        
        amplitude = np.sqrt(an**2 + bn**2)
        fase = np.arctan2(bn, an)
        
        coeficientes['harmonicos'].append({
            'k': k, 'an': an, 'bn': bn,
            'amplitude': amplitude, 'fase': fase
        })
        
        reconstruida += an * np.cos(k * omega * t) + bn * np.sin(k * omega * t)
    
    return coeficientes, reconstruida

def periodograma(serie):
    """Calcula o periodograma (espectro de potência)."""
    n = len(serie)
    fft_vals = fft.fft(serie)
    potencia = np.abs(fft_vals[:n//2])**2 / n
    frequencias = fft.fftfreq(n)[:n//2]
    periodos = 1 / (frequencias + 1e-10)
    return frequencias, periodos, potencia

def identificar_periodos_dominantes(serie, n_periodos=3):
    """Identifica os períodos dominantes na série."""
    freq, periodos, potencia = periodograma(serie)
    
    # Ordenar por potência
    indices = np.argsort(potencia)[::-1][:n_periodos]
    
    return [(periodos[i], potencia[i]) for i in indices if i > 0]

def componente_sazonal(t, amplitude, frequencia, fase=0):
    """Gera componente sazonal senoidal."""
    return amplitude * np.sin(2 * np.pi * frequencia * t + fase)

def modelo_sazonal_aditivo(t, media, amplitudes, periodos, fases=None):
    """
    Modelo sazonal aditivo:
    Y(t) = μ + Σ Aᵢsin(2πt/Pᵢ + φᵢ) + ε
    """
    if fases is None:
        fases = [0] * len(amplitudes)
    
    y = np.full(len(t), media, dtype=float)
    
    for A, P, phi in zip(amplitudes, periodos, fases):
        y += A * np.sin(2 * np.pi * t / P + phi)
    
    return y

def indices_sazonais(serie, periodo=12):
    """Calcula índices sazonais para a série."""
    n = len(serie)
    indices = np.zeros(periodo)
    contagens = np.zeros(periodo)
    
    for i, valor in enumerate(serie):
        pos = i % periodo
        indices[pos] += valor
        contagens[pos] += 1
    
    indices_medios = indices / contagens
    media_geral = np.mean(serie)
    
    return indices_medios / media_geral  # Índices relativos

def dessazonalizar(serie, periodo=12):
    """Remove componente sazonal da série."""
    indices = indices_sazonais(serie, periodo)
    serie_dessaz = np.zeros_like(serie, dtype=float)
    
    for i, valor in enumerate(serie):
        pos = i % periodo
        serie_dessaz[i] = valor / indices[pos]
    
    return serie_dessaz

def anomalia(serie, periodo=12):
    """Calcula anomalias em relação à média sazonal."""
    n = len(serie)
    medias_sazonais = np.zeros(periodo)
    contagens = np.zeros(periodo)
    
    for i, valor in enumerate(serie):
        pos = i % periodo
        medias_sazonais[pos] += valor
        contagens[pos] += 1
    
    medias_sazonais /= contagens
    
    anomalias = np.zeros(n)
    for i, valor in enumerate(serie):
        pos = i % periodo
        anomalias[i] = valor - medias_sazonais[pos]
    
    return anomalias

if __name__ == "__main__":
    print("=== Módulo 16: Sazonalidade ===")
    t = np.arange(120)
    serie = 100 + 50*np.sin(2*np.pi*t/12) + np.random.normal(0, 10, 120)
    coefs, rec = decomposicao_fourier(serie, n_harmonicos=2)
    print(f"Amplitude do 1º harmônico: {coefs['harmonicos'][0]['amplitude']:.1f}")
