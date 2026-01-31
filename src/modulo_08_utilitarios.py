# -*- coding: utf-8 -*-
"""
Módulo 08: Utilitários Matemáticos
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from scipy import integrate, fft
from scipy.special import gamma as gamma_func

# Integração numérica
def integral_trapezio(f, a, b, n=100):
    """Regra do Trapézio: ∫f(x)dx ≈ h/2[f(a) + 2Σf(xᵢ) + f(b)]"""
    x = np.linspace(a, b, n+1)
    y = f(x)
    h = (b - a) / n
    return h * (0.5*y[0] + np.sum(y[1:-1]) + 0.5*y[-1])

def integral_simpson(f, a, b, n=100):
    """Regra de Simpson: ∫f(x)dx ≈ h/3[f(a) + 4Σf(x_impar) + 2Σf(x_par) + f(b)]"""
    if n % 2 == 1: n += 1
    x = np.linspace(a, b, n+1)
    y = f(x)
    h = (b - a) / n
    return h/3 * (y[0] + 4*np.sum(y[1:-1:2]) + 2*np.sum(y[2:-2:2]) + y[-1])

# Transformadas de Fourier
def transformada_fourier(serie):
    """Calcula a FFT e retorna frequências e amplitudes."""
    n = len(serie)
    fft_vals = fft.fft(serie)
    freqs = fft.fftfreq(n)
    return freqs[:n//2], np.abs(fft_vals[:n//2]) * 2/n

def espectro_potencia(serie):
    """Calcula o espectro de potência."""
    freqs, amplitudes = transformada_fourier(serie)
    return freqs, amplitudes**2

# Derivadas numéricas
def derivada_central(f, x, h=1e-5):
    """Derivada: f'(x) ≈ [f(x+h) - f(x-h)] / 2h"""
    return (f(x + h) - f(x - h)) / (2 * h)

def derivada_segunda(f, x, h=1e-5):
    """Segunda derivada: f''(x) ≈ [f(x+h) - 2f(x) + f(x-h)] / h²"""
    return (f(x + h) - 2*f(x) + f(x - h)) / (h**2)

def gradiente(f, x, h=1e-5):
    """Gradiente numérico para funções multivariadas."""
    x = np.asarray(x)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        x_plus = x.copy(); x_plus[i] += h
        x_minus = x.copy(); x_minus[i] -= h
        grad[i] = (f(x_plus) - f(x_minus)) / (2*h)
    return grad

# Funções especiais
def funcao_gamma(x):
    """Função Gamma: Γ(x) = ∫₀^∞ t^(x-1)e^(-t)dt"""
    return gamma_func(x)

def funcao_beta(a, b):
    """Função Beta: B(a,b) = Γ(a)Γ(b)/Γ(a+b)"""
    return gamma_func(a) * gamma_func(b) / gamma_func(a + b)

# Álgebra linear
def norma_vetor(v, p=2):
    """Norma Lp: ||v||_p = (Σ|vᵢ|^p)^(1/p)"""
    return np.sum(np.abs(v)**p)**(1/p)

def produto_interno(u, v):
    """Produto interno: <u,v> = Σuᵢvᵢ"""
    return np.dot(u, v)

def matriz_jacobiana(funcs, x, h=1e-5):
    """Calcula a matriz Jacobiana numericamente."""
    m = len(funcs)
    n = len(x)
    J = np.zeros((m, n))
    for i, f in enumerate(funcs):
        for j in range(n):
            x_plus = x.copy(); x_plus[j] += h
            x_minus = x.copy(); x_minus[j] -= h
            J[i, j] = (f(x_plus) - f(x_minus)) / (2*h)
    return J

# Interpolação
def interpolacao_linear(x, y, x_novo):
    """Interpolação linear."""
    return np.interp(x_novo, x, y)

def interpolacao_lagrange(x, y, x_novo):
    """Interpolação de Lagrange."""
    n = len(x)
    resultado = 0
    for i in range(n):
        termo = y[i]
        for j in range(n):
            if i != j:
                termo *= (x_novo - x[j]) / (x[i] - x[j])
        resultado += termo
    return resultado

if __name__ == "__main__":
    print("=== Módulo 08: Utilitários Matemáticos ===")
    f = lambda x: x**2
    print(f"∫x²dx de 0 a 1 (Simpson) = {integral_simpson(f, 0, 1):.6f}")
