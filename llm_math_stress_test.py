import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def resolver_varianza_total():
    """
    Evaluación de LLM: Cálculo de Varianza en sistema MS-HMM.
    """
    # --- 1. DERIVACIÓN PURAMENTE TEÓRICA (SymPy) ---
    print("Calculando solución analítica exacta...")
    p_A = sp.Rational(9, 10)
    p_B = sp.Rational(1, 10)
    
    mu_A, var_A = sp.Rational(0, 1), sp.Rational(1, 1)
    mu_B, var_B = sp.Rational(5, 1), sp.Rational(4, 1)
    
    # E[V[X|Y]]
    esperanza_varianzas = (p_A * var_A) + (p_B * var_B)
    
    # V[E[X|Y]]
    media_total = (p_A * mu_A) + (p_B * mu_B)
    esperanza_medias_cuadrado = (p_A * (mu_A**2)) + (p_B * (mu_B**2))
    varianza_medias = esperanza_medias_cuadrado - (media_total**2)
    
    # Varianza Total
    varianza_total_exacta = esperanza_varianzas + varianza_medias
    
    print("\n--- Resultados Teóricos ---")
    print(f"Error común del LLM (Solo E[V]): {esperanza_varianzas} ({float(esperanza_varianzas)})")
    print(f"Componente omitido (V[E]): {varianza_medias} ({float(varianza_medias)})")
    print(f"Solución Exacta: {varianza_total_exacta} ({float(varianza_total_exacta)})\n")

    # --- 2. ARSENAL GRÁFICO (Visualización de la falla del LLM) ---
    print("Generando mapa de densidad probabilística...")
    
    np.random.seed(42)
    n_samples = 100000
    
    # Generamos los datos del MS-HMM para el plot de densidad
    estados = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
    muestras_A = np.random.normal(0, 1, n_samples)
    muestras_B = np.random.normal(5, 2, n_samples) # std = sqrt(4) = 2
    datos_hibridos = np.where(estados == 0, muestras_A, muestras_B)
    
    # Configuración del gráfico
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))
    
    # Curva real del sistema MS-HMM
    sns.histplot(datos_hibridos, stat="density", bins=100, color="lightgray", alpha=0.5, edgecolor="none")
    sns.kdeplot(datos_hibridos, color="#2C3E50", linewidth=2.5, label="Ground Truth (MS-HMM Distribution)")
    
    # Curva del error del LLM (Asume media 0.5 y varianza 1.3)
    x_axis = np.linspace(-4, 11, 500)
    llm_error_dist = (1/np.sqrt(2 * np.pi * float(esperanza_varianzas))) * np.exp(-0.5 * ((x_axis - float(media_total))**2 / float(esperanza_varianzas)))
    plt.plot(x_axis, llm_error_dist, color="#E74C3C", linestyle="--", linewidth=2.5, label=f"LLM Hallucination (Var={float(esperanza_varianzas)})")
    
    # Anotaciones
    plt.title("LLM Reasoning Failure in Regime-Switching Models", fontsize=15, fontweight='bold', pad=15)
    plt.xlabel("State Value", fontsize=12)
    plt.ylabel("Probability Density", fontsize=12)
    plt.legend(fontsize=11, loc="upper right")
    
    # Resaltar la dispersión anómala
    plt.annotate(f"Anomalous Dispersion Ignored\nTrue Variance = {float(varianza_total_exacta)}", 
                 xy=(5, 0.05), xytext=(6.5, 0.15),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1.5, headwidth=8),
                 fontsize=11, fontweight='bold', color="#2C3E50")
    
    sns.despine(left=True)
    plt.tight_layout()
    
    # Guardar imagen
    plt.savefig('ms_hmm_dispersion.png', dpi=300, bbox_inches='tight')
    print("¡Visualización exportada como 'ms_hmm_dispersion.png'!")

if __name__ == "__main__":
    resolver_varianza_total()