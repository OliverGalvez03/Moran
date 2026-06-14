import pandas as pd
import random
import math

# --------------------------
# 1. Hiperparámetros y Carga de Datos
# --------------------------
df = pd.read_csv("Iris.csv")

# Datos de entrada (Normalización)
entradas = df.iloc[:, 1:5].values.tolist()
minimos = [min(col) for col in zip(*entradas)]
maximos = [max(col) for col in zip(*entradas)]
entradas_norm = [[(x - mn) / (mx - mn) for x, mn, mx in zip(fila, minimos, maximos)] for fila in entradas]

# Dimensiones del Mapa y Parámetros
filas, columnas = 6, 6
epocas = 100
t_max = epocas # t_max es el número máximo de iteraciones [cite: 44, 65]

# Tasa de Aprendizaje (alfa)
alpha_inicial = 0.5   # Valor inicial propuesto [cite: 98]
alpha_final = 0.01    # Se define un valor final muy pequeño para la convergencia

# Rango de Vecindad (sigma)
# Se calcula como (m ó n) / 2 [Requisito previo]
vecindad_inicial = max(filas, columnas) / 2
sigma_inicial = vecindad_inicial
sigma_final = 0.1     # Se define un valor final muy pequeño para la convergencia

# Inicialización de pesos
pesos = []
for i in range(filas):
    fila = []
    for j in range(columnas):
        # El vector de pesos debe tener la misma dimensión que la entrada (4 en este caso)
        w = [random.random() for _ in range(len(entradas_norm[0]))]
        fila.append(w)
    pesos.append(fila)

# --------------------------
# 2. Funciones Clave
# --------------------------
def distancia_euclidiana(v1, v2):
    """Calcula la distancia euclidiana (Se usa para encontrar la BMU)"""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))

def mejor_unidad(x, pesos):
    """Devuelve la posición (i,j) de la BMU (Best Matching Unit)"""
    mejor = None
    distancia_minima = float("inf")
    # Una neurona será ganadora cuando su distancia euclidiana hacia el vector de entrada sea la mínima [cite: 67]
    for i in range(filas):
        for j in range(columnas):
            d = distancia_euclidiana(x, pesos[i][j])
            if d < distancia_minima:
                distancia_minima = d
                mejor = (i, j)
    return mejor

def funcion_vecindad(pos_bmu, i, j, sigma):
    """
    Calcula h_{r,s} con función gaussiana (función de vecindad) [cite: 61]
    h_rs(t) = exp(- (d(r,s)^2) / (2 * sigma(t)^2)) [cite: 62]
    """
    # d(r,s) es la distancia euclidiana entre la BMU (r) y el nodo actual (s) en la cuadrícula
    dist_cuad = (pos_bmu[0] - i) ** 2 + (pos_bmu[1] - j) ** 2
    # La vecindad es una función exponencial [cite: 77]
    return math.exp(-dist_cuad / (2 * (sigma ** 2)))

# --------------------------
# 3. Entrenamiento del SOM
# --------------------------
for epoca in range(epocas):
    # 5. Modificación de los parámetros alfa y sigma [cite: 124]

    # a) Tasa de Aprendizaje (Decaimiento Lineal) 
    # alpha(t) = alpha_0 * (1 - t / t_max)
    tasa_aprendizaje = alpha_inicial * (1 - epoca / t_max)

    # b) Rango de Vecindad (Decaimiento Exponencial/Inverso) [cite: 106]
    # sigma(t) = sigma_0 * e^(-t / t_max)
    # Nota: Usamos la alternativa exponencial que es más común en SOM y más fácil de implementar sin depender de sigma_f
    sigma = sigma_inicial * math.exp(-epoca / t_max)


    for x in entradas_norm:
        # 3. Encontrar la mejor unidad (BMU) [cite: 117]
        pos_bmu = mejor_unidad(x, pesos)

        # 4. Actualización de pesos de BMU y vecinos (Cooperación y Adaptación) [cite: 120]
        # Regla: delta_W_r = alpha(t) * h_rs(t) * (X - W_r) [cite: 21]
        for i in range(filas):
            for j in range(columnas):
                h = funcion_vecindad(pos_bmu, i, j, sigma)
                
                for k in range(len(x)):
                    # Actualización de pesos
                    pesos[i][j][k] += tasa_aprendizaje * h * (x[k] - pesos[i][j][k])

# --------------------------
# 4. Resultados
# --------------------------
asignaciones = []
for x in entradas_norm:
    pos = mejor_unidad(x, pesos)
    asignaciones.append(pos)

resultados = pd.DataFrame({
    "ID": df["Id"],
    "Especie": df["Species"],
    "BMU": asignaciones
})

print(resultados.head(15))