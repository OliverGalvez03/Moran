import pandas as pd
import random
import math
import matplotlib.pyplot as plt

df = pd.read_csv("Iris.csv")

entradas = df.iloc[:, 1:5].values.tolist()
especies = df["Species"].tolist()

# hiperparametros
filas, columnas = 8, 8
alpha = float(input("Ingrese la tasa de aprendizaje: "))
vecindad_inicial = float(input("Ingrese el valor de sigma: "))
epocas = int(input("Ingrese el numero de epocas: "))

# normalizar
minimos = [min(col) for col in zip(*entradas)]
maximos = [max(col) for col in zip(*entradas)]
entradas_norm = [[(x - mn) / (mx - mn) for x, mn, mx in zip(fila, minimos, maximos)] for fila in entradas]

# inicializar pesos
pesos = []
for i in range(filas):
    fila = []
    for j in range(columnas):
        w = [random.random() for _ in range(len(entradas_norm[0]))]
        fila.append(w)
    pesos.append(fila)

# funciones
def distancia_euclidiana(v1, v2):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(v1, v2)))
 
def mejor_unidad(x, pesos):
    mejor = None
    distancia_minima = float("inf")
    for i in range(filas):
        for j in range(columnas):
            d = distancia_euclidiana(x, pesos[i][j])
            if d < distancia_minima:
                distancia_minima = d
                mejor = (i, j)
    return mejor

def funcion_vecindad(pos_bmu, i, j, sigma):
    dist_cuad = (pos_bmu[0] - i) ** 2 + (pos_bmu[1] - j) ** 2
    return math.exp(-dist_cuad / (2 * (sigma ** 2)))

# graficar
plt.ion()
fig, ax = plt.subplots(figsize=(6,6))
colores = {
    "Iris-setosa": "blue",
    "Iris-versicolor": "green",
    "Iris-virginica": "orange"
}

def actualizar_grafica(data, labels, pesos, epoca):
    ax.clear()
    
    for (p, especie) in zip(data, labels):
        ax.scatter(p[0], p[1], c=colores[especie], edgecolors="k", alpha=0.7, label=especie)

    handles, labels_leg = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_leg, handles))
    ax.legend(by_label.values(), by_label.keys())

    # neuronas y conexiones
    for i in range(filas):
        for j in range(columnas):
            xw, yw = pesos[i][j][0], pesos[i][j][1]
            ax.scatter(xw, yw, c="red", marker="x", s=80)
            if j < columnas-1:
                ax.plot([xw, pesos[i][j+1][0]], [yw, pesos[i][j+1][1]], "k-", linewidth=0.5)
            if i < filas-1:
                ax.plot([xw, pesos[i+1][j][0]], [yw, pesos[i+1][j][1]], "k-", linewidth=0.5)

    ax.set_title(f"SOM - Época {epoca+1}")
    plt.pause(0.1)

#entrenamiento
for epoca in range(epocas):
    tasa_aprendizaje = alpha * (1 - epoca / epocas)
    sigma = vecindad_inicial * (1 - epoca / epocas)

    for x in entradas_norm:
        pos_bmu = mejor_unidad(x, pesos)
        for i in range(filas):
            for j in range(columnas):
                h = funcion_vecindad(pos_bmu, i, j, sigma)
                for k in range(len(x)):
                    pesos[i][j][k] += tasa_aprendizaje * h * (x[k] - pesos[i][j][k])

    actualizar_grafica(entradas_norm, especies, pesos, epoca)

plt.ioff()
plt.show()

# asignaciones finales
#neuronas ganadoras
asignaciones = []
for x in entradas_norm:
    pos = mejor_unidad(x, pesos)
    asignaciones.append(pos)

resultados = pd.DataFrame({
    "ID": df["Id"],
    "Especie": df["Species"],
    "BMU": asignaciones
})

print(resultados.head(25))