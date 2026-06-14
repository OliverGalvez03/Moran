import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
#from numpy.linalg import pinv

df = pd.read_csv("Iris.csv")

entradas = df.iloc[:, 1:5].values
etiquetas = df["Species"].values

# Hiperparametros
neuronas_ocultas = int(input("Ingrese el numero de neuronas radiales: "))
tasa_aprendizaje = float(input("Ingrese la tasa de aprendizaje: "))
epocas = int(input("Ingrese el numero maximo de epocas: "))

# Codificar etiquetas
encoder = LabelEncoder()
salidas = encoder.fit_transform(etiquetas)
salidas_onehot = np.eye(len(np.unique(salidas)))[salidas]

# Dividir dataset 80/20
X_train, X_test, y_train, y_test = train_test_split(
    entradas, salidas_onehot, test_size=0.2, random_state=42, stratify=salidas
)

# Normalizacion
minimos = X_train.min(axis = 0)
maximos = X_train.max(axis = 0)

def normalizar(X):
    return (X - minimos) / (maximos - minimos)

X_train = normalizar(X_train)
X_test = normalizar(X_test)

# K-means para calcular los centros
kmeans = KMeans(n_clusters = neuronas_ocultas, random_state = 0)
kmeans.fit(X_train)
centros = kmeans.cluster_centers_

# Calcular desviaciones de sigma
desviaciones = []
for i in range(neuronas_ocultas):
    distancias_centros = [np.linalg.norm(centros[i] - centros[j]) 
                          for j in range(neuronas_ocultas) if j != i]
    sigma = np.mean(distancias_centros)
    desviaciones.append(sigma)
desviaciones = np.array(desviaciones)

# Funcion RBF
def rbf(x, centro, sigma):
    return np.exp(-np.linalg.norm(x - centro) ** 2 / (2 * sigma ** 2))

def calcular_Z(X):
    Z = np.zeros((X.shape[0], neuronas_ocultas))
    for i, x in enumerate(X):
        for j, centro in enumerate(centros):
            Z[i, j] = rbf(x, centro, desviaciones[j])
    return Z

# Entrenamiento supervisado
Z_train = calcular_Z(X_train)
W = np.random.rand(neuronas_ocultas, y_train.shape[1])  # pesos iniciales

for epoca in range(epocas):
    # salida actual
    salida = Z_train.dot(W)
    error = y_train - salida
    # actualizar pesos
    W += tasa_aprendizaje * Z_train.T.dot(error) / len(X_train)

# Entrenamiento
salida_train = Z_train.dot(W)
pred_train = np.argmax(salida_train, axis=1)
real_train = np.argmax(y_train, axis=1)
acc_train = np.mean(pred_train == real_train) * 100

# Prueba
Z_test = calcular_Z(X_test)
salida_test = Z_test.dot(W)
pred_test = np.argmax(salida_test, axis=1)
real_test = np.argmax(y_test, axis=1)
acc_test = np.mean(pred_test == real_test) * 100

print(f"Porcentaje de acierto: {acc_test:.2f}%")