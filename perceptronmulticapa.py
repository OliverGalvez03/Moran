import pandas as pd
import random
import math

df = pd.read_csv("Iris.csv")

X = df.iloc[:, 1:5].values.tolist()
y_labels = df.iloc[:, 5].values.tolist()

# One hot
clases = sorted(list(set(y_labels)))
y = []
for label in y_labels:
    vec = [0]*len(clases)
    vec[clases.index(label)] = 1
    y.append(vec)

n_entrada = len(X[0])
n_salida = len(clases)
n_oculta = 5               
alpha = 0.1                 
epocas = 1000

df_entrenamiento = list(zip(X, y))
random.shuffle(df_entrenamiento)

tamañoentrenamiento = int(0.8 * len(df_entrenamiento))
entrenamiento = df_entrenamiento[:tamañoentrenamiento]
prueba = df_entrenamiento[tamañoentrenamiento:]

X_entrenamiento, Y_entrenamiento = zip(*entrenamiento)
X_prueba, Y_prueba = zip(*prueba)

# Sigmoide
def sigmoide(x):
    return 1 / (1 + math.exp(-x))

def sigmoidederivada(x):
    return x * (1 - x)

def iniciar_pesos(n_in, n_out):
    return [[random.uniform(0, 1) for _ in range(n_in + 1)] for _ in range(n_out)]

capas = []
entrada_actual = n_entrada
capas.append(iniciar_pesos(entrada_actual, n_oculta))
entrada_actual = n_oculta
capas.append(iniciar_pesos(entrada_actual, n_salida))

# FeedForward
def feedforward(x):
    salida = x
    salidas_por_capa = []

    # bias
    for pesos_capa in capas:
        entrada_con_bias = salida + [1]
        nueva_salida = []
        for w in pesos_capa:
            suma = sum(w[j] * entrada_con_bias[j] for j in range(len(w)))
            nueva_salida.append(sigmoide(suma))
        salida = nueva_salida
        salidas_por_capa.append(salida)
    
    return salidas_por_capa

# Backpropagation
def backprop(x, y_real):
    salidas = feedforward(x)
    pred = salidas[-1]

    errores = [0] * len(capas)

    errores[-1] = [(y_real[i] - pred[i]) * sigmoidederivada(pred[i]) for i in range(len(pred))]

    for l in reversed(range(len(capas) - 1)):
        errores[l] = []
        for i in range(len(salidas[l])):
            error = 0
            for j in range(len(capas[l+1])):
                error += errores[l+1][j] * capas[l+1][j][i]
            errores[l].append(error * sigmoidederivada(salidas[l][i]))

    # Actualizar pesos
    entrada_capa = x
    for l in range(len(capas)):
        if l > 0:
            entrada_capa = salidas[l-1]
        entrada_capa = entrada_capa + [1]  # bias
        for i in range(len(capas[l])):
            for j in range(len(entrada_capa)):
                capas[l][i][j] += alpha * errores[l][i] * entrada_capa[j]

    return pred

# Entrenamiento
for epoca in range(epocas):
    combined = list(zip(X_entrenamiento, Y_entrenamiento))
    random.shuffle(combined)
    X_shuffled, y_shuffled = zip(*combined)

    error_total = 0
    for i in range(len(X_shuffled)):
        salida_predict = backprop(list(X_shuffled[i]), list(y_shuffled[i]))
        error_total += sum((y_shuffled[i][j]-salida_predict[j])**2 for j in range(len(y_shuffled[i])))
    
    if epoca % 100 == 0:
        print(f"Epoca {epoca+1}, ECM={error_total/len(X_entrenamiento):.4f}")

# evaluacion
aciertos = 0
for i in range(len(X_prueba)):
    salida = feedforward(list(X_prueba[i]))[-1]
    predict = salida.index(max(salida))
    real = Y_prueba[i].index(1)
    if predict == real:
        aciertos += 1

print(f"\nError Final = {error_total/len(X):.4f}")
print(f"Porcentaje de acierto = {(aciertos/len(X_prueba))*100:.2f}%")