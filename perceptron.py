import pandas as pd
import random

data = pd.read_csv("IrisPerceptron.csv")

X = data[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]].values.tolist()
y = data["Species"].values.tolist()

# parametros
alpha = 0.01
epocas = 100
pesos = [random.uniform(0, 1) for _ in range(len(X[0]))]

# funcion escalon
def escalon(valor):
    return 1 if valor >= 0 else -1

# entrenamiento
for epoca in range(epocas):
    error_total = 0.0
    
    for i in range(len(X)):
        # agregar bias
        entrada = [0] + X[i]
        salida_esperada = y[i]
        
        # calcular salida neta
        suma = sum(pesos[j] * entrada[j] for j in range(len(pesos)))
        salida = escalon(suma)
        
        # error
        error = salida_esperada - salida
        
        # actualizacion de pesos (regla delta)
        for j in range(len(pesos)):
            pesos[j] += alpha * error * entrada[j]
        
        # acumular error cuadratico
        error_total += error ** 2
    
    # imprimir resultados por época
    print(f"Epoca {epoca+1:2d} | ECM = {error_total/len(X):.4f} | Pesos = {['{:.3f}'.format(p) for p in pesos]}")

errores = 0
for i in range(len(X)):
    entrada = [1] + X[i]
    salida_esperada = y[i]
    suma = sum(pesos[j] * entrada[j] for j in range(len(pesos)))
    salida = escalon(suma)
    if salida != salida_esperada:
        errores += 1

error_pct = (errores / len(X)) * 100
acierto_pct = 100 - error_pct

print(f"\nPocerntaje de error final: {error_pct:.2f}%")
print(f"Porcentaje de acierto final: {acierto_pct:.2f}%")