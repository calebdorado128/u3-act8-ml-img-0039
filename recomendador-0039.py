# Hecho por Caleb Dorado NC = 0039
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

os.makedirs("datos-0039", exist_ok=True)
# NL = 15, Problema 15: Segmentación de rostros en videovigilancia por distancia
datos_rostros = {
    "Face_ID": [f"FC-{i:03d}" for i in range(1, 13)],
    "Area_Rostro_Px": [900, 1100, 950, 1050, 25000, 28000, 26500, 30000, 6400, 7200, 6000, 6800],
    "Confianza_Detector": [0.55, 0.58, 0.52, 0.60, 0.98, 0.99, 0.97, 0.99, 0.82, 0.85, 0.80, 0.84],
    "Zona_Camara": ["Fondo", "Entrada Lejos", "Fondo", "Pasillo", "Torniquete", "Cajero", "Puerta", "Torniquete", "Lobby", "Mostrador", "Lobby", "Pasillo Medio"]
}

df = pd.DataFrame(datos_rostros)
df.to_csv("datos-0039/rostros.csv", index=False)
print("--- DATOS ORIGINALES DE ROSTROS ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Area_Rostro_Px", "Confianza_Detector"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos (clusters) de rostros
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada rostro a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- ROSTROS AGRUPADOS POR EL MODELO ---")
print(df[["Face_ID", "Area_Rostro_Px", "Confianza_Detector", "Segmento"]])

# Diccionario de recomendaciones estratégicas por segmento detectado
catalogo_acciones = {
    0: "Distancia Media: Monitoreo estándar y seguimiento de trayectoria",
    1: "Primer Plano (Cerca): Ejecutar reconocimiento facial biométrico completo",
    2: "Larga Distancia (Lejos): Aplicar filtro de super-resolución o zoom óptico"
}

# Mapeamos la recomendación según el segmento asignado
df["Accion_Sistema"] = df["Segmento"].map(catalogo_acciones)

print("\n--- SISTEMA DE VIDEOVIGILANCIA ACTIVO ---")
for _, fila in df.iterrows():
    print(
        f"Rostro {fila['Face_ID']} (Grupo {fila['Segmento']} - {fila['Zona_Camara']}) -> Acción: {fila['Accion_Sistema']}"
    )

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Confianza_Detector",
    y="Area_Rostro_Px",
    hue="Segmento",
    palette="viridis",
    s=150,
)

plt.title("Segmentación de Rostros en Videovigilancia por Distancia 0039", fontsize=14)
plt.xlabel("Confianza del Detector (0.0 - 1.0)", fontsize=11)
plt.ylabel("Área del Rostro (Píxeles²)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

print("Hecho por Caleb Dorado NC = 0039")