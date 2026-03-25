from LimpiezaDataset import limpieza_dataset,graficar_distribucion
from Modelo import crear_modelo
from Vectorizar import vectorizar_datos
import pickle

df_limpio = limpieza_dataset('comentarios.json')

print("--- Resumen Estadístico ---")

print(df_limpio[['longitud_comentario', 'num_tokens']].describe()) 

print("\n--- Distribución de Sentimientos (Label) ---")

print(df_limpio['label'].value_counts(normalize=True) * 100)

print(f"\nTotal de registros marcados como atípicos: {df_limpio['flag_revision'].sum()}")
graficar_distribucion(df_limpio)

vectorizador, X, y = vectorizar_datos(df_limpio)

modelo = crear_modelo(input_dim=X.shape[1])

modelo.fit(X, y, epochs=5, verbose=1)

modelo.save("Comentarios.keras")

with open("diccionario", 'wb') as f:
        pickle.dump(vectorizador, f)