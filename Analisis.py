from LimpiezaDataset import limpieza_dataset
from Modelo import crear_modelo
from Vectorizar import vectorizar_datos
import pickle

df_limpio = limpieza_dataset('comentarios.json')

vectorizador, X, y = vectorizar_datos(df_limpio)

modelo = crear_modelo(input_dim=X.shape[1])

modelo.fit(X, y, epochs=5, verbose=1)

modelo.save("Comentarios.keras")

with open("diccionario", 'wb') as f:
        pickle.dump(vectorizador, f)