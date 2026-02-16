from Modelo import crear_modelo
from Vectorizar import vectorizar_datos
import pickle
from tensorflow.keras.models import load_model

import numpy as np

def predecir_comentario(nuevo_comentario, vectorizador, modelo):
    limpio = nuevo_comentario.lower().replace("el ", "").replace("fue ", "")
    
    vector_sparce = vectorizador.transform([limpio])
    
    if vector_sparce.sum() == 0:
        return "No estudiado (Palabras desconocidas)"
    
    vector = vector_sparce.toarray()
    
    prediccion = modelo.predict(vector, verbose=0)
    probabilidad_maxima = np.max(prediccion)
    clase_final = np.argmax(prediccion)
    
    if probabilidad_maxima < 0.99: 
        return f"Dudoso (Confianza: {probabilidad_maxima:.2f})"
    
    categorias = ["Negativo", "Neutro", "Positivo"]
    return categorias[clase_final]

modelo = load_model("Comentarios.keras")

with open('diccionario', 'rb') as f:
        vectorizador = pickle.load(f)

while True:
    
    print(predecir_comentario(input("Comentario: "), vectorizador, modelo))