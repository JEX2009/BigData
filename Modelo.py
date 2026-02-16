import tensorflow as tf
from tensorflow.keras import layers, models,Input

def crear_modelo(input_dim):
    model = models.Sequential([
        Input(shape=(input_dim,)),
        layers.Dense(16, activation='relu', input_shape=(input_dim,)),
        layers.Dense(8, activation='relu'),
        layers.Dense(3, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model