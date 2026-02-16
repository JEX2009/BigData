import pandas as pd

def limpieza_dataset(dataset):
    df = pd.read_json(dataset)

    negativo = ['El servicio fue lento', 'El servicio fue no recomendado','El servicio fue deficiente','El servicio fue terrible','El servicio fue malo']
    positivo = ['El servicio fue perfecto', 'El servicio fue recomendado', 'El servicio fue rapido', 'El servicio fue excelente', 'El servicio fue bueno']
    neutro = ['El servicio fue finalizado','El servicio fue entregado','El servicio fue procesado','El servicio fue el esperado','El servicio fue normal','El servicio fue completado','El servicio fue el solicitado']

    def agregar_valor(comentario):
        if comentario in negativo: return -1
        elif comentario in positivo: return 1
        else: return 0

    def eliminar_stop_words(texto, lista_negra):
        palabras = str(texto).lower().split()
        filtradas = [p for p in palabras if p not in lista_negra]
        return " ".join(filtradas).lower() 
    
    df['label'] = df['comentario'].apply(agregar_valor)
    
    palabras_eliminar = ['el', 'fue', 'la', 'los', 'un', 'una']
    
    df['comentario'] = df['comentario'].apply(lambda x: eliminar_stop_words(x, palabras_eliminar))
    
    return df
