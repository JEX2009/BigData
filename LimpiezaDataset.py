import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    df['longitud_comentario'] = df['comentario'].apply(len) 
    
    palabras_eliminar = ['el', 'fue', 'la', 'los', 'un', 'una']
    df['comentario'] = df['comentario'].apply(lambda x: eliminar_stop_words(x, palabras_eliminar)) 
    df['num_tokens'] = df['comentario'].apply(lambda x: len(str(x).split())) 
    
    for col in ['longitud_comentario', 'num_tokens']:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        inf = Q1 - 1.5 * IQR
        sup = Q3 + 1.5 * IQR
        df[f'is_outlier_{col}'] = (df[col] < inf) | (df[col] > sup)

    df['flag_revision'] = df['is_outlier_longitud_comentario'] | df['is_outlier_num_tokens']
    return df

def graficar_distribuciones(df):
    sns.set_theme(style="whitegrid")
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    sns.histplot(df['longitud_comentario'], kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Distribución de Longitud (Caracteres)')
    axes[0].set_xlabel('Caracteres')
    axes[0].set_ylabel('Frecuencia')
    
    sns.histplot(df['num_tokens'], kde=False, ax=axes[1], color='salmon')
    axes[1].set_title('Distribución de Cantidad de Palabras')
    axes[1].set_xlabel('Palabras')
    axes[1].set_ylabel('Frecuencia')
    
    plt.tight_layout()
    plt.savefig('distribucion_texto.png')
    plt.show()