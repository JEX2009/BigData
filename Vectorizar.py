from sklearn.feature_extraction.text import CountVectorizer

def vectorizar_datos(df):
    vectorizador = CountVectorizer(ngram_range=(1, 2))
    
    x_vectores = vectorizador.fit_transform(df['comentario']).toarray()
    
    y_etiquetas = df['label'] + 1
    
    return vectorizador, x_vectores, y_etiquetas