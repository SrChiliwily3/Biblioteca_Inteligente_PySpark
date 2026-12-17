import os
import json
import string
import nltk
import numpy as np

from nltk.corpus import stopwords

from pyspark.sql import SparkSession
from pyspark.ml.feature import CountVectorizer, IDF

# carpetas
CARPETA_LIBROS = "libros"
CARPETA_VECTORES = "resultados/vectores"
CARPETA_SIMILITUDES = "resultados/similitudes"

ARCHIVO_CATALOGO = os.path.join(
    CARPETA_LIBROS,
    "catalogo.json"
)


# crea la sesion de spark
def crear_spark():

    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("BibliotecaInteligente")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


# limpia el texto del libro
def limpiar_texto(texto, palabras_vacias):

    texto = texto.lower()

    # quitar signos
    tabla = str.maketrans("", "", string.punctuation)
    texto = texto.translate(tabla)

    palabras = texto.split()

    # quitar numeros y stopwords
    palabras_limpias = [
        palabra
        for palabra in palabras
        if palabra.isalpha()
        and palabra not in palabras_vacias
    ]

    return palabras_limpias


# calcula el tf de cada palabra
def calcular_tf(palabras):

    frecuencias = {}

    total_palabras = len(palabras)

    if total_palabras == 0:
        return {}

    for palabra in palabras:

        if palabra not in frecuencias:
            frecuencias[palabra] = 0

        frecuencias[palabra] += 1

    tf = {}

    for palabra, cantidad in frecuencias.items():

        tf[palabra] = cantidad / total_palabras

    return tf


# lee los libros del catalogo
def cargar_libros():

    if not os.path.exists(ARCHIVO_CATALOGO):
        raise FileNotFoundError(
            "No se encontró el catálogo de libros."
        )

    with open(
        ARCHIVO_CATALOGO,
        "r",
        encoding="utf-8"
    ) as archivo:

        catalogo = json.load(archivo)

    libros = []

    for libro in catalogo:

        ruta = os.path.join(
            CARPETA_LIBROS,
            libro["archivo"]
        )

        if not os.path.exists(ruta):
            print("Archivo no encontrado:", ruta)
            continue

        with open(
            ruta,
            "r",
            encoding="utf-8",
            errors="replace"
        ) as archivo:

            contenido = archivo.read()

        libros.append({
            "id": libro["id"],
            "titulo": libro["titulo"],
            "texto": contenido
        })

    return libros


# calcula tf-idf y la similitud entre libros
def calcular_tfidf():

    os.makedirs(CARPETA_VECTORES, exist_ok=True)
    os.makedirs(CARPETA_SIMILITUDES, exist_ok=True)

    # stopwords en ingles
    try:
        palabras_vacias = set(stopwords.words("english"))

    except LookupError:
        nltk.download("stopwords")
        palabras_vacias = set(stopwords.words("english"))

    libros = cargar_libros()

    if len(libros) < 2:
        raise ValueError(
            "Se necesitan al menos dos libros para calcular similitudes."
        )

    print("\nLibros encontrados:", len(libros))

    # limpiar los textos
    documentos = []

    for i, libro in enumerate(libros, start=1):

        print(
            f"Preparando libro {i}/{len(libros)}: "
            f"{libro['titulo']}"
        )

        palabras = limpiar_texto(
            libro["texto"],
            palabras_vacias
        )

        if not palabras:
            print("Libro sin palabras útiles. Se omite.")
            continue

        documentos.append({
            "id": libro["id"],
            "titulo": libro["titulo"],
            "palabras": palabras
        })

    if len(documentos) < 2:
        raise ValueError(
            "No hay suficientes libros con contenido válido."
        )

    print("\nLibros preparados:", len(documentos))

    spark = crear_spark()

    try:

        # crear el dataframe
        datos = [
            (
                libro["id"],
                libro["titulo"],
                libro["palabras"]
            )
            for libro in documentos
        ]

        df = spark.createDataFrame(
            datos,
            ["id", "titulo", "palabras"]
        )

        print("\nCalculando frecuencias de palabras...")

        # cuenta las palabras
        vectorizador = CountVectorizer(
            inputCol="palabras",
            outputCol="frecuencias",
            minDF=1.0
        )

        modelo_vectorizador = vectorizador.fit(df)

        df_frecuencias = modelo_vectorizador.transform(df)

        print("Calculando pesos TF-IDF...")

        # calcula el idf
        calculador_idf = IDF(
            inputCol="frecuencias",
            outputCol="tfidf"
        )

        modelo_idf = calculador_idf.fit(df_frecuencias)

        df_resultado = modelo_idf.transform(df_frecuencias)

        vocabulario = modelo_vectorizador.vocabulary

        # sacar los vectores
        resultados = df_resultado.select(
            "id",
            "titulo",
            "tfidf"
        ).collect()

        vectores = []

        for fila in resultados:

            vector = fila["tfidf"].toArray()

            vectores.append({
                "id": fila["id"],
                "titulo": fila["titulo"],
                "vector": vector
            })

        # guardar los vectores
        datos_vectores = []

        for libro in vectores:

            datos_vectores.append({
                "id": libro["id"],
                "titulo": libro["titulo"],
                "palabras": vocabulario,
                "valores": libro["vector"].tolist()
            })

        archivo_vectores = os.path.join(
            CARPETA_VECTORES,
            "vectores_tfidf.json"
        )

        with open(
            archivo_vectores,
            "w",
            encoding="utf-8"
        ) as archivo:

            json.dump(
                datos_vectores,
                archivo,
                ensure_ascii=False
            )

        print("Vectores TF-IDF guardados correctamente.")

        # similitud coseno
        print("\nCalculando matriz de similitud...")

        matriz = np.array([
            libro["vector"]
            for libro in vectores
        ])

        normas = np.linalg.norm(matriz, axis=1)

        denominador = np.outer(normas, normas)

        matriz_similitud = np.divide(
            matriz @ matriz.T,
            denominador,
            out=np.zeros_like(denominador),
            where=denominador != 0
        )

        # guardar la matriz
        matriz_json = []

        for i, libro in enumerate(vectores):

            fila = {
                "id": libro["id"],
                "titulo": libro["titulo"],
                "similitudes": []
            }

            for j, otro_libro in enumerate(vectores):

                fila["similitudes"].append({
                    "id": otro_libro["id"],
                    "titulo": otro_libro["titulo"],
                    "similitud": float(
                        matriz_similitud[i][j]
                    )
                })

            matriz_json.append(fila)

        archivo_similitudes = os.path.join(
            CARPETA_SIMILITUDES,
            "matriz_similitud.json"
        )

        with open(
            archivo_similitudes,
            "w",
            encoding="utf-8"
        ) as archivo:

            json.dump(
                matriz_json,
                archivo,
                ensure_ascii=False
            )

        # mostrar resultados
        print("\n================================")
        print("PROCESAMIENTO FINALIZADO")
        print("================================")

        print("Libros procesados:", len(vectores))
        print("Palabras en vocabulario:", len(vocabulario))

        print("Vectores guardados en:")
        print(archivo_vectores)

        print("Matriz guardada en:")
        print(archivo_similitudes)

    finally:
        spark.stop()


if __name__ == "__main__":
    calcular_tfidf()