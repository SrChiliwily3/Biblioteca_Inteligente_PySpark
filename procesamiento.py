
import os
import json
import string
import math

from pyspark.sql import SparkSession


# carpetas
CARPETA_LIBROS = "libros"
CARPETA_VECTORES = "resultados/vectores"
CARPETA_SIMILITUDES = "resultados/similitudes"

ARCHIVO_CATALOGO = os.path.join(
    CARPETA_LIBROS,
    "catalogo.json"
)


# palabras vacias de los libros
PALABRAS_VACIAS = {
    "the", "a", "an", "is", "are", "was", "were",
    "be", "been", "being", "and", "or", "but",
    "of", "in", "on", "at", "to", "for", "from",
    "with", "by", "about", "as", "it", "its",
    "this", "that", "these", "those", "he", "she",
    "they", "we", "you", "i", "me", "my", "his",
    "her", "their", "our", "your", "not", "no",
    "do", "does", "did", "have", "has", "had",
    "what", "which", "who", "when", "where", "how",
    "if", "then", "than", "so", "too", "very",
    "can", "could", "would", "should", "will",
    "shall", "may", "might", "must", "also",
    "there", "here", "some", "any", "all", "each",
    "every", "both", "few", "many", "much", "more",
    "most", "other", "another", "such", "only",
    "own", "same", "again", "once", "while",
    "because", "before", "after", "above", "below",
    "between", "under", "over", "into", "through",
    "during", "without", "within", "against",
    "until", "upon", "off", "out", "up", "down",
    "am", "been", "being", "does", "doing",
    "did", "done", "having", "has", "had",
    "him", "himself", "herself", "itself",
    "themselves", "ourselves", "yourself",
    "yourselves", "myself", "themselves",
    "one", "two", "three", "four", "five"
}


# crea la sesion de spark
def crear_spark():

    spark = (
        SparkSession.builder
        .master("local[2]")
        .appName("BibliotecaInteligente")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("ERROR")

    return spark


# limpia el texto del libro
def limpiar_texto(texto):

    texto = texto.lower()

    # quitar signos
    tabla = str.maketrans("", "", string.punctuation)
    texto = texto.translate(tabla)

    palabras = texto.split()

    # quitar numeros y palabras vacias
    palabras_limpias = [
        palabra
        for palabra in palabras
        if palabra.isalpha()
        and palabra not in PALABRAS_VACIAS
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


# calcula el df de cada palabra
def calcular_df(documentos):

    frecuencia_documental = {}

    for documento in documentos:

        palabras_unicas = set(documento["palabras"])

        for palabra in palabras_unicas:

            if palabra not in frecuencia_documental:
                frecuencia_documental[palabra] = 0

            frecuencia_documental[palabra] += 1

    return frecuencia_documental


# calcula el idf de cada palabra
def calcular_idf(frecuencia_documental, total_documentos):

    idf = {}

    for palabra, df in frecuencia_documental.items():

        idf[palabra] = math.log(
            total_documentos / df
        )

    return idf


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

        palabras = limpiar_texto(libro["texto"])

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

    # calcular las frecuencias df
    frecuencia_documental = calcular_df(documentos)

    total_documentos = len(documentos)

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

        # calcular las frecuencias tf
        rdd = df.select(
            "id",
            "titulo",
            "palabras"
        ).rdd

        documentos_rdd = rdd.map(
            lambda fila: (
                fila["id"],
                fila["titulo"],
                calcular_tf(fila["palabras"])
            )
        ).cache()

        print("Calculando pesos TF-IDF...")

        # calcular el idf
        idf = calcular_idf(
            frecuencia_documental,
            total_documentos
        )

        # calcular los vectores tf-idf
        vocabulario = sorted(frecuencia_documental.keys())

        idf_broadcast = spark.sparkContext.broadcast(idf)

        vectores_rdd = documentos_rdd.map(
            lambda fila: (
                fila[0],
                fila[1],
                {
                    palabra: valor * idf_broadcast.value[palabra]
                    for palabra, valor in fila[2].items()
                }
            )
        )

        vectores = vectores_rdd.collect()

        # sacar los vectores
        resultados = []

        for id_libro, titulo, vector in vectores:

            valores = [
                vector.get(palabra, 0.0)
                for palabra in vocabulario
            ]

            resultados.append({
                "id": id_libro,
                "titulo": titulo,
                "vector": valores
            })

        # guardar los vectores
        datos_vectores = []

        for libro in resultados:

            datos_vectores.append({
                "id": libro["id"],
                "titulo": libro["titulo"],
                "palabras": vocabulario,
                "valores": libro["vector"]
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

        matriz = [
            libro["vector"]
            for libro in resultados
        ]

        normas = []

        for vector in matriz:

            suma = 0

            for valor in vector:
                suma += valor ** 2

            normas.append(math.sqrt(suma))

        matriz_similitud = []

        for i, vector in enumerate(matriz):

            fila_similitud = []

            for j, otro_vector in enumerate(matriz):

                producto = 0

                for k in range(len(vector)):
                    producto += vector[k] * otro_vector[k]

                denominador = normas[i] * normas[j]

                if denominador != 0:
                    similitud = producto / denominador
                else:
                    similitud = 0

                fila_similitud.append(similitud)

            matriz_similitud.append(fila_similitud)

        # guardar la matriz
        matriz_json = []

        for i, libro in enumerate(resultados):

            fila = {
                "id": libro["id"],
                "titulo": libro["titulo"],
                "similitudes": []
            }

            for j, otro_libro in enumerate(resultados):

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

        print("Libros procesados:", len(resultados))
        print("Palabras en vocabulario:", len(vocabulario))

        print("Vectores guardados en:")
        print(archivo_vectores)

        print("Matriz guardada en:")
        print(archivo_similitudes)

        documentos_rdd.unpersist()
        idf_broadcast.destroy()

    finally:
        spark.stop()


if __name__ == "__main__":
    calcular_tfidf()
