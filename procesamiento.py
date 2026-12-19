
import os
import json
import string
import nltk
import math

from nltk.corpus import stopwords

from pyspark.sql import SparkSession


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


# calcula la similitud coseno
def calcular_similitud_coseno(vector1, vector2):

    producto = 0

    for palabra, valor in vector1.items():
        producto += valor * vector2.get(palabra, 0)

    norma1 = 0

    for valor in vector1.values():
        norma1 += valor ** 2

    norma1 = math.sqrt(norma1)

    norma2 = 0

    for valor in vector2.values():
        norma2 += valor ** 2

    norma2 = math.sqrt(norma2)

    denominador = norma1 * norma2

    if denominador == 0:
        return 0

    return producto / denominador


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

        # calcular las frecuencias df
        frecuencia_documental = calcular_df(documentos)

        print("Calculando pesos TF-IDF...")

        # calcular el idf
        total_documentos = len(documentos)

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

        vectores_rdd = spark.sparkContext.parallelize(vectores)

        pares_rdd = vectores_rdd.cartesian(vectores_rdd)

        similitudes_rdd = pares_rdd.map(
            lambda par: (
                par[0][0],
                par[0][1],
                par[1][0],
                par[1][1],
                calcular_similitud_coseno(
                    par[0][2],
                    par[1][2]
                )
            )
        )

        similitudes = similitudes_rdd.collect()

        # guardar la matriz
        matriz_json = []

        for id_libro, titulo, id_otro, titulo_otro, similitud in similitudes:

            fila = None

            for libro in matriz_json:

                if libro["id"] == id_libro:
                    fila = libro
                    break

            if fila is None:

                fila = {
                    "id": id_libro,
                    "titulo": titulo,
                    "similitudes": []
                }

                matriz_json.append(fila)

            fila["similitudes"].append({
                "id": id_otro,
                "titulo": titulo_otro,
                "similitud": float(similitud)
            })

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
