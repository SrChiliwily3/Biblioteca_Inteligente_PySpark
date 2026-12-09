
import json
import os

ARCHIVO_VECTORES = "resultados/vectores/vectores_tfidf.json"
ARCHIVO_SIMILITUDES = "resultados/similitudes/matriz_similitud.json"


# Cargar vectores TF-IDF
def cargar_vectores():

    with open(
        ARCHIVO_VECTORES,
        "r",
        encoding="utf-8"
    ) as archivo:

        return json.load(archivo)


# Cargar matriz de similitud
def cargar_similitudes():

    with open(
        ARCHIVO_SIMILITUDES,
        "r",
        encoding="utf-8"
    ) as archivo:

        return json.load(archivo)


# Obtener palabras representativas
def obtener_palabras_representativas(id_libro, cantidad=10):

    libros = cargar_vectores()

    libro = next(
        (l for l in libros if str(l["id"]) == str(id_libro)),
        None
    )

    if libro is None:
        raise ValueError("No se encontró el libro seleccionado.")

    palabras = libro["palabras"]
    valores = libro["valores"]

    resultados = sorted(
        zip(palabras, valores),
        key=lambda x: x[1],
        reverse=True
    )

    return resultados[:cantidad]


# Clasificar nivel de similitud
def clasificar_similitud(similitud):

    porcentaje = similitud * 100

    if porcentaje < 30:
        return "Baja"

    elif porcentaje < 60:
        return "Media"

    else:
        return "Alta"


# Recomendar libros
def recomendar_libros(id_libro, cantidad=5):

    matriz = cargar_similitudes()

    libro = next(
        (l for l in matriz if str(l["id"]) == str(id_libro)),
        None
    )

    if libro is None:
        raise ValueError("No se encontró el libro seleccionado.")

    recomendaciones = []

    for otro_libro in libro["similitudes"]:

        if str(otro_libro["id"]) == str(id_libro):
            continue

        similitud = otro_libro["similitud"]

        recomendaciones.append({
            "id": otro_libro["id"],
            "titulo": otro_libro["titulo"],
            "similitud": similitud,
            "nivel": clasificar_similitud(similitud)
        })

    # Ordenar de mayor a menor similitud
    recomendaciones.sort(
        key=lambda x: x["similitud"],
        reverse=True
    )

    return recomendaciones[:cantidad]


# Obtener catálogo de libros
def obtener_catalogo():

    ruta = "libros/catalogo.json"

    with open(
        ruta,
        "r",
        encoding="utf-8"
    ) as archivo:

        return json.load(archivo)


# Ejecutar desde la terminal
if __name__ == "__main__":

    catalogo = obtener_catalogo()

    print("\nLIBROS DISPONIBLES")

    for libro in catalogo:
        print(libro["id"], "-", libro["titulo"])

    id_libro = input("\nEscribe el ID del libro: ")

    cantidad_palabras = int(
        input("¿Cuántas palabras representativas deseas? ")
    )

    cantidad_recomendaciones = int(
        input("¿Cuántas recomendaciones deseas? ")
    )

    print("\nPALABRAS REPRESENTATIVAS")

    palabras = obtener_palabras_representativas(
        id_libro,
        cantidad_palabras
    )

    for palabra, peso in palabras:
        print(f"{palabra}: {peso:.5f}")

    print("\nLIBROS RECOMENDADOS")

    recomendaciones = recomendar_libros(
        id_libro,
        cantidad_recomendaciones
    )

    for libro in recomendaciones:

        print("\nTítulo:", libro["titulo"])

        print(
            "Similitud:",
            f"{libro['similitud'] * 100:.2f}%"
        )

        print(
            "Nivel:",
            libro["nivel"]
        )
