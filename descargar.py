
import os
import re
import json
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin

URL_TOP = "https://www.gutenberg.org/browse/scores/top"

CARPETA_LIBROS = "libros"
CARPETA_PORTADAS = os.path.join("static", "portadas")

ARCHIVO_DATOS = os.path.join(CARPETA_LIBROS, "catalogo.json")

HEADERS = {
    "User-Agent": "ProyectoPySparkLibros/1.0"
}


# Obtener libros populares
def obtener_libros_populares():

    respuesta = requests.get(
        URL_TOP,
        headers=HEADERS,
        timeout=30
    )

    respuesta.raise_for_status()

    sopa = BeautifulSoup(respuesta.text, "html.parser")

    libros = []
    identificadores = set()

    for enlace in sopa.select('a[href*="/ebooks/"]'):

        ruta = enlace.get("href", "")
        coincidencia = re.search(r"/ebooks/(\d+)", ruta)

        if not coincidencia:
            continue

        identificador = coincidencia.group(1)

        if identificador in identificadores:
            continue

        titulo = enlace.get_text(" ", strip=True)

        if not titulo:
            continue

        identificadores.add(identificador)

        libros.append({
            "id": identificador,
            "titulo": titulo,
            "url": urljoin(URL_TOP, ruta)
        })

        if len(libros) == 100:
            break

    return libros


# Obtener autor
def obtener_autor(identificador, cancelar_evento=None):

    if cancelar_evento and cancelar_evento.is_set():
        return "Autor no disponible"

    url = f"https://www.gutenberg.org/ebooks/{identificador}"

    try:

        respuesta = requests.get(
            url,
            headers=HEADERS,
            timeout=20
        )

        respuesta.raise_for_status()

        if cancelar_evento and cancelar_evento.is_set():
            return "Autor no disponible"

        sopa = BeautifulSoup(respuesta.text, "html.parser")

        autor = sopa.select_one('[itemprop="creator"]')

        if autor:
            nombre = autor.get_text(" ", strip=True)

            if nombre:
                return nombre

        return "Autor no disponible"

    except requests.RequestException:

        return "Autor no disponible"


# Descargar portada
def descargar_portada(identificador, cancelar_evento=None):

    os.makedirs(CARPETA_PORTADAS, exist_ok=True)

    nombre_archivo = f"{identificador}.jpg"

    destino = os.path.join(
        CARPETA_PORTADAS,
        nombre_archivo
    )

    if os.path.exists(destino) and os.path.getsize(destino) > 100:
        return f"/static/portadas/{nombre_archivo}"

    if cancelar_evento and cancelar_evento.is_set():
        return None

    url = (
        f"https://www.gutenberg.org/cache/epub/"
        f"{identificador}/pg{identificador}.cover.medium.jpg"
    )

    try:

        respuesta = requests.get(
            url,
            headers=HEADERS,
            timeout=20
        )

        if respuesta.status_code != 200:
            return None

        contenido = respuesta.content

        if not contenido.startswith(b"\xff\xd8\xff"):
            return None

        if cancelar_evento and cancelar_evento.is_set():
            return None

        with open(destino, "wb") as archivo:
            archivo.write(contenido)

        return f"/static/portadas/{nombre_archivo}"

    except requests.RequestException:

        return None


# Buscar TXT
def buscar_txt(identificador, cancelar_evento=None):

    opciones = [
        f"https://www.gutenberg.org/ebooks/{identificador}.txt.utf-8",
        f"https://www.gutenberg.org/cache/epub/{identificador}/pg{identificador}.txt"
    ]

    for url in opciones:

        if cancelar_evento and cancelar_evento.is_set():
            return None

        try:

            partes = []

            with requests.get(
                url,
                headers=HEADERS,
                timeout=(10, 15),
                stream=True
            ) as respuesta:

                if respuesta.status_code != 200:
                    continue

                for parte in respuesta.iter_content(chunk_size=65536):

                    if cancelar_evento and cancelar_evento.is_set():
                        return None

                    if parte:
                        partes.append(parte)

            contenido = b"".join(partes)

            texto = contenido.decode(
                "utf-8-sig",
                errors="replace"
            )

            if len(texto) < 100 or "<html" in texto[:1000].lower():
                continue

            return texto

        except requests.RequestException:
            continue

    return None


# Guardar catálogo
def guardar_catalogo(descargados):

    os.makedirs(CARPETA_LIBROS, exist_ok=True)

    with open(ARCHIVO_DATOS, "w", encoding="utf-8") as archivo:

        json.dump(
            descargados,
            archivo,
            ensure_ascii=False,
            indent=4
        )


# Descargar libros
def descargar_libros(cantidad=None, cancelar_evento=None):

    if cantidad is not None:

        cantidad = int(cantidad)

        if cantidad < 1 or cantidad > 100:
            raise ValueError(
                "La cantidad debe estar entre 1 y 100."
            )

    os.makedirs(CARPETA_LIBROS, exist_ok=True)
    os.makedirs(CARPETA_PORTADAS, exist_ok=True)

    print("\nConsultando libros populares de Gutenberg...\n")

    lista_libros = obtener_libros_populares()

    descargados = []

    cancelada = False

    for libro in lista_libros:

        if cancelar_evento and cancelar_evento.is_set():
            cancelada = True
            break

        if cantidad is not None and len(descargados) >= cantidad:
            break

        identificador = libro["id"]

        nombre_archivo = f"{identificador}.txt"

        destino = os.path.join(
            CARPETA_LIBROS,
            nombre_archivo
        )

        libro["autor"] = obtener_autor(
            identificador,
            cancelar_evento
        )

        if cancelar_evento and cancelar_evento.is_set():
            cancelada = True
            break

        libro["portada"] = descargar_portada(
            identificador,
            cancelar_evento
        )

        if cancelar_evento and cancelar_evento.is_set():
            cancelada = True
            break

        if os.path.exists(destino) and os.path.getsize(destino) > 100:

            print("Libro ya existente:", libro["titulo"])

            libro["archivo"] = nombre_archivo

            descargados.append(libro)

            continue

        print("Descargando:", libro["titulo"])

        texto = buscar_txt(
            identificador,
            cancelar_evento
        )

        if cancelar_evento and cancelar_evento.is_set():
            cancelada = True
            break

        if texto is None:

            print("No se encontró el TXT. Se omite.")

            continue

        with open(destino, "w", encoding="utf-8") as archivo:
            archivo.write(texto)

        libro["archivo"] = nombre_archivo

        descargados.append(libro)

        print("Descargado correctamente.")
        print("Libros disponibles:", len(descargados))

    guardar_catalogo(descargados)

    print("\nDESCARGA FINALIZADA")

    if cancelada:
        print("La descarga fue cancelada.")

    print("Libros disponibles en el catálogo:", len(descargados))

    return {
        "libros": descargados,
        "cancelada": cancelada,
        "cantidad": len(descargados)
    }


# Ejecutar programa
if __name__ == "__main__":

    resultado = descargar_libros()

    print("Total:", resultado["cantidad"])
