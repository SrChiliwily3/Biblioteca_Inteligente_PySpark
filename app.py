
from flask import Flask, render_template, request, jsonify

import os
import json
import threading

from descargar import descargar_libros
from procesamiento import calcular_tfidf
from recomendaciones import (
    obtener_catalogo,
    obtener_palabras_representativas,
    recomendar_libros
)

app = Flask(__name__)


# =====================================
# CONTROL DE DESCARGAS
# =====================================

evento_cancelacion = threading.Event()
bloqueo_descarga = threading.Lock()
descarga_activa = False


# =====================================
# FUNCIONES AUXILIARES
# =====================================

def cargar_catalogo_completo():

    archivo_catalogo = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "libros",
        "catalogo.json"
    )

    if not os.path.exists(archivo_catalogo):
        return []

    with open(
        archivo_catalogo,
        "r",
        encoding="utf-8"
    ) as archivo:

        libros = json.load(archivo)

    for libro in libros:

        identificador = str(libro.get("id", ""))

        portada = libro.get("portada")

        if not portada:

            ruta_portada = os.path.join(
                os.path.dirname(os.path.abspath(__file__)),
                "static",
                "portadas",
                f"{identificador}.jpg"
            )

            if os.path.exists(ruta_portada):
                portada = f"/static/portadas/{identificador}.jpg"

        libro["portada"] = portada

        if not libro.get("autor"):
            libro["autor"] = "Autor no disponible"

    return libros


def agregar_portadas_recomendaciones(recomendaciones):

    catalogo = cargar_catalogo_completo()

    libros_por_id = {
        str(libro.get("id")): libro
        for libro in catalogo
    }

    resultado = []

    for recomendacion in recomendaciones:

        libro = dict(recomendacion)

        identificador = str(libro.get("id", ""))

        datos_libro = libros_por_id.get(
            identificador,
            {}
        )

        libro["portada"] = datos_libro.get("portada")

        libro["autor"] = datos_libro.get(
            "autor",
            "Autor no disponible"
        )

        resultado.append(libro)

    return resultado


# =====================================
# PÁGINA PRINCIPAL
# =====================================

@app.route("/")
def inicio():

    return render_template("index.html")


# =====================================
# OBTENER LIBROS DISPONIBLES
# =====================================

@app.route("/api/libros", methods=["GET"])
def libros_disponibles():

    try:

        libros = cargar_catalogo_completo()

        return jsonify(libros)

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# =====================================
# LECTOR DE LIBROS
# =====================================

@app.route("/api/leer/<int:identificador>", methods=["GET"])
def leer_libro(identificador):

    try:

        # Obtener la ubicación del proyecto
        carpeta_proyecto = os.path.dirname(
            os.path.abspath(__file__)
        )

        # Ubicar el archivo TXT
        ruta = os.path.join(
            carpeta_proyecto,
            "libros",
            f"{identificador}.txt"
        )

        # Comprobar que el libro existe
        if not os.path.isfile(ruta):

            return jsonify({
                "error": "El libro no está disponible o no ha sido descargado."
            }), 404

        # Obtener la página solicitada
        try:

            pagina = int(
                request.args.get("pagina", 1)
            )

        except (ValueError, TypeError):

            pagina = 1

        pagina = max(1, pagina)

        # Leer el contenido del libro
        with open(
            ruta,
            "r",
            encoding="utf-8",
            errors="replace"
        ) as archivo:

            contenido = archivo.read()

        # Separar el contenido en palabras
        palabras = contenido.split()

        # Configuración de páginas
        palabras_por_pagina = 500

        total_paginas = max(
            1,
            (
                len(palabras) + palabras_por_pagina - 1
            ) // palabras_por_pagina
        )

        # Evitar solicitar una página inexistente
        pagina = min(
            pagina,
            total_paginas
        )

        # Obtener las palabras correspondientes
        inicio = (pagina - 1) * palabras_por_pagina

        fin = inicio + palabras_por_pagina

        contenido_pagina = " ".join(
            palabras[inicio:fin]
        )

        return jsonify({

            "id": identificador,

            "pagina": pagina,

            "total_paginas": total_paginas,

            "total_palabras": len(palabras),

            "contenido": contenido_pagina

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# =====================================
# DESCARGAR LIBROS DE GUTENBERG
# =====================================

@app.route("/api/descargar", methods=["POST"])
def descargar():

    global descarga_activa

    try:

        datos = request.get_json() or {}

        todos = datos.get("todos", False)

        if todos:

            cantidad = None

        else:

            cantidad = int(
                datos.get("cantidad", 3)
            )

            if not 1 <= cantidad <= 100:

                raise ValueError(
                    "La cantidad debe estar entre 1 y 100."
                )

        # Comprobar si ya existe una descarga activa
        with bloqueo_descarga:

            if descarga_activa:

                return jsonify({
                    "error": "Ya existe una descarga en ejecución."
                }), 409

            descarga_activa = True

            evento_cancelacion.clear()

        try:

            resultado = descargar_libros(
                cantidad,
                cancelar_evento=evento_cancelacion
            )

            # Respuesta si se canceló
            if resultado["cancelada"]:

                return jsonify({

                    "mensaje": (
                        "Descarga cancelada. "
                        "Los libros completados se conservaron."
                    ),

                    "cantidad": resultado["cantidad"],

                    "cancelada": True,

                    "libros": resultado["libros"]

                })

            # Respuesta si terminó correctamente
            return jsonify({

                "mensaje": "Descarga finalizada correctamente",

                "cantidad": resultado["cantidad"],

                "cancelada": False,

                "libros": resultado["libros"]

            })

        finally:

            with bloqueo_descarga:

                descarga_activa = False

                evento_cancelacion.clear()

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# =====================================
# CANCELAR DESCARGA
# =====================================

@app.route("/api/cancelar-descarga", methods=["POST"])
def cancelar_descarga():

    with bloqueo_descarga:

        if not descarga_activa:

            return jsonify({
                "mensaje": "No hay ninguna descarga activa."
            }), 400

        evento_cancelacion.set()

    return jsonify({
        "mensaje": "Solicitud de cancelación enviada."
    })


# =====================================
# PROCESAMIENTO CON PYSPARK
# =====================================

@app.route("/api/procesar", methods=["POST"])
def procesar():

    try:

        calcular_tfidf()

        return jsonify({
            "mensaje": "Procesamiento realizado correctamente"
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# =====================================
# PALABRAS REPRESENTATIVAS
# =====================================

@app.route("/api/palabras", methods=["POST"])
def palabras():

    try:

        datos = request.get_json() or {}

        id_libro = datos.get("id")

        cantidad = int(
            datos.get("cantidad", 10)
        )

        if not 1 <= cantidad <= 100:

            raise ValueError(
                "La cantidad debe estar entre 1 y 100."
            )

        resultado = obtener_palabras_representativas(
            id_libro,
            cantidad
        )

        return jsonify({

            "palabras": [

                {
                    "palabra": palabra,
                    "peso": peso
                }

                for palabra, peso in resultado

            ]

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# =====================================
# RECOMENDACIONES DE LIBROS
# =====================================

@app.route("/api/recomendaciones", methods=["POST"])
def recomendaciones():

    try:

        datos = request.get_json() or {}

        id_libro = datos.get("id")

        cantidad = int(
            datos.get("cantidad", 5)
        )

        if not 1 <= cantidad <= 100:

            raise ValueError(
                "La cantidad debe estar entre 1 y 100."
            )

        resultado = recomendar_libros(
            id_libro,
            cantidad
        )

        # Agregar portada y autor
        resultado = agregar_portadas_recomendaciones(
            resultado
        )

        return jsonify({

            "recomendaciones": resultado

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# =====================================
# ESTADÍSTICAS GENERALES
# =====================================

@app.route("/api/estadisticas", methods=["GET"])
def estadisticas():

    try:

        catalogo = cargar_catalogo_completo()

        total_descargados = len(catalogo)

        archivo_vectores = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "resultados",
            "vectores",
            "vectores_tfidf.json"
        )

        total_procesados = 0

        total_palabras = 0

        if os.path.exists(archivo_vectores):

            with open(
                archivo_vectores,
                "r",
                encoding="utf-8"
            ) as archivo:

                vectores = json.load(archivo)

            total_procesados = len(vectores)

            if vectores:

                total_palabras = len(
                    vectores[0]["palabras"]
                )

        return jsonify({

            "descargados": total_descargados,

            "procesados": total_procesados,

            "palabras": total_palabras

        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 500


# =====================================
# INICIAR SERVIDOR
# =====================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True,
        threaded=True,
        use_reloader=False
    )
