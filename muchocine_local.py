"""Carga local de MuchoCine desde corpusCine.zip (o desde la carpeta ya extraída).

Replica la lógica del script de Hugging Face (us-lsi/muchocine), que hoy falla
porque la URL del zip devuelve 404. Devuelve un DataFrame con las mismas columnas:
review_body, review_summary, star_rating (0..4, igual que el ClassLabel de HF).
"""
import glob
import os
import re
import zipfile
from xml.dom.minidom import parseString

import pandas as pd


def _texto(doc, etiqueta):
    nodos = doc.getElementsByTagName(etiqueta)
    if not nodos:
        return ""
    return "".join(n.data + " " for n in nodos[0].childNodes if n.nodeType == n.TEXT_NODE)


def cargar_muchocine_local(ruta, carpeta_extraccion="corpusCine_extraido"):
    """`ruta`: el .zip descargado o la carpeta que contiene `corpusCriticasCine/`."""
    if os.path.isfile(ruta) and ruta.endswith(".zip"):
        with zipfile.ZipFile(ruta) as z:
            z.extractall(carpeta_extraccion)
        ruta = carpeta_extraccion

    # Estructura del zip original: corpusCriticasCine/*.xml. Si la copia (p. ej. un repo de GitHub)
    # tiene otra estructura, se buscan todos los .xml y se descartan los que no tengan el atributo rank.
    archivos = sorted(glob.glob(os.path.join(ruta, "**", "corpusCriticasCine", "*.xml"), recursive=True))
    if not archivos:
        archivos = sorted(glob.glob(os.path.join(ruta, "**", "*.xml"), recursive=True))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos .xml en {ruta}")

    filas, omitidos = [], 0
    for ruta_xml in archivos:
        with open(ruta_xml, encoding="latin-1") as f:
            txt = f.read()
        txt = txt.replace("“", '"').replace("”", '"').replace("…", "")
        txt = txt.replace("‘", '"').replace("’", '"').replace("′", "").replace("&", "and")
        try:
            doc = parseString(txt)
        except Exception:               # el script original también omite los XML mal formados
            omitidos += 1
            continue
        if not doc.documentElement.hasAttribute("rank"):    # no es una crítica del corpus
            omitidos += 1
            continue
        coincidencia = re.search(r"(\d+)\.xml$", ruta_xml)
        filas.append({
            "id": coincidencia[1] if coincidencia else os.path.basename(ruta_xml),
            "review_body": _texto(doc, "body"),
            "review_summary": _texto(doc, "summary"),
            "star_rating": int(doc.documentElement.getAttribute("rank")) - 1,
        })
    df = pd.DataFrame(filas).drop_duplicates("id").reset_index(drop=True)
    print(f"MuchoCine local: {len(df)} críticas cargadas, {omitidos} XML omitidos por estar mal formados")
    return df
