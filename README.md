# RoBERTuito · Análisis de sentimiento en español

Proyecto Final de Procesamiento de Lenguaje Natural · UADY, Facultad de Matemáticas
**Equipo:** Léa Dervieux, Maximilien Godin, Célia Marleix · **Profesor:** Dr. Jorge Carlos Reyes Magaña

Análisis, reproducción y evaluación del modelo [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) (clasificador `NEG` / `NEU` / `POS` para español, ajustado con TASS 2020 sobre RoBERTuito). El **reporte completo** está en `reporte.pdf`.

## Contenido

| Archivo | Qué hace |
|---|---|
| `parte2_robertuito_teoria.ipynb` | Carga el modelo con `pipeline` y paso a paso (`AutoTokenizer` → `AutoModel` → logits → softmax → etiqueta). Inspecciona la arquitectura (12 capas, 12 cabezas, d = 768, 108.8 M de parámetros), el tokenizador y genera el diagrama |
| `parte3_evaluacion_muchocine_2.ipynb` | Evalúa el modelo en el corpus MuchoCine (críticas de cine, 3 872 textos): varios experimentos de texto y preprocesamiento, y ajuste fino con partición 70/10/20 |
| `proyecto_final_pln_completo.ipynb` | las partes 2 y 3 hechas juntas |
| `requirements.txt` | Dependencias con versiones |
| `reporte.pdf` | Reporte escrito (Partes 1 a 3) |
| `Spanish-Movie-Reviews-main` | Dataset |
| `muchocine_local.py` | Archivo de descarga de datos |

## Cómo ejecutar

**1. Instalar dependencias** (Python 3.12 o superior)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Obtener los datos** (solo para la Parte 3). El zip original de la Universidad de Sevilla ya no está disponible (404), así que se usa una copia en GitHub (CC BY 2.1 según su README):

```bash
git clone https://github.com/ITALIC-US/Spanish-Movie-Reviews.git
mv Spanish-Movie-Reviews Spanish-Movie-Reviews-main
```

**3. Ejecutar los notebooks en orden:** primero `parte2_robertuito_teoria.ipynb`, luego `parte3_evaluacion_muchocine_2.ipynb`. El modelo se descarga solo de Hugging Face. Sin GPU, poner `EJECUTAR_FINETUNING = False` en la Parte 3.

## Reproducibilidad

| Elemento | Valor |
|---|---|
| Semilla | `42` (`random`, `numpy`, `torch`) |
| Hardware | Tesla T4 (Parte 2) · funciona en CPU, más lento |
| Versiones | Python 3.12/3.13 · transformers 4.57.6 · torch 2.14.1 · pandas 2.2.3 · numpy 2.4.6 |
| Datos | MuchoCine (Cruz et al., 2008), 3 872 críticas tras omitir 6 XML mal formados |
| Tiempo aproximado | Evaluación por fragmentos ≈ 17 min; ajuste fino ≈ 2 min por época (GPU) |

Los resultados pueden variar ligeramente entre versiones y hardware, aun con semilla fija.

## Resultados principales

| Experimento | F1 macro |
|---|---|
| Resumen de la crítica (sin ajuste) | 0.470 |
| Texto completo truncado a 128 tokens | 0.407 |
| Ajustado con MuchoCine (prueba, n = 775) | 0.604 |
| *Referencia de la ficha (tuits, TASS 2020)* | *0.705* |

## Cómo citar

La ficha del modelo pide citar los artículos de *pysentimiento*, RoBERTuito y TASS 2020:

```bibtex
@article{perez2021pysentimiento,
  title={pysentimiento: a python toolkit for opinion mining and social NLP tasks},
  author={P{\'e}rez, Juan Manuel and Rajngewerc, Mariela and Giudici, Juan Carlos and Furman, Dami{\'a}n A and Luque, Franco and Alemany, Laura Alonso and Mart{\'\i}nez, Mar{\'\i}a Vanina},
  journal={arXiv preprint arXiv:2106.09462},
  year={2021}
}

@inproceedings{perez-etal-2022-robertuito,
  title = "{R}o{BERT}uito: a pre-trained language model for social media text in {S}panish",
  author = "P{\'e}rez, Juan Manuel and Furman, Dami{\'a}n Ariel and Alonso Alemany, Laura and Luque, Franco M.",
  booktitle = "Proceedings of the Thirteenth Language Resources and Evaluation Conference",
  month = jun,
  year = "2022",
  address = "Marseille, France",
  publisher = "European Language Resources Association",
  url = "https://aclanthology.org/2022.lrec-1.785",
  pages = "7235--7243"
}

@inproceedings{garcia2020overview,
  title={Overview of TASS 2020: Introducing emotion detection},
  author={Garc{\'\i}a-Vega, Manuel and D{\'\i}az-Galiano, MC and Garc{\'\i}a-Cumbreras, MA and Del Arco, FMP and Montejo-R{\'a}ez, A and Jim{\'e}nez-Zafra, SM and Mart{\'\i}nez C{\'a}mara, E and Aguilar, CA and Cabezudo, MAS and Chiruzzo, L and others},
  booktitle={Proceedings of IberLEF 2020, co-located with SEPLN 2020, M{\'a}laga, Spain},
  pages={163--170},
  year={2020}
}
```
