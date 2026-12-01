# Análisis, reproducción y evaluación de `pysentimiento/robertuito-sentiment-analysis`

**Universidad Autónoma de Yucatán · Facultad de Matemáticas · Procesamiento de Lenguaje Natural · Proyecto Final**
**Equipo:** Léa Dervieux, Maximilien Godin, Célia Marleix · **Profesor:** Dr. Jorge Carlos Reyes Magaña · **Fecha:** 1 de diciembre de 2026

Clasificador de sentimiento en español (`NEG` / `NEU` / `POS`) publicado en Hugging Face. Este repositorio contiene el análisis del modelo (Parte 1), su fundamento teórico (Parte 2) y su ejecución y evaluación en críticas de cine del corpus MuchoCine (Parte 3).

## Contenido

1. [Estructura del repositorio](#estructura-del-repositorio)
2. [Reproducibilidad: cómo ejecutar](#reproducibilidad-cómo-ejecutar)
3. [Parte 1 · Descripción del modelo](#parte-1--descripción-del-modelo)
4. [Parte 2 · Fundamento teórico](#parte-2--fundamento-teórico)
5. [Parte 3 · Implementación y resultados](#parte-3--implementación-y-resultados)
6. [Conclusiones](#conclusiones)
7. [Cómo citar y referencias](#cómo-citar-y-referencias)

---

## Estructura del repositorio

```
.
├── README.md                              # este reporte
├── requirements.txt                       # dependencias con versiones
├── parte2_robertuito_teoria.ipynb         # flujo paso a paso e inspección del modelo
├── parte3_evaluacion_muchocine_2.ipynb    # evaluación y ajuste fino en MuchoCine
├── muchocine_local.py                     # cargador local del corpus MuchoCine
├── Spanish-Movie-Reviews-main/            # corpus descomprimido (ver "Datos")
└── docs/arquitectura.png                  # diagrama generado en el notebook de la Parte 2
```

## Reproducibilidad: cómo ejecutar

| Elemento | Valor |
|---|---|
| Semilla | `42` (`random`, `numpy`, `torch`) |
| Hardware | GPU Tesla T4 (Parte 2); entorno local con GPU CUDA (Parte 3). Funciona también en CPU, más lento |
| Python | 3.12 (local) y 3.13 (Parte 2) |
| Versiones clave | `transformers 4.57.6`, `torch 2.14.1`, `pandas 2.2.3`, `numpy 2.4.6` |
| Tiempo aproximado | Evaluación por fragmentos (experimento D): ~17 min en GPU. Ajuste fino: ~2 min por época en GPU |

**1. Instalar dependencias**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**2. Obtener los datos.** El zip original de la Universidad de Sevilla devuelve 404 y el script `us-lsi/muchocine` de Hugging Face ya no puede descargarlo, por lo que se usa una copia en GitHub (licencia CC BY 2.1 según su README):

```bash
git clone https://github.com/ITALIC-US/Spanish-Movie-Reviews.git
mv Spanish-Movie-Reviews Spanish-Movie-Reviews-main
```

Alternativa: descargar el zip desde GitHub y descomprimirlo con ese nombre de carpeta (`RUTA_CORPUS` en el notebook). Se omiten 6 XML mal formados, igual que en el script original; el notebook comprueba que se carguen 3 872 críticas.

**3. Ejecutar** en orden `parte2_robertuito_teoria.ipynb` y luego `parte3_evaluacion_muchocine_2.ipynb` (Jupyter o Colab). El modelo se descarga automáticamente de Hugging Face. Para saltar el ajuste fino en una máquina sin GPU, poner `EJECUTAR_FINETUNING = False`.

> Nota: los resultados pueden variar ligeramente entre versiones de librerías y hardware, aun con semilla fija.

---

## Parte 1 · Descripción del modelo

### 1.1 Ficha del modelo

| Dato | Detalle |
|---|---|
| Nombre | [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) |
| Publicado por | Organización *pysentimiento* (Hugging Face). Autores del artículo: J. M. Pérez, M. Rajngewerc, J. C. Giudici, D. A. Furman, F. Luque, L. Alonso Alemany, M. V. Martínez |
| Fecha | Artículo de *pysentimiento*: junio de 2021 (arXiv:2106.09462); modelo base RoBERTuito: LREC 2022. *[Verificar fecha de subida en el historial del repositorio]* |
| Tarea | Clasificación de texto: análisis de sentimiento en 3 clases |
| Idioma / dominio | Español (varios dialectos) / redes sociales (tuits) |
| Datos de ajuste fino | Corpus TASS 2020, ~5 000 tuits en varios dialectos del español |
| Modelo base | RoBERTuito: RoBERTa preentrenado con más de 500 millones de tuits en español |
| Tamaño | ≈ 0.1 B de parámetros (108.8 M medidos) |
| Licencia | La ficha no declara licencia explícita. *[Verificar en el repositorio GitHub de pysentimiento]* |

### 1.2 Propósito, usos y limitaciones

**Para qué fue creado.** *pysentimiento* es una caja de herramientas de minería de opiniones y PLN social (sentimiento, emoción, discurso de odio e ironía). RoBERTuito aporta un modelo específico para texto de redes sociales, donde los modelos entrenados con texto formal manejan mal abreviaturas, emojis, menciones y faltas de ortografía.

**Usos previstos.** Clasificar la polaridad de mensajes cortos y espontáneos: monitoreo de opinión pública, reacciones ante productos o eventos, y base para ajuste fino en otras tareas de redes sociales.

**Fuera de alcance (según nuestro análisis).** Textos largos o formales (máximo 128 tokens); decisiones automáticas sobre personas; detección de sarcasmo o juicios mixtos sin supervisión humana.

**Limitaciones y sesgos.**
- *Cambio de dominio:* el F1 macro pasa de 0.705 (tuits) a 0.470 (resúmenes de críticas de cine).
- *Clase neutra frágil:* en MuchoCine el recall de `NEU` es solo 0.127.
- *Datos pequeños y desiguales:* ~5 000 tuits con cobertura desigual de países y dialectos; el desempeño puede variar entre variedades del español.
- *Texto sin normalizar:* el emoji 😭 se tokeniza como `▁`, y se pierde su señal emocional.
- *Ética:* el preentrenamiento usa tuits de usuarios reales (privacidad, consentimiento) y la etiqueta de sentimiento es subjetiva.

### 1.3 Justificación y caso de uso

El análisis de opinión en redes sociales es una tarea muy demandada, y un modelo en español con cientos de miles de descargas al mes es un punto de partida realista. **Caso de uso:** una plataforma o cineclub que mida la recepción de estrenos a partir de comentarios en español. Probamos esa idea con críticas de MuchoCine (Parte 3).

---

## Parte 2 · Fundamento teórico

### 2.1 Arquitectura

Modelo **solo codificador (encoder)**, clase `RobertaForSequenceClassification`: un codificador Transformer de 12 capas cuyo vector del primer token `<s>` pasa por una cabeza de clasificación. Valores leídos de `model.config` (notebook de la Parte 2).

| Hiperparámetro | Valor |
|---|---|
| Capas / cabezas de atención | 12 / 12 (64 dimensiones por cabeza) |
| Dimensión oculta / feed-forward | 768 / 3 072 |
| Posiciones máximas | 130 (128 útiles; RoBERTa reserva dos) |
| Vocabulario | 30 002 tokens |
| Dropout | 0.1 |

**Parámetros totales: 108 791 043 (≈ 108.8 M)**

| Componente | Parámetros | % |
|---|---|---|
| Embeddings de palabras | 23 041 536 | 21.18 |
| Embeddings de posición | 99 840 | 0.09 |
| Embeddings de segmento + LayerNorm | 2 304 | ≈ 0 |
| Codificador (12 capas) | 85 054 464 | 78.18 |
| Cabeza de clasificación | 592 899 | 0.54 |

Verificación teórica: cada capa tiene 7 087 872 parámetros (autoatención 2 362 368 + feed-forward 4 722 432 + dos LayerNorm 3 072), idéntico al recuento real.

![Diagrama de arquitectura](docs/arquitectura.png)

*Diagrama propio (generado con `plt.savefig` en el notebook de la Parte 2, sección 3.5).* Flujo: texto → tokenizador → ids → embeddings (palabra + posición + LayerNorm) → 12 × [autoatención multi-cabeza → suma y normalización → feed-forward → suma y normalización] → vector de `<s>` → Linear 768→768 → tanh → Linear 768→3 → softmax → etiqueta. Los embeddings convierten cada id en un vector y le suman la posición; cada capa deja que cada token "mire" a los demás mediante atención; el vector de `<s>` resume la oración y la cabeza lo convierte en tres logits. Reproducir la cabeza a mano da los mismos logits que el modelo (`torch.allclose` = True).

### 2.2 Linaje

Transformer (Vaswani et al., 2017) → BERT (Devlin et al., 2019) → RoBERTa (Liu et al., 2019) → **RoBERTuito** (500 M de tuits en español) → **robertuito-sentiment-analysis** (ajuste fino con TASS 2020).

### 2.3 Tokenización

`PreTrainedTokenizerFast`, vocabulario de **30 002 tokens**, tokens especiales `<s>`, `</s>`, `<pad>`, `<unk>`, `<mask>`. El `tokenizer.json` declara **BPE** (Sennrich et al., 2016) con normalizador NFKC, minúsculas y sustitución de menciones y hashtags. *[Contrastar con el artículo de RoBERTuito, que describe el tokenizador con SentencePiece.]*

Ejemplo con oración propia: «Una trama tan predecible que adiviné el giro final en los primeros diez minutos.» → 19 tokens:
`<s> ▁una ▁trama ▁tan ▁pre deci ble ▁que ▁adivin é ▁el ▁giro ▁final … </s>`

- `<s>` / `</s>` marcan inicio y fin de secuencia; `▁` marca inicio de palabra, y su ausencia indica continuación de subpalabra.
- No distingue mayúsculas ("Una" → `▁una`), conserva acentos y puntuación, y descompone palabras raras (`cinematográfico` → `▁cinemato` + `gráfico`).
- Un emoji como 😭 se reduce a `▁` sin preprocesamiento.

### 2.4 Entrenamiento

- **Preentrenamiento:** modelado de lenguaje enmascarado (objetivo de RoBERTa, sin predicción de la siguiente oración) sobre más de 500 millones de tuits (Pérez et al., 2022). *[Completar hiperparámetros con el artículo.]*
- **Ajuste fino:** clasificación en tres clases con TASS 2020 (~5 000 tuits), con entropía cruzada. *[Completar con Pérez et al., 2021. No se abrió `training_args.bin`: es un pickle de PyTorch y cargarlo puede ejecutar código arbitrario.]*

### 2.5 Métricas y relación con el curso

Los autores reportan **F1 macro = 0.705 ± 0.003** en sentimiento, el mejor entre los modelos comparados (RoBERTa 0.670, BERTin 0.666, BETO cased 0.662, BETO uncased 0.651, mBERT uncased 0.617, biGRU 0.585).

- *Precisión:* de lo que se predice como una clase, qué fracción es correcta. *Recall:* de los ejemplos reales de una clase, qué fracción se encuentra.
- *F1:* media armónica de ambas. *F1 macro:* promedio simple de las tres clases; una clase débil (`NEU`) baja el resultado aunque sea minoritaria.
- *Exactitud:* proporción total de aciertos. *Matriz de confusión:* qué clases se confunden entre sí.

**Relación con el curso:** embeddings, atención y arquitectura Transformer, tokenización por subpalabras (BPE), aprendizaje por transferencia, softmax y entropía cruzada, evaluación con precisión, recall y F1.

---

## Parte 3 · Implementación y resultados

### 3.1 Implementación

El notebook de la Parte 2 carga el modelo de dos formas y comprueba que coinciden:
1. **`pipeline`** (`text-classification`, `top_k=None`): «Una película maravillosa…» → POS 0.975; «Qué pérdida de tiempo, el guion es pésimo» → NEG 0.978; «La película dura dos horas y se estrenó en 2019» → NEU 0.774.
2. **Flujo paso a paso:** `AutoTokenizer` → `AutoModel` (tensor 1 × 19 × 768) → `AutoModelForSequenceClassification` (logits) → softmax → `argmax`. Las probabilidades manuales y las del `pipeline` coinciden a 4 decimales (NEG 0.4787, NEU 0.4783, POS 0.0430; caso límite casi empatado).

### 3.2 Datos y evaluación

**MuchoCine** (Cruz et al., 2008): 3 872 críticas de cine en español con resumen, texto largo y calificación de 1 a 5 estrellas. Conversión a tres clases (decisión nuestra): 1–2 → NEG (1 273), 3 → NEU (1 249), 4–5 → POS (1 350). El modelo no fue entrenado con este corpus, así que se usa completo para evaluar.

| Experimento | n | Exactitud | F1 macro |
|---|---|---|---|
| Resumen (texto corto) | 3 872 | 0.518 | 0.470 |
| Texto completo truncado a 128 tokens | 3 871 | 0.425 | 0.407 |
| Texto completo: primeras 80 palabras | 3 871 | 0.420 | 0.406 |
| Texto completo: últimas 80 palabras | 3 871 | 0.487 | 0.443 |
| Resumen + `preprocess_tweet` | 3 872 | 0.518 | 0.470 |
| Texto completo por fragmentos (media ponderada) | 3 871 | 0.478 | 0.418 |
| *Referencia de la ficha (TASS, tuits)* | | | *0.705* |

**Hallazgos**
- En los resúmenes: F1 `NEG` 0.645, `POS` 0.578, `NEU` solo 0.187 (recall 0.127).
- *Experimento A (solo NEG vs POS, n = 2 623):* exactitud 0.705 y F1 macro 0.745; la mayor parte del error viene de la clase neutra.
- *Experimento B:* las últimas 80 palabras rinden más (0.443) que las primeras 80 (0.406): el veredicto suele estar al final, justo lo que el truncamiento pierde.
- *Experimento D:* analizar la crítica completa por fragmentos de 128 tokens (5.4 de media) no mejora frente al resumen; sube el recall de `NEG` (0.900) a costa de `NEU` (0.094).
- *Preprocesamiento:* `preprocess_tweet` no cambió las métricas del resumen.

**Experimento E: ajuste fino.** División estratificada 70 % / 10 % / 20 % (2 709 / 388 / 775), semilla 42, tasa de aprendizaje 3·10⁻⁵, lote 32, parada anticipada (paciencia 2; mejor época: 2, pérdida de validación 0.832).

| Modelo (prueba, n = 775) | Exactitud | F1 macro |
|---|---|---|
| Original (sin ajuste) | 0.514 | 0.466 |
| Ajustado con MuchoCine | 0.605 | 0.604 |

La mejora se debe sobre todo a `NEU` (F1 de 0.198 a ≈ 0.50; recall de 0.132 a 0.512). Desde la época 3 la pérdida de validación sube mientras la de entrenamiento baja: sobreajuste, por eso la parada anticipada.

### 3.3 Comparación con la ficha

La ficha reporta 0.705 y obtenemos entre 0.41 y 0.47 sin ajuste. Causas probables:
1. **Dominio y registro:** tuits cortos y espontáneos frente a reseñas elaboradas, a menudo irónicas o con juicios mixtos.
2. **Longitud:** el texto largo se trunca a 128 tokens y se pierde el final.
3. **Definición de neutro:** en TASS es una anotación de sentimiento; aquí equivale a tres estrellas, y una crítica de 3 estrellas puede ser mixta y no neutra.
4. **Corpus y protocolo:** otro conjunto de prueba y una sola ejecución (la ficha promedia varias, ± 0.003).

---

## Conclusiones

**¿Sirve para el propósito planteado?** Parcialmente. Para polaridad clara (positivo vs negativo) funciona de forma aceptable (F1 macro 0.745). Para tres clases en críticas de cine, tal como se publicó, es insuficiente (0.47), sobre todo en `NEU`.

**Qué mejoraríamos**
- Ajustar el modelo con datos del dominio (el experimento E sube a 0.60).
- Definir mejor la clase neutra, o usar la calificación original (regresión u ordinal).
- Usar un modelo que admita más de 128 tokens, o combinar fragmentos dando más peso al final del texto.
- Evaluar por dialecto y tema, y revisar manualmente los errores (sarcasmo, juicios mixtos).

---

## Cómo citar y referencias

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
  booktitle={Proceedings of the Iberian Languages Evaluation Forum (IberLEF 2020) Co-Located with 36th Conference of the Spanish Society for Natural Language Processing (SEPLN 2020), M{\'a}laga, Spain},
  pages={163--170},
  year={2020}
}
```

**Referencia**
- pysentimiento. (s. f.). *robertuito-sentiment-analysis* [Ficha del modelo]. Hugging Face. https://huggingface.co/pysentimiento/robertuito-sentiment-analysis
