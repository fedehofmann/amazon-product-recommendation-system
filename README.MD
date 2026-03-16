## Estructura Del Proyecto

Este repositorio contiene cuatro notebooks que forman un pipeline completo cuyo objetivo final es construir un sistema de recomendación basado en Neural Collaborative Filtering (NCF) y evaluar si puede mejorarse incorporando información textual proveniente de las reseñas de los usuarios.

1. Análisis exploratorio de datos
2. Clasificación de sentimiento con LSTM
3. Recomendación con Neural Collaborative Filtering (NCF)
4. Recomendación híbrida combinando NCF + embeddings de reseñas generados por el modelo LSTM

Cada paso del pipeline se alimenta de los datasets preparados en el notebook de EDA.

El proyecto utiliza el dataset de Amazon Product Reviews (~45M reseñas) y lo procesa en distintos subsets para optimizar el entrenamiento de cada modelo.

Tanto el LSTM como el NCF puro se entrenan por separado, y el modelo híbrido final replica exactamente la dinámica del NCF baseline, pero incorpora el embedding promedio de las reseñas de cada producto como metadata para evaluar si mejora la calidad del recomendador.

```
ARCHIVE/
│
├── notebooks/
│   ├── 01_analisis-exploratorio-de-datos.ipynb
│   ├── 02_lstm-analisis-de-sentimiento.ipynb
│   └── 03_ncf-sistema-de-recomendacion.ipynb
│   └── 04_hibrido-sistema-de-recomendacion.ipynb
│
├── processed/
│   ├── electronics_full.csv
│   ├── electronics_lstm.csv
│   ├── electronics_ncf.csv
│   └── electronics_sample_30k.csv
│
├── raw/
│   ├── Electronics.jsonl
│   └── meta_Electronics.jsonl
│
├── results/
│   ├── HybridNCF/
│   └── NCF/
│   └── LSTM/
│
├── scripts/
│   └── build_reviews_csv.py
│
└── README.md
```

## Notebooks

### 01_analisis-exploratorio-de-datos

El dataset completo tiene ~45M de filas. Por razones obvias no podemos usar el dataset completo y tenemos que filtrarlo para abordar los distintos modelos que entrenamos a lo largo del proyecto. Este notebook presenta, en primer lugar, algunas transformaciones comunes a todos los datasets, como por ejemplo la eliminación de observaciones que presentaban alguna columna nula o duplicada, la transformación de la columna timestamp (unix time) a una fecha real de reseña en formato fecha tradicional, la creación de review labels (positive/negative/neutral) según el star rating (>=4, <=2, =3 respectivamente), entre otras.

En segundo lugar, hacemos algunas visualizaciones en matplotlib para sacar conclusiones generales acerca del dataset, entre las cuales vemos que el dataset está fuertemente desbalanceado hacia la clase positiva de reviews (punto importante a tener en cuenta para los próximos notebooks).

En adición a esto, el notebook actúa como creador de los distintos csvs que van a ser utilizados en ambos modelos (LSTM y NCF). Como mencionamos anteriormente, en ambos casos tenemos que recortar el dataset original para optimizar el entrenamiento de los modelos. Esto se hace con algunos criterios importantes a tener en consideración. 

En el caso del LSTM, comparamos el desbalance de clases (positive/negative/neutral) en las dos categorías mas grandes ('All Electronics' y 'Computers') y nos quedamos con 'All Electronics' que es la que tenía mejor balance entre clases (+1p.p en la clase negativa) y a la vez presentaba un nominal de observaciones apenas más alto. La longitud promedio de las reseñas era muy semejante en ambas categorías.

Para el modelo de recomendación basado en Neural Collaborative Filtering (NCF), combinamos ambos subsets 'All Electronics' y 'Computers', pero cambiando el foco. Consideramos únicamente las filas con verified_purchase == True, es decir, compras efectivamente verificadas. Además, consideramos únicamente las etiquetas positivas y negativas, excluyendo las neutrales. Por último, consideramos únicamente usuarios y productos que tengan al menos cinco interacciones, es decir, como mínimo cinco reseñas. Cada fila pasa a representar una interacción usuario–producto con resultado positivo o negativo, que usaremos para entrenar un modelo NCF de clasificación binaria. Todas las justificaciones están explícitas en los notebooks.

Para el modelo de recomendación híbrido (NCF + Review Embedding) tomamos exactamente el mismo dataset que el NCF puro así nos garantizamos que sean comparables entre sí.

### 02_lstm-analisis-de-sentimiento

En este notebook desarrollamos un modelo de análisis de sentimiento basado en una red LSTM (Long Short-Term Memory), cuyo objetivo principal es clasificar reseñas de productos en positivas, negativas o neutrales. Aunque funciona como un proyecto independiente, también cumple un rol clave dentro del pipeline: este LSTM será luego reutilizado para generar embeddings semánticos de reseñas, que más adelante intentaremos incorporar como metadata en el sistema de recomendación (NCF e híbrido).

1. Preprocesamiento y tokenización

Usamos un tokenizer que:

* Construye un vocabulario basado en frecuencia de palabras
* Convierte cada review en una secuencia de índices
* Permite controlar el tamaño máximo de secuencia
* Genera un pad_idx que luego será crítico para la máscara del embedding y para evitar que el modelo aprenda del padding

Este paso deja el texto en un formato numérico que puede ser procesado por PyTorch

3. Arquitectura del modelo LSTM

El modelo sigue una arquitectura clásica:

* Capa de Embedding para mapear tokens a vectores densos
* Capa LSTM para capturar dependencias temporales en el texto
* Capa Fully Connected para mapear el estado oculto final a tres clases
* Función de pérdida: CrossEntropyLoss
* Optimizador: Adam

Entrenamos durante varias épocas monitoreando la pérdida en entrenamiento y validación para detectar overfitting o underfitting.

4. Manejo del desbalance de clases

Dado que el dataset presenta un sesgo marcado hacia la clase positiva, utilizamos class weighting en la función de pérdida. A diferencia del modelo NCF (donde los embeddings por usuario/producto hacen inestable el class weighting), en un LSTM los pesos son globales, lo que permite corregir el desbalance sin afectar estabilidad del modelo. Esto mejora significativamente la performance en la clase negativa.

5. Métricas y evaluación

Evaluamos el modelo mediante:

* Accuracy (no es precisa para nuestro dataset en particular)
* Matriz de confusión
* Precision / Recall / F1 por clase
* Curvas de pérdida (train vs validation)

Observamos que:

* La clase positiva es la mejor predicha (como era esperable),
* La clase neutral es más difícil por su naturaleza ambigua,
* La clase negativa mejora sustancialmente gracias al class weighting.

En síntesis, el modelo es sólido como clasificador de texto y, más importante aún, genera representaciones semánticas útiles (último estado oculto de la LSTM) que luego intentamos usar como parte del sistema de recomendación híbrido.

### 03_ncf-sistema-de-recomendacion

En este notebook desarrollamos un sistema de recomendación basado en Neural Collaborative Filtering (NCF). El objetivo es aprender afinidades usuario–producto a partir de interacciones explícitas (compras verificadas con reseñas positivas o negativas) y luego usar ese conocimiento para rankear productos no vistos. Este notebook representa nuestra primera aproximación a un recomendador puramente basado en embeddings y es el baseline para compararlo con el sistema híbrido.

1. Tokenización de usuarios y productos

Al igual que un modelo de NLP mapea palabras a índices, aquí convertimos:

* Cada user_id → user_idx
* Cada product_id → item_idx

Estos índices permiten acceder a las filas de dos matrices de embeddings independientes: una para usuarios y otra para productos.

Durante el entrenamiento, el modelo ajusta ambos espacios latentes para aproximar:

* P(reseña positiva | usuario, producto)

2. Split Train / Validation / Test sin cold start

Aplicamos un split estratificado para mantener el balance de clases, pero con una precaución clave:

* Todos los usuarios y productos presentes en validación y test deben aparecer en entrenamiento.

Esto garantiza que el modelo haya podido aprender los embeddings necesarios para cada entidad, evitando el cold start estructural. Además, verificamos que no haya pares usuario-producto iguales en entrenamiento y test para prevenir data leakage.

3. Arquitectura NCF

El modelo consiste en:

* Embeddings de usuarios (dim = emb_dim)
* Embeddings de productos (dim = emb_dim)
* Concatenación [user_emb || item_emb]
* MLP
* Salida → un único logit por interacción

El modelo aprende representaciones latentes de usuarios y productos de forma conjunta, optimizadas para clasificación binaria.

4. Desbalance de clases y uso de pos_weight

El dataset está fuertemente inclinado hacia reseñas positivas (~90%). Probamos class_weight, pero en modelos basados en embeddings produce gradientes inestables (los pesos afectan exclusivamente a un único embedding por batch).
La solución estable para NCF es usar BCEWithLogitsLoss(pos_weight), que ajusta solo el término positivo dentro de la función de pérdida. Esto mejora el equilibrio del gradiente sin sobreajustar embeddings puntuales.

5. Entrenamiento y experimentación

Implementamos:

* Loop de entrenamiento con DataLoaders
* Loop de validación
* Guardado del mejor modelo por val_loss
* Registro de métricas y learning curves
* Función genérica run_experiment() para probar distintas configuraciones
* Probamos varios setups y vimos que aumentar la capacidad del modelo (más dimensiones de embedding y MLP más grande) mejoró la estabilidad.

6. Evaluación como clasificador

Medimos:

* Matriz de confusión
* Precision, Recall y F1 por clase
* Accuracy global

El modelo clasifica muy bien la clase positiva, pero la precisión de la clase negativa es baja. El modelo tiende a "ver" como positivos la mayoría de los pares. Esto obviamente no es lo ideal pero es esperable en un recomendador explícito: el objetivo no es distinguir bien negativos, sino rankear productos, y basar la clasificación en interacciones usuario-producto es, a priori, muy básico. 

7. Evaluación como recomendador (Top-K)

Implementamos métricas estándar para recomendación:

* Hit@K: ¿hay al menos un positivo del usuario en el top-K?
* Recall@K: qué porcentaje de positivos recuperamos
* NDCG@K: mide si los positivos aparecen arriba en el ranking

Con K=5 sobre un total de 50 muestras (interacciones usuario-producto, productos que el usuario no reseñó) obtuvimos:

* Hit@5 ≈ 0.51
* Recall@5 ≈ 0.41
* NDCG@5 ≈ 0.31

Las métricas son razonables para un NCF puro y muestran que el modelo aprendió afinidad usuario–producto.

8. Detección de Sesgo de Popularidad

Antes de confiar en las métricas, verificamos que el modelo no esté simplemente recomendando los productos más populares del dataset. Este es un problema muy común en sistemas de recomendación llamado sesgo de popularidad.

Calculamos:

* Popularidad global por producto
* Popularidad promedio de los productos en el top-5 de cada usuario

Resultado:

* El top-5 tiene una popularidad promedio ≈ 0.28 (normalizada entre 0–1)
* El modelo usa algo de popularidad, pero no depende exclusivamente de ella
* Las recomendaciones no están completamente infladas por popularidad, aunque el sesgo existe en menor medida (esperable en NCF puros y dados algunos productos con muchísimas reseñas y otros con menor cantidad)

10. Conclusión

El modelo de NCF es débil como clasificador binario pero es razonablemente bueno como recomendador top-K. Sobre todo como un baseline para evaluar futuras mejoras.

### 04_hibrido-sistema-de-recomendacion

En este notebook construimos un sistema de recomendación híbrido que extiende el modelo NCF puro incorporando información semántica proveniente de las reseñas. El objetivo es evaluar si agregar contexto textual al espacio latente del recomendador permite mejorar su capacidad para rankear productos no vistos.

Para lograrlo, reutilizamos el modelo LSTM entrenado en el notebook 02. Ese modelo aprendió a representar reseñas mediante un vector denso asociado al último estado oculto de la LSTM. Aquí aprovechamos esa representación para generar un embedding promedio por producto, calculado a partir de todas sus reseñas. Ese embedding actúa como metadata adicional dentro del recomendador.

El proceso sigue cuatro grandes pasos:

1. Cargar el modelo LSTM pre-entrenado y reconstruir su vocabulario.

Esto es imprescindible para tokenizar nuevas reseñas exactamente como en el entrenamiento original, manteniendo la coherencia entre los embeddings aprendidos y los textos que ahora usamos para generar representaciones de producto.

2. Generar un embedding de reseñas para cada producto.

Agrupamos todas las reseñas disponibles por product_id, las tokenizamos usando el vocabulario del LSTM y pasamos cada secuencia por el modelo para extraer su embedding. Finalmente, promediamos todos los embeddings de cada producto para obtener una única representación semántica. Ese vector captura, en teoría, el contenido típico de las reseñas del producto.

3. Integrar los embeddings de reseñas dentro del dataset de NCF.

Extendemos cada fila de interacción usuario–producto con la metadata generada. Esta incorporación preserva exactamente la dinámica del recomendador puro (mismo split, mismos usuarios y productos, mismas reglas de no-cold-start), pero ahora cada producto tiene un vector adicional informando “de qué se habla” en sus reseñas.

4. Definir la arquitectura híbrida.

El modelo híbrido mantiene la estructura central del NCF, pero incorpora un tercer vector de entrada: el embedding promedio de las reseñas del producto, generado por el modelo LSTM.

Para integrar correctamente esta señal textual (cuyo espacio latente y escala difieren de los embeddings aprendidos por el NCF) agregamos una capa de proyección lineal que reduce la dimensionalidad del embedding de reseñas y lo adapta al espacio donde operan los embeddings de usuario y producto. Esta capa no solo controla la magnitud relativa de la señal textual, sino que también permite que sus pesos se ajusten durante el entrenamiento del recomendador, alineando la representación textual con la nueva función de pérdida.

La arquitectura final recibe entonces:

* Embedding del usuario
* Embedding del producto
* Embedding de reseñas proyectado (review_proj)

Los tres vectores se concatenan y se pasan por un MLP que produce un único logit por interacción. En términos funcionales, el modelo sigue siendo un NCF, pero enriquecido con un componente textual aprendido que se integra de manera controlada y entrenable dentro del pipeline de recomendación.

En la práctica, el enfoque mejora la capacidad del modelo para clasificar reseñas (especialmente la clase negativa), pero no mejora las métricas de recomendación: los embeddings derivados del sentimiento aportan información útil sobre tono emocional, no sobre similitud entre productos, y terminan introduciendo ruido en el espacio latente que el NCF necesita para aprender afinidades reales.

Como línea futura, una forma más prometedora de integrar texto sería generar embeddings entrenados para capturar características de producto (por ejemplo, clasificar por categoría o atributos), en lugar de sentimiento. Ese tipo de representación podría complementar al NCF sin distorsionar su geometría interna.

### Processed

Esta es una carpeta que contiene los distintos csvs que fuimos exportando e importando en los notebooks para atacar ambos modelos.

* electronics_full.csv → dataset completo, luego de ser procesado por el script
* electronics_lstm.csv → dataset utilizado para el modelo LSTM
* electronics_ncf.csv → dataset utilizado para el modelo NCF
* electronics_sample_30k.csv → sample del dataset total que exportamos a un sheets para mostrarle al profesor en instancias iniciales

### Raw

Esta es una carpeta que contiene los jsons de la data y metadata cruda, tal cual la descargamos de la página de internet. El script build_reviews_csv.py opera sobre estos archivos.

### Results

La carpeta results/ contiene todos los resultados generados durante el entrenamiento de los modelos. Cada experimento ejecutado desde los notebooks crea automáticamente una subcarpeta con su propio nombre, lo que permite llevar un historial ordenado y reproducible del proceso.

### Scripts

El script build_reviews_csv.py combina los archivos originales de Amazon (Electronics.jsonl y meta_Electronics.jsonl) en un único CSV listo para análisis y modelado. Su objetivo es transformar los datos crudos en un formato tabular limpio, consistente y fácil de manipular. 