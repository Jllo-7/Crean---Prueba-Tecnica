# Metodología de modelado

## 1. Marco conceptual: espacio disponible para invertir (whitespace)

Esto NO es un modelo de riesgo de crédito (adivinar quién no va a pagar
una deuda). Es distinto: para cada cliente, calculamos cuánta plata
debería estar invertida y no lo está — a eso le llamamos "whitespace"
(espacio en blanco, espacio disponible).

```
Espacio disponible = máximo(0, Plata líquida total − Colchón de seguridad)
Plata líquida total = saldo en ahorros + saldo en corriente + saldo en bolsillos
Colchón de seguridad = el mayor entre (3 veces el gasto mensual) o $500.000
Lo que ya tiene invertido = saldo en Fiducuenta + CDT + Inversión Virtual + Invesbot
Lo que pierde al año por no invertir = Espacio disponible × (tasa de invertir − tasa de tener plata parada)
```

No usamos el patrimonio total ni el total de activos como base de este
cálculo, porque esos números pueden incluir cosas que no se pueden
invertir de un día para otro (una casa, un carro) y que los datos no nos
dejan separar de la plata líquida real.

Las tasas para calcular "cuánto pierde por no invertir" **no vienen de
los datos** — ninguna tabla trae una tasa de interés real. Se usó un
supuesto de mercado, con tres escenarios (podés cambiar de escenario en
el tablero y ver cómo cambia el número):

| Escenario | Tasa de tener plata parada | Tasa de invertir | Diferencia |
|---|---|---|---|
| Bajo | 1.5% al año | 7.0% al año | 5.5% |
| **Base** (el que se usa por defecto) | 1.0% al año | 9.0% al año | 8.0% |
| Alto | 0.5% al año | 11.0% al año | 10.5% |

## 2. Definición de la variable objetivo (target)

**Por qué no hicimos lo obvio**: la forma fácil sería decir "propenso a
invertir = ya tiene algo parecido a un producto de inversión". Pero eso
es trampa — estaría prediciendo quién *ya* invierte, no quién *va a
empezar*. Es como predecir quién es médico usando de pista si ya tiene
bata blanca puesta.

**Lo que hicimos en cambio**: usamos un hecho real que pasó en los datos.

- Fecha de corte: 1 de septiembre de 2025.
- Población: clientes que en esa fecha NO tenían ningún saldo en
  Fiducuenta, CDT, Inversión Virtual ni Invesbot (676,911 clientes).
- "Sí adoptó" = el cliente terminó con saldo en alguno de esos productos
  entre esa fecha y el 30 de junio de 2026 (el final de los datos que
  tenemos). Esto pasó de verdad, no es una regla inventada.
- De esos 676,911 clientes, 37,047 (5.47%) sí adoptaron.
- "Cuánto invirtió" = el último saldo que tenía en esos productos al
  final del período — también es un número real, no inventado.

**Por qué el 1 de septiembre de 2025 y no otra fecha**: probamos 4
fechas distintas (ver la tabla en `docs/EDA.md`, sección 4). Esta fecha
deja ver casi 10 meses hacia adelante, lo más cerca posible a los 12
meses que pedía el negocio, sin quedarnos con muy poca historia de
comportamiento hacia atrás (solo 3 meses antes del corte).

**Para el cálculo final** (la recomendación real que ves en el tablero):
se usa toda la historia disponible hasta hoy sobre los clientes que
todavía no invierten, y se presenta como una proyección a "los próximos
12 meses" — pero hay que ser honestos: eso es una extrapolación de un
comportamiento que solo pudimos comprobar a 10 meses, no un resultado
observado a 12 meses completos.

## 3. Selección de variables: métodos principal y secundario

Antes de fijar las variables del modelo, se probó cada una con **dos
métodos que responden preguntas distintas** — y para que no quede
ambiguo cuál pesa más, se declara desde ya: el primero es el que decide
qué entra al modelo; el segundo es un chequeo posterior, no un criterio
de selección.

**Método principal — prueba de hipótesis no paramétrica (Mann-Whitney U
/ AUC univariado).** Para cada variable, sola, se pregunta: ¿distingue
bien entre quien adoptó y quien no? Dos números, la misma prueba vista
de dos formas (ver la tabla completa en `docs/EDA.md`, sección 5):

- **AUC**: 0.5 = no sirve (como tirar una moneda), 1.0 = predice perfecto.
- **p-valor de Mann-Whitney U**: la prueba de hipótesis formal detrás de
  ese AUC — de hecho, son la misma prueba, solo que uno se lee en
  porcentaje y el otro en probabilidad de que la diferencia sea azar.
  Con casi 677 mil clientes, hasta diferencias mínimas salen
  "estadísticamente significativas" sin ser importantes en la práctica
  — por eso el AUC (qué tan GRANDE es la diferencia) pesa más que el
  p-valor (si existe o no) para decidir si una variable entra al modelo.

Con este método: ingreso, patrimonio y plata líquida disponible predicen
bien; el espacio disponible para invertir y los ratios financieros
predicen algo; **las señales de "disciplina de ahorro" en Bolsillos y
Ahorros casi no predicen nada por sí solas** (AUC ≈ 0.50) — esto
contradice lo que esperábamos al principio, y esta prueba es la que lo
comprobó, no una impresión.

**Método secundario / confirmatorio — importancia de un Random Forest.**
Este NO decide qué variables entran — se corre después, sobre las
variables que el método principal ya seleccionó, para ver si el orden
cambia cuando se miran todas juntas (en vez de una por una). Y sí
cambia: `n_obs_bolsillos`, `recencia_dias_bolsillos` y
`tenure_dias_bolsillos` (las mismas variables de "disciplina de ahorro"
que solas no predecían nada) aparecen entre las 6 más importantes del
Random Forest. La explicación más plausible: no predicen por su valor
exacto, sino que **interactúan** con otras (por ejemplo, actividad en
Bolsillos combinada con el nivel de ingreso) — algo que una prueba
variable-por-variable no puede detectar, pero un modelo de árboles sí.
Esto no cambia qué variables están en el modelo (ya estaban, por el
método principal); cambia cómo se interpreta su papel: no son "señal
fuerte por sí solas", pero tampoco son ruido — importan en combinación.

También se sacaron del modelo dos variables (espacio disponible y plata
líquida total) porque decían casi exactamente lo mismo que "lo que
pierde por no invertir" (están relacionadas casi al 100%) — meter las
tres sería redundante.

## 4. Validación estadística de la segmentación

Los clientes ya vienen segmentados por el banco. Antes de asumir que ese
segmento es la mejor forma de tratarlos (o, al otro extremo, asumir que
hace falta un modelo por segmento porque "cada perfil tiene necesidades
distintas"), esto se trató como una decisión de arquitectura que hay que
ganarse con evidencia, en 4 pasos.

**Paso 1 — ¿el segmento ya es una función de la riqueza?** Un segmento
bancario casi siempre lo es, por diseño. Se comprobó con una prueba de
Kruskal-Wallis (no paramétrica, porque patrimonio e ingresos tienen cola
muy pesada) sobre patrimonio e ingresos entre los 3 segmentos:

| Variable | Estadístico H | p-valor |
|---|---|---|
| Patrimonio | 103,914.35 | ≈ 0 |
| Ingresos mensuales | 271,684.26 | ≈ 0 |

Confirmado: el segmento sí separa niveles de riqueza estadísticamente
distintos (nada sorprendente, pero había que comprobarlo, no asumirlo).

**Paso 2 — ¿hay una estructura de comportamiento que el segmento no
capture?** Se agrupó a los clientes con K-means, pero **solo con
variables de comportamiento financiero** (relación ingreso/gasto,
relación deuda/activos, tendencia y volatilidad del saldo en Bolsillos y
Ahorros) — **nunca con el nivel de riqueza**, para no terminar
"redescubriendo" el mismo segmento con otro nombre. La cantidad de
grupos (k) se eligió con el silhouette score: subió de 0.626 (k=2) hasta
estabilizarse en 0.696 desde k=9 — se usó **k=9**.

**Paso 3 — ¿esos 9 grupos son solo el segmento con otro nombre?** No: la
tabla de contingencia muestra grupos bastante mezclados entre segmentos
(el cluster 8, por ejemplo, tiene 33.3% personal, 55.6% plus y 11.1%
preferencial — muy distinto a la mezcla general de la base). Comparado
con evidencia real de adopción:

| Qué se usó para predecir | AUC promedio (validación cruzada) |
|---|---|
| Solo el segmento de negocio | 0.672 |
| Solo el cluster de comportamiento | **0.731** |
| Los dos juntos | **0.782** |

El cluster de comportamiento por sí solo predice mejor que el segmento
de negocio por sí solo, y combinar los dos predice mejor que cualquiera
de los dos por separado — el segmento actual no cuenta toda la historia.
(Nota: estos AUC salen de un chequeo simple con solo esas variables de
categoría, para aislar la pregunta de segmentación — no hay que
confundirlos con el AUC de 0.846 del modelo final de la sección 5, que
usa muchas más variables.)

¿Esa mejora (0.782 vs. 0.672) es real, o dos promedios que se ven
distintos por azar entre pliegues? Misma prueba pareada que se usa en el
Paso 4 de abajo, esta vez comparando "segmento y cluster juntos" contra
"solo segmento", pliegue por pliegue:

| Comparación | Diferencia de AUC | Estadístico t | p-valor | Conclusión |
|---|---|---|---|---|
| Segmento y cluster juntos vs. solo segmento | +0.1101 | 74.23 | < 0.001 | Combinar cluster y segmento gana (significativo) |

La diferencia es grande y consistente en los 5 pliegues (a diferencia de
las diferencias de 0.001-0.002 que se ven en la comparación de modelos
de la sección 5) — no hace falta ni discutir el umbral de significancia,
el resultado es contundente: el segmento de negocio por sí solo deja
información sobre la mesa.

**Paso 4 — con esa señal confirmada, ¿conviene de verdad entrenar un
modelo separado por grupo?** Aquí es donde una comparación de "cuál
promedio se ve más alto" se queda corta — dos promedios pueden verse
distintos solo por el azar de cómo cayeron los datos en cada pliegue de
validación cruzada. Por eso se usó una **prueba t pareada**: para cada
segmento y cada uno de los 2 mejores modelos del banco de la sección 5,
se comparan los 5 AUC del modelo único contra los 5 AUC del modelo
separado, pliegue por pliegue (mismos clientes de prueba en cada pareja)
— y solo si el p-valor da menor a 0.05 se acepta que un enfoque le gana
al otro de verdad:

| Segmento | Modelo | Diferencia (separado − único) | p-valor | Conclusión |
|---|---|---|---|---|
| Personal | LightGBM | −0.0013 | 0.609 | Sin diferencia significativa |
| Personal | HistGradientBoosting | −0.0022 | 0.406 | Sin diferencia significativa |
| Plus | LightGBM | +0.0004 | 0.852 | Sin diferencia significativa |
| Plus | HistGradientBoosting | +0.0012 | 0.529 | Sin diferencia significativa |
| Preferencial | LightGBM | −0.0181 | 0.095 | Sin diferencia significativa |
| Preferencial | HistGradientBoosting | −0.0379 | **0.010** | **Único gana (significativo)** |

**El resultado, con rigor estadístico real, es contundente**: en ningún
segmento el modelo separado gana con significancia. Y en "preferencial"
pasa lo contrario a lo que sugeriría la intuición de "cada segmento
necesita su propio modelo" — el modelo único le gana al separado de
forma *estadísticamente significativa* (p=0.010), probablemente porque
"preferencial" es el segmento más chico (4,533 clientes, de los cuales
solo 1,637 adoptaron), y un modelo entrenado solo con esos pocos datos
generaliza peor que uno que aprende de los 676,911 clientes a la vez.

**Decisión con evidencia, no con intuición (ni la de "un segmento, un
modelo" ni la de "siempre usar todo junto")**: el sistema (`logic.
segment_models.build_segment_router`) queda preparado para entrenar y
enrutar un modelo dedicado a cualquier segmento que gane con
significancia real — pero en esta corrida, **ningún segmento la ganó**,
así que el modelo desplegado es uno solo para los 640,007 clientes. Esta
no es una decisión tomada de antemano: es lo que la prueba de hipótesis
concluyó. Si en el futuro cambia la evidencia (más datos, un segmento
nuevo), basta con volver a correr esta misma comparación — el
enrutamiento se activa solo, sin cambiar código.

Y por cluster de comportamiento: en los 9 clusters evaluados, el modelo
único también ganó en todos (esta comparación es solo informativa — los
clusters no son un concepto de negocio estable como para enrutar
clientes reales en producción, a diferencia del segmento).

## 5. Comparación de modelos de propensión

Se armó un banco de 6 candidatos y se compararon con **validación
cruzada estratificada de 5 pliegues** (no un solo split train/test) — se
reporta el promedio y la variación entre los 5 pliegues, más confiable
que un solo número:

| Modelo | AUC promedio | KS promedio | Por qué está en la lista |
|---|---|---|---|
| **LightGBM** | **0.846** | **0.548** | Ganador — boosting, captura no linealidades |
| HistGradientBoosting | 0.845 | 0.547 | Otra implementación de boosting (la de scikit-learn), para no depender de una sola librería |
| Random Forest | 0.835 | 0.532 | Bagging, robusto a outliers |
| Árbol de decisión | 0.820 | 0.515 | Reglas interpretables, dibujables directamente |
| Regresión logística L2 | 0.808 | 0.496 | El baseline simple y explicable de siempre |
| Naive Bayes Gaussiano | 0.789 | 0.469 | Referencia de piso a propósito — asume variables independientes, algo que sabemos falso acá |

**Deliberadamente NO se incluyeron** K-Nearest Neighbors ni Support
Vector Machines: ninguno escala razonablemente a 676,911 filas sin
aproximaciones (KNN compara cada predicción contra toda la base; SVM con
núcleo no lineal entrena peor que O(n²)) — decisión de alcance declarada.

Regla de decisión: gana el de mayor AUC promedio; uno más complejo que
la logística solo la desplaza si mejora ≥ 0.02 puntos. LightGBM mejoró
0.038 sobre la logística — gana con margen claro, no por 0.001.

Entre el 1º y 2º lugar (LightGBM vs. HistGradientBoosting) la diferencia
sí es de solo 0.001 — a simple vista podría ser ruido entre pliegues. Una
prueba t pareada sobre el AUC de cada uno de los 5 pliegues (misma lógica
que en la sección 4) responde eso con un número, no a ojo:

| Comparación | Diferencia de AUC | Estadístico t | p-valor | Conclusión |
|---|---|---|---|---|
| LightGBM vs. HistGradientBoosting | +0.0007 | 6.13 | 0.004 | LightGBM gana (significativo) |

Con casi 135 mil clientes de prueba en cada pliegue, hasta una diferencia
tan chica resulta estadísticamente significativa — la elección de
LightGBM no es arbitraria, aunque la diferencia práctica frente a
HistGradientBoosting sea mínima.

Las probabilidades del ganador se ajustaron ("calibraron") para que un
20% de probabilidad realmente signifique que, de cada 100 clientes así,
cerca de 20 adoptan de verdad — necesario porque esa probabilidad se
multiplica por un monto de dinero más adelante.

## 6. Tratamiento del desbalance de clases

Con solo 5.47% de adopción real, hay que decirle al modelo que le preste
más atención a los pocos casos positivos. Se comparó, sobre el modelo
ganador, con la misma validación cruzada (el balanceo aplicado *solo* en
los datos de entrenamiento de cada pliegue, nunca en los de prueba, para
no inflar el resultado con fuga de información):

| Estrategia | AUC promedio | KS promedio |
|---|---|---|
| **`class_weight='balanced'` (la que se usa)** | **0.846** | **0.548** |
| Submuestreo aleatorio | 0.845 | 0.546 |
| SMOTE (sobremuestreo sintético) | 0.793 | 0.457 |

Con evidencia, no solo con el argumento teórico: `class_weight='balanced'`
gana. SMOTE salió notablemente peor — genera clientes sintéticos
interpolando entre casos reales, y con 37 mil adoptantes reales ya
disponibles, esos casos inventados parecen aportar ruido en vez de
ayuda.

## 7. Comparación de modelos de monto de inversión

Este cálculo solo se hace sobre los clientes que sí adoptan. Se comparó,
con la misma lógica de validación cruzada, un banco de 4 candidatos:

| Modelo | Sesgo agregado (± = mejor) | MAE |
|---|---|---|
| **LightGBM Regressor** | **6.89%** | $18.4M |
| Random Forest Regressor | 7.19% | $18.5M |
| GLM Gamma | 7.62% | $18.6M |
| Regresión cuantílica (mediana) | **86.63%** | $14.6M |

**Ojo con este resultado, no es un error de lectura**: la regresión
cuantílica tiene el MENOR error promedio (MAE) pero el MAYOR sesgo
agregado, por mucho. La razón: predice la mediana, que en una
distribución con cola tan pesada como el monto invertido queda muy por
debajo del promedio — y es el promedio el que hay que sumar bien para el
tamaño total del negocio (`logic.sizing` suma el monto esperado de ~640
mil clientes). Por esto el criterio de selección es el **sesgo agregado**,
no el MAE.

A diferencia de la sección 5 (donde la diferencia entre 1º y 2º lugar sí
resultó significativa), acá conviene comprobar si el margen entre
LightGBM Regressor (6.89%) y Random Forest Regressor (7.19%) es real o
ruido, con la misma prueba t pareada sobre el sesgo absoluto de cada uno
de los 5 pliegues:

| Comparación | Diferencia de sesgo absoluto | Estadístico t | p-valor | Conclusión |
|---|---|---|---|---|
| LightGBM Regressor vs. Random Forest Regressor | −0.30 puntos porcentuales | −0.34 | 0.75 | Sin diferencia significativa |

La diferencia NO es estadísticamente significativa — es una decisión de
punto estimado, no un resultado contundente. Se mantiene LightGBM
Regressor porque además de tener el mejor sesgo puntual, es la misma
familia de modelo que ya se usa para el modelo de propensión, lo que
simplifica el mantenimiento del sistema.

**Error real #1**: la primera vez que se entrenó el GLM Gamma,
sobreestimaba el total en +567%, por un problema al construir las
variables de categoría (colinealidad perfecta, la "trampa de la variable
dummy"). Se corrigió con `drop_first=True` + comprimir la escala de las
variables de dinero antes de escalarlas — ver
`logic.train_propensity.build_preprocessor`.

**Error real #2**: al ganar LightGBM Regressor en vez del GLM, la
primera corrida completa del pipeline se cayó con `ValueError: scale <
0`. La causa: a diferencia del GLM (que por su fórmula matemática con
`exp()` nunca puede predecir negativo), un LightGBM SÍ puede predecir un
monto negativo para un cliente atípico, al extrapolar fuera de lo que
vio entrenando. Se corrigió poniendo un piso de $1 en cualquier
predicción de monto (`VolumeModel.predict`, en `logic/train_volume.py`).

**Error real #3**: con ese mismo cambio de modelo, la dispersión que
alimenta la simulación de incertidumbre (`logic.sizing`) se calculó al
principio como un promedio, y un solo cliente con predicción casi cero
(pero monto real de millones) disparó ese promedio a **94.6 billones** —
la simulación colapsó a un rango de $0 en las tres bandas (P10/P50/P90).
Se corrigió cambiando ese promedio por una **mediana** (mucho más
resistente a un par de casos extremos) — con eso, la dispersión quedó en
0.97 (un número razonable) y el rango de incertidumbre volvió a tener
sentido ($476.9 mil millones – $491.9 mil millones).

Estos tres errores, encontrados y corregidos con evidencia en el camino,
son parte de por qué se puede confiar en el resultado final — no porque
nunca hubo errores, sino porque cuando aparecieron se investigaron hasta
la causa y se corrigieron, en vez de ignorarlos o maquillar el número.

## 8. Simulación Monte Carlo del resultado final

El monto total esperado no se reporta como un solo número seco. Se
simula el proceso completo miles de veces (`N_BOOTSTRAP` repeticiones,
ver `config.py`): en cada repetición, cada uno de los 640,007 clientes
"tira una moneda" cargada con su propia probabilidad de adopción
calibrada, y a los que salen cara se les asigna un monto tomado de una
distribución Gamma con la misma media (la que predijo el modelo de
monto) y la misma dispersión real (0.97, medida en la sección 7) que se
encontró en los datos — nunca un rango inventado a mano. El resultado es
la distribución completa de 1,000 totales posibles, visible como
histograma en la pestaña "Resumen ejecutivo" del tablero, no solo los
tres percentiles (P10/P50/P90). La desviación estándar de esa simulación
(~$5.7 mil millones sobre un total de ~$484 mil millones, menos del 2%)
muestra qué tan concentrado queda el resultado una vez se suman casi 640
mil clientes — la ley de los grandes números hace que el total agregado
sea mucho más predecible que la situación de un cliente individual.

## 9. Limitaciones del modelo

- Solo pudimos comprobar el resultado contra ~10 meses reales, no los 12
  meses que pedía el negocio — es el máximo que dan los datos disponibles.
- La tabla de clientes es un solo dato fijo, no tiene fecha exacta —
  pequeño riesgo de estar usando información un poco más nueva de la que
  correspondería en ese punto del tiempo.
- El ingreso estimado por el banco solo existe para el 85% de los
  clientes elegibles; al resto no se le inventó un número, se le marcó
  como "sin dato".
- La "plata que se cambia de producto" (canibalización) no se calculó
  con un modelo — no hay ninguna pista en los datos de qué canal
  elegiría el cliente — se usó un supuesto de negocio (ver
  `docs/OPERATING_MODEL.md` y `config.py`).
- La prueba de hipótesis de la sección 4 tiene poca potencia estadística
  (solo 5 pliegues por comparación) — es mejor que comparar promedios a
  ojo, pero con más datos en el futuro convendría repetirla con más
  pliegues o con una validación cruzada repetida varias veces, para
  tener aún más confianza en la conclusión.
- El enrutamiento por segmento (sección 4) se re-evalúa cada vez que se
  corre `scripts/run_pipeline.py` con datos nuevos — la decisión de hoy
  (ningún segmento se enruta) no es permanente, es lo que la evidencia
  actual sostiene.
