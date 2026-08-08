## 1. Problema de negocio

CREAN, el equipo de nuevos negocios, va a lanzar una App para
que sus clientes actuales inviertan. Antes de lanzarla
necesitan responder dos preguntas de negocio:

1. **¿Qué clientes tienen más probabilidad de usar la App para invertir?**
2. **¿Cuánta plata pondrían a invertir en el próximo año?**

Y con esas dos respuestas, dimensionar el negocio: cuántos clientes,
cuánta plata, en qué segmentos enfocarse primero para el lanzamiento.

Además nos pidieron construir todo con buenas prácticas: un flujo de
datos ordenado y trazable, modelos con su metodología justificada, un
tablero para ver los resultados, y explicar cómo esto encaja en los
procesos que ya tiene el equipo de CREAN (afiliar clientes, monitorear el
servicio, conciliar transacciones, etc.).

## 2. Exploración inicial de los datos

El enunciado original sugería ciertas variables como probablemente
útiles — por ejemplo, que la "disciplina de ahorro" en Bolsillos sería
una buena señal de quién va a invertir. En vez de dar eso por hecho,
abrimos las 7 bases de datos reales que nos dieron y las revisamos una
por una: cuántos clientes tiene cada una, qué tan completa está la
información, si hay datos raros o duplicados, y qué tan seguido se
actualiza cada tabla.

Ese paso cambió el rumbo del proyecto varias veces. El detalle completo
está en `docs/EDA.md` y `docs/DATA_MODEL.md`, pero los hallazgos que más
importaron fueron estos tres:

- Las tablas de productos (Ahorros, Bolsillos, Fiducuenta, CDT/Inversión
  Virtual, Invesbot) no tienen un solo dato fijo por cliente — son un
  historial de casi 13 meses (junio 2025 a junio 2026) con el saldo en
  distintas fechas. Eso quiere decir que, en vez de adivinar quién va a
  invertir, **podíamos ver directamente el momento en que un cliente
  invirtió por primera vez**, porque ya había pasado en los datos.
- Algunos valores de ingresos y patrimonio eran absurdos (números como 9
  mil millones de pesos de ingreso mensual de una persona natural) —
  claramente errores de carga, no clientes reales excepcionalmente
  ricos. Había que limpiarlos sin borrar a los clientes de verdad con
  plata (el segmento "preferencial").
- El tipo de vivienda no estaba informado para 7 de cada 10 clientes —
  una variable que en teoría suena útil, en la práctica casi no sirve
  porque casi no hay dato.

## 3. Definición de la variable objetivo

Esta es la parte más delicada de todo el proyecto, así que vale la pena
explicarla despacio.

**La forma fácil (y equivocada) de hacerlo** sería decir: "un cliente
propenso a invertir es uno que ya tiene un producto de inversión
parecido". El problema es que eso es hacer trampa sin darse cuenta —
estarías prediciendo quién *ya* invierte, no quién *va a empezar* a
invertir.

**Lo que hicimos en cambio**: como las tablas de productos tienen fechas,
pudimos hacer esto:

1. Elegimos una fecha de corte en el pasado (1 de septiembre de 2025).
2. Miramos quién, hasta esa fecha, **no tenía ningún producto de
   inversión** (ni Fiducuenta, ni CDT, ni Inversión Virtual, ni
   Invesbot). Esos son 676,911 clientes.
3. Miramos, de esos, quiénes **sí abrieron uno** entre esa fecha y el
   final de los datos (junio 2026). Fueron 37,047 — un 5.47%.
4. Ese "sí abrió uno" es nuestro target: es un hecho que de verdad pasó,
   no una regla inventada.

**¿Por qué el 1 de septiembre y no otra fecha?** Probamos varias fechas.
El 1 de septiembre fue el mejor balance: deja ver casi 10 meses hacia
adelante (el máximo posible con estos datos) sin quedarnos con muy poca
historia hacia atrás.

**La limitación honesta que esto trae**: el negocio pidió estimar a 12
meses, pero los datos solo alcanzan para validar contra ~10 meses reales
de resultado. No lo escondimos — lo dejamos escrito en todos lados donde
corresponde como una limitación real, no un detalle menor.

## 4. Diseño metodológico del modelo

El modelo no se armó por partes sueltas — cada decisión de diseño se
sometió a la misma pregunta: ¿qué dicen los datos, no la intuición? Esto
incluye desde qué variables usar hasta si hacía falta un modelo por
segmento. El detalle técnico completo de cada punto de esta sección —
tablas, estadísticos, p-valores — está en `docs/MODELING.md`; acá se
resume la lógica y la conclusión de cada decisión.

### 4.1 Selección de variables

Cada variable se probó con dos métodos que responden preguntas
distintas, y para no dejarlo ambiguo, así se usa cada uno:

- **Método principal — prueba de hipótesis no paramétrica (Mann-Whitney
  U / AUC univariado)**: es el que decide qué variables entran al
  modelo. Compara cada variable sola contra la adopción real: el AUC
  (0.5 = no sirve, 1.0 = perfecto) y el p-valor de la prueba (son,
  matemáticamente, la misma prueba vista de dos formas).
- **Método secundario, confirmatorio — importancia de un Random
  Forest**: no decide inclusión ni exclusión. Se corre después, sobre
  las variables ya seleccionadas, para ver si el orden cambia cuando se
  miran todas juntas en vez de una por una.

**Lo que sí funcionó, y fuerte** (según el método principal): cuánto
gana el cliente, cuánto tiene, cuánta plata líquida tiene sin usar.

**La sorpresa**: la "disciplina de ahorro" en Bolsillos, sola, casi no
distingue nada (AUC ≈ 0.50) — contradice lo que esperábamos. Pero el
método secundario (Random Forest) mostró que esas mismas variables sí
aparecen entre las más importantes cuando se combinan con otras —
probablemente por interacciones (por ejemplo, con el nivel de ingreso)
que un chequeo variable-por-variable no puede detectar. No cambia qué
entra al modelo (ya estaba, por el método principal); cambia cómo se
interpreta: no es señal fuerte por sí sola, pero tampoco es ruido.

### 4.2 Validación estadística de la segmentación

Los clientes ya vienen segmentados por el banco (personal/plus/
preferencial). Esta pregunta se trató como una decisión de arquitectura
que hay que ganarse con evidencia, no con la intuición de "cada perfil
tiene necesidades distintas" ni con la comodidad de "un solo modelo es
más simple":

1. Una prueba de hipótesis (Kruskal-Wallis) confirmó que el segmento de
   negocio ya es, en buena parte, una función de la riqueza del cliente.
2. Se agruparon los clientes por **comportamiento financiero** (sin usar
   el nivel de riqueza, para no terminar "redescubriendo" el mismo
   segmento con otro nombre). Ese agrupamiento (9 grupos) predice la
   adopción tan bien o mejor que el segmento de negocio solo, y
   combinar los dos predice mejor que cualquiera por separado (AUC 0.78
   vs. 0.67) — y esa mejora sí es estadísticamente significativa (prueba
   t pareada, p<0.001), no un efecto de azar entre pliegues. Hay una
   estructura real que el segmento actual no capturaba del todo.
3. Con esa señal confirmada, la pregunta práctica: ¿conviene entrenar un
   modelo separado por grupo? Aquí no bastaba con comparar cuál AUC
   promedio se ve más alto (dos promedios pueden verse distintos solo
   por azar). Se usó una **prueba t pareada**, comparando pliegue por
   pliegue de la validación cruzada el modelo único contra el separado.

**El resultado, con rigor estadístico real**: en ningún segmento el
modelo separado ganó con significancia (p > 0.05 en personal, plus, y
en "preferencial" con LightGBM). Es más: en "preferencial" con
HistGradientBoosting, el modelo único le ganó al separado de forma
*estadísticamente significativa* (p=0.010) — probablemente porque ese
segmento es el más chico (4,533 clientes, 1,637 adoptantes) y un modelo
entrenado solo con esos pocos datos generaliza peor que uno que aprende
de los 676,911 clientes a la vez. Por cluster de comportamiento, el
modelo único también ganó en los 9 grupos.

**Decisión con evidencia**: el sistema queda preparado para entrenar y
enrutar un modelo dedicado a cualquier segmento que gane con
significancia real (`logic.segment_models.build_segment_router`) — pero
en esta corrida, ningún segmento la ganó, así que el modelo desplegado
es uno solo. No es una decisión tomada de antemano ni por pereza: es lo
que la prueba de hipótesis concluyó, y se puede repetir cuando haya más
datos.

### 4.3 Comparación de algoritmos de clasificación

Se compararon 6 modelos (logística, árbol de decisión, Random Forest,
Naive Bayes, LightGBM, HistGradientBoosting) con validación cruzada de 5
pliegues — no un solo split. Deliberadamente no se incluyeron KNN ni SVM
(no escalan a 676,911 filas sin aproximaciones). Ganó **LightGBM** (AUC
0.846) con un margen claro sobre la logística (0.808, mejora de 0.038,
por encima del umbral de 0.02 que se había fijado de antemano). Frente
al segundo lugar (HistGradientBoosting, 0.845) la diferencia es mínima
en magnitud, pero una prueba t pareada sobre el AUC por pliegue confirma
que sí es real (p=0.004), no ruido entre pliegues.

### 4.4 Tratamiento del desbalance de clases

Se comparó `class_weight='balanced'` contra SMOTE y submuestreo
aleatorio, con la misma validación cruzada. Ganó `class_weight='balanced'`
(AUC 0.846); SMOTE salió peor (0.793) — con 37 mil adoptantes reales ya
disponibles, inventar clientes sintéticos metió ruido en vez de ayudar.

### 4.5 Comparación de modelos de monto

Se compararon GLM Gamma, LightGBM Regressor, Random Forest Regressor y
regresión cuantílica, sobre los adoptantes reales. Ganó **LightGBM
Regressor**, elegido por el **sesgo agregado** (6.9%) y no por el error
promedio — la regresión cuantílica tenía el menor error promedio pero
subestimaba el total en 86.6%, porque predice la mediana, que en una
distribución con cola pesada queda muy por debajo del promedio que hay
que sumar bien para el tamaño del negocio. A diferencia de la comparación
de algoritmos de clasificación, acá el margen sobre el segundo lugar
(Random Forest Regressor, 7.2%) NO resultó estadísticamente significativo
(p=0.75) — es una decisión de punto estimado, no un resultado contundente.

## 5. Incidencias técnicas identificadas y resueltas

Construir esto no fue lineal — en el camino aparecieron tres errores
reales, y encontrarlos y corregirlos con evidencia es tan parte del
trabajo como el resultado final (detalle técnico completo de cada uno en
`docs/MODELING.md` §7):

1. **El GLM de monto sobreestimaba el total en +567%.** La causa: al
   construir las variables de categoría, se caía en la "trampa de la
   variable dummy" (colinealidad perfecta) que volvía el cálculo
   inestable. Se corrigió ajustando cómo se construyen esas variables.
2. **Al ampliar a un banco de modelos, LightGBM Regressor ganó el modelo
   de monto — y la primera corrida completa se cayó** porque, a
   diferencia del GLM (que nunca predice negativo por su fórmula
   matemática), LightGBM sí predijo un monto negativo para un cliente
   atípico. Se corrigió poniendo un piso de $1 en cualquier predicción.
3. **La dispersión que alimenta la simulación de incertidumbre se
   disparó a 94.6 billones**, calculada como un promedio que un solo
   cliente con predicción casi cero (pero monto real de millones)
   arruinó por completo — la simulación colapsó a un rango de $0. Se
   corrigió usando la mediana en vez del promedio, mucho más resistente
   a esos casos extremos.

## 6. Cálculo del resultado de negocio

Con los dos modelos (quién adopta, cuánto invierte) se calculó, cliente
por cliente, un "valor esperado" (probabilidad de adoptar multiplicada
por el monto esperado), y se sumó todo. Para el rango de incertidumbre,
se simuló el proceso miles de veces —cada cliente "tira una moneda"
cargada con su propia probabilidad, y a los que salen cara se les asigna
un monto con la misma dispersión real que encontró el modelo de monto—
usando parámetros que salieron de los propios modelos, no números
inventados. Esa simulación completa (no solo los tres percentiles P10/
P50/P90) queda visible como histograma en el tablero, en la pestaña
"Resumen ejecutivo" — un respaldo visual del rango, no solo una promesa.

También se separó, con mucho cuidado, dos cosas que NO son lo mismo:

- **Plata nueva**: liquidez que hoy no está en ningún producto de
  inversión del banco. Esto sí se calculó con los modelos.
- **Plata que se cambia de bolsillo**: clientes que ya invierten en
  otro producto del banco y que simplemente podrían mover esa plata a la
  nueva App. Esto no es negocio nuevo, es una migración interna — se
  reporta aparte, con un supuesto de qué tanta plata realmente se
  movería (no se modeló con machine learning, porque no hay ninguna
  señal en los datos de qué canal elegiría un cliente).

## 7. Entregables del proyecto

1. **Modelo de datos analítico** → construido en `src/crean_invest/pipeline/`
   y explicado en `docs/DATA_MODEL.md`.
2. **Caracterización de clientes** → `docs/EDA.md` y la pestaña de
   caracterización del tablero.
3. **Modelos de adopción y de monto** → `docs/MODELING.md`, con la
   metodología completa, el banco de modelos comparados, la validación
   de segmentación con prueba de hipótesis, y los errores corregidos.
4. **Dimensionamiento del negocio** → alrededor de 640 mil clientes
   elegibles, cerca de 32,740 con adopción esperada, ~$484 mil millones
   de pesos de plata nueva esperada (rango simulado de $477 mil millones
   a $492 mil millones), y ~$1,509 mil millones de plata que podría
   migrarse desde otros productos — números exactos y actualizados en
   `README.md` cada vez que se corre el proceso completo.
5. **Modelo conceptual y diagrama de procesos** → `docs/PROCESS_MODEL.md`.
6. **Esquema de operación** → `docs/OPERATING_MODEL.md`: cada cuánto se
   debe actualizar el cálculo, cómo se monitorea si el modelo se está
   desactualizando, y qué revisar cuando eso pase.
7. **Tablero** → una aplicación (Streamlit) con el dimensionamiento (con
   el histograma de la simulación Monte Carlo), el banco de modelos
   comparados, la validación de segmentación con la prueba de hipótesis,
   y la exploración de clientes uno por uno.

## 8. Reproducibilidad

- **Un entorno de instalación fijo** (`requirements.txt` + `.venv`): se
  probó de verdad instalando todo desde cero, y se comprobó que da
  exactamente el mismo resultado numérico que la corrida original.
- **Notebooks narrados** (`notebooks/01` a `04`): la misma lógica,
  contada paso a paso con explicaciones y gráficos.
- **Este manual**, para contar la historia completa en un solo lugar.

## 9. Limitaciones y próximos pasos

- La estimación es a ~10 meses reales, no a los 12 meses pedidos.
- La "plata que se cambia de bolsillo" usa un supuesto de qué porcentaje
  realmente migra (30%) — el número menos sólido del dimensionamiento.
- El modelo de monto tiene buena precisión para el total agregado, pero
  no para adivinar el monto exacto de un cliente individual.
- El enrutamiento por segmento se re-evalúa cada vez que corre
  `scripts/run_pipeline.py` con datos nuevos — la decisión de hoy
  (ningún segmento se enruta) no es permanente.

El listado completo y técnico de limitaciones está en `docs/MODELING.md`
§9 (modelo) y `docs/OPERATING_MODEL.md` §5 (operación).

---

*Para el detalle técnico de cada punto: `docs/DATA_MODEL.md`,
`docs/EDA.md`, `docs/MODELING.md`, `docs/PROCESS_MODEL.md`,
`docs/OPERATING_MODEL.md`, y el propio código en `src/crean_invest/`.*
