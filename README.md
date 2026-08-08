# CREAN — App de Inversiones: solución analítica

Este proyecto responde dos preguntas para el lanzamiento de la nueva App
de inversiones de CREAN: **¿qué clientes tienen más probabilidad de
empezar a invertir?** y **¿cuánta plata pondrían a invertir?** Con esas
dos respuestas se puede dimensionar el negocio y priorizar a quién
contactar primero.

**¿Quieres entender todo el proyecto sin leer código?** Empieza por
[`docs/MANUAL_DEL_PROYECTO.md`](docs/MANUAL_DEL_PROYECTO.md) — ahí está
contada la historia completa, en lenguaje simple: qué se hizo, qué se
encontró, qué decisiones se tomaron y por qué, incluyendo los cambios de
rumbo y un error real que se encontró y se corrigió en el camino.

Todo lo que hay aquí se construyó revisando primero los datos reales que
nos dieron (`data/`, 7 bases) — ninguna decisión se tomó "porque el
enunciado lo sugería", se tomó porque los datos la sostienen. Esa
inspección está en [`docs/EDA.md`](docs/EDA.md) y
[`docs/DATA_MODEL.md`](docs/DATA_MODEL.md).

**Sobre la carpeta `data/`**: son exactamente los archivos que CREAN
entregó para esta prueba técnica (el mismo `.zip` original, sin
modificar ni completar con nada externo). Se dejaron tal cual dentro del
repositorio para que cualquiera pueda clonar y correr
`python scripts/run_pipeline.py` de punta a punta sin depender de ninguna
fuente de datos externa.

## Trazabilidad con los entregables pedidos

Cada punto que pidió la prueba técnica tiene un lugar exacto en el
proyecto — nada quedó implícito ni repartido sin señalar:

| Entregable pedido | Dónde se resuelve |
|---|---|
| Modelo de datos analítico | [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md) (diseño) + `src/crean_invest/pipeline/` y `architecture/schemas.py` (implementación real) |
| Caracterización de los clientes | [`docs/EDA.md`](docs/EDA.md) + pestaña única del tablero, sección "2. Los datos" |
| Modelos de propensión de adopción y de monto a invertir | [`docs/MODELING.md`](docs/MODELING.md) (metodología completa) + tablero, secciones "5. Variables importantes" y "6. Modelos usados" |
| Dimensionamiento del negocio (cuántos clientes, cuánta plata) | Sección ["Resultados del dimensionamiento"](#resultados-del-dimensionamiento) de este README + tablero, sección "8. Resultados" |
| **Modelo conceptual y diagrama de procesos** (flujos de información, actores, puntos de decisión, cómo aporta a los objetivos de negocio y a los procesos de CREAN) | [`docs/PROCESS_MODEL.md`](docs/PROCESS_MODEL.md) — ver detalle abajo |
| **Esquema de operación** (cómo se generan/actualizan/consumen los resultados, seguimiento, mantenimiento y evolución) | [`docs/OPERATING_MODEL.md`](docs/OPERATING_MODEL.md) — ver detalle abajo |
| Tablero interactivo | `app/dashboard.py` (`streamlit run app/dashboard.py`) |

**`docs/PROCESS_MODEL.md`, sección por sección:**
- §1 *Roles y responsables* → los actores involucrados (cliente, sistemas del banco, proceso de datos, motor de cálculo, equipo comercial, App de Inversiones, equipo de datos, equipo de negocio).
- §2 *Flujo de información* → el diagrama de procesos en sí (diagrama Mermaid, de las 7 fuentes de datos hasta el consumo final), con el ciclo de retroalimentación incluido (lo que el cliente hace en la App vuelve a aparecer en los datos del mes siguiente).
- §3 *Puntos de decisión* → los 4 momentos donde alguien (negocio o el propio proceso) tiene que decidir algo, no el modelo solo.
- §4 *Integración con procesos existentes* → tabla explícita de cómo la solución aporta a 7 procesos que ya tiene CREAN (conciliación, monetización, gestión del servicio, administración de información, monitoreo, afiliación, administración de parámetros) — esto es lo que conecta el modelo con el cumplimiento de los objetivos de negocio.

**`docs/OPERATING_MODEL.md`, sección por sección:**
- §1 *Generación y actualización del resultado* → quién genera el resultado (`scripts/run_pipeline.py`), quién lo consume (`app/dashboard.py`, que nunca reentrena nada por su cuenta), y el diagrama de flujo entre ambos.
- §2 *Frecuencia de actualización* → cada cuánto se recalcula el resultado, cada cuánto se reentrena el modelo, y cada cuánto se revisan los supuestos de negocio, con el porqué de cada plazo.
- §3 *Monitoreo de desempeño del modelo* → el mecanismo de seguimiento: qué se compara cada mes (predicción vs. adopción real) y la regla concreta que dispara un reentrenamiento anticipado.
- §4 *Mantenimiento y evolución* → cómo cambia un supuesto de negocio sin tocar código, qué pasa si una fuente de datos cambia de formato, y por dónde crecería la solución si el negocio lo pide (datos con actualización casi diaria ya disponibles).
- §5 *Limitación operativa relevante* → la limitación del horizonte de 12 meses y cómo se va a corregir sola con el tiempo.

## Instalación y ejecución

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/Mac
pip install -r requirements.txt

# 1. Correr todo el proceso 
python scripts/run_pipeline.py

# 2. Abrir el tablero para ver los resultados
streamlit run app/dashboard.py

# 3. Correr las pruebas automáticas, para confirmar que nada se rompió
pytest tests/ -q
```

`requirements.txt` tiene las versiones exactas.

## Notebooks de análisis

En `notebooks/` hay 4 archivos que cuentan el mismo proceso pero de forma
narrada, con explicaciones y gráficos — no repiten código, solo llaman al
mismo motor que está en `src/crean_invest/`:

1. [`01_eda.ipynb`](notebooks/01_eda.ipynb) — revisión de las 7 bases de
   datos, limpieza, y el hallazgo de que se podía ver el momento real en
   que un cliente empieza a invertir.
2. [`02_target_y_whitespace.ipynb`](notebooks/02_target_y_whitespace.ipynb)
   — cómo se definió a quién llamamos "cliente propenso a invertir", qué
   variables realmente ayudan a predecirlo, y si el segmento de negocio
   ya alcanza o hacía falta ver el comportamiento con más detalle.
3. [`03_modelado.ipynb`](notebooks/03_modelado.ipynb) — el banco completo
   de modelos que se compararon (6 para adopción, 4 para monto, no solo
   2), el balanceo de clases, y los errores reales que se encontraron y
   se corrigieron en el camino.
4. [`04_dimensionamiento.ipynb`](notebooks/04_dimensionamiento.ipynb) —
   el resultado final de negocio: cuántos clientes, cuánta plata.

Si quieres leer el razonamiento de corrido, empieza por los notebooks. Si
quieres modificar o reutilizar el código, `src/crean_invest/` es la
fuente original — los notebooks solo la consumen, no duplican nada.

## Arquitectura del código

```
src/crean_invest/
├── config.py       # Todos los supuestos de negocio en un solo lugar (tasas, plazos, umbrales)
├── pipeline/       # Trae los datos crudos y los deja limpios y listos
├── architecture/   # "Guardias" que revisan que los datos tengan la forma correcta en cada paso
├── utils/          # Funciones de apoyo (formato de números, métricas)
└── logic/          # Donde vive la definición del target, el entrenamiento y el cálculo final
```

Regla simple que se respetó en todo el proyecto: cada capa solo habla con
la capa de al lado, nunca se salta pasos. Así, si algo se rompe, es fácil
saber en qué parte buscar.

## Decisiones metodológicas clave

| Decisión | Qué se hizo | Cómo se comprobó |
|---|---|---|
| A quién llamamos "propenso a invertir" | No usamos una regla inventada — miramos quién de verdad empezó a invertir después del 1 de septiembre de 2025, entre quienes no invertían antes de esa fecha | 676,911 clientes sin inversión antes del corte; 37,047 sí invirtieron después (5.47%) — ver `docs/EDA.md` |
| Por qué esa fecha y no otra | Probamos 4 fechas distintas | El 1 de septiembre deja ver casi 10 meses hacia adelante, el máximo posible con estos datos |
| Cuánta plata "ociosa" tiene cada cliente para invertir | Su plata líquida (ahorros + corriente + bolsillos) menos un colchón de 3 meses de gastos | No se usó el patrimonio total porque puede incluir cosas que no se pueden invertir fácil, como una casa |
| Cuánto pierde por no invertir esa plata | Esa plata ociosa multiplicada por la diferencia entre la tasa de invertir y la de tener plata parada | Tasas de mercado declaradas como supuesto (ningún dato trae una tasa real) — con un rango bajo/medio/alto |
| ¿El segmento de negocio (personal/plus/preferencial) alcanza? | Se comprobó con una prueba de hipótesis (Kruskal-Wallis) + un agrupamiento por comportamiento (K-means, sin usar el nivel de riqueza) + una prueba t pareada sobre el AUC por pliegue | Combinar segmento y cluster predice significativamente mejor que el segmento solo (AUC 0.78 vs. 0.67; diferencia +0.110, t=74.23, **p<0.001**) — ver `docs/MODELING.md` |
| ¿Conviene un modelo por segmento, o uno único? | Se compararon los 2 mejores modelos, por segmento y por cluster, contra el modelo único, con una **prueba t pareada por pliegue** (no solo comparar promedios) | Ningún segmento gana con significancia real (p > 0.05 en personal, plus, y preferencial-LightGBM); en preferencial-HistGradientBoosting el modelo **único** gana de forma significativa (p=0.010) — se mantiene un solo modelo desplegado, con el enrutador listo para activarse solo si algún segmento gana en el futuro |
| Qué variables usar en el modelo | **Método principal** (decide qué entra): AUC + p-valor de Mann-Whitney, variable por variable. **Método secundario** (solo confirma/cuestiona, no decide): importancia de un Random Forest con todas las variables juntas | Ingreso/patrimonio/liquidez predicen bien solas (método principal); "disciplina de ahorro" casi no predice sola (AUC≈0.50), pero el Random Forest la muestra relevante combinada con otras — se interpreta como señal de interacción, no se usa para decidir inclusión |
| Qué modelo usar para "adopta o no" | Se compararon 6 candidatos (no solo 2) con validación cruzada de 5 pliegues, con una prueba t pareada entre el 1º y 2º lugar | LightGBM ganó con AUC 0.846, por encima de HistGradientBoosting (0.845) de forma estadísticamente significativa (diferencia +0.0007, t=6.13, p=0.004) aunque la diferencia práctica es mínima; la logística simple quedó en 0.808 |
| Cómo balancear las clases (solo 5.47% adopta) | Se comparó `class_weight='balanced'` contra SMOTE y submuestreo, con evidencia | `class_weight='balanced'` ganó (AUC 0.846); SMOTE salió peor (0.793) — con tantos datos reales, inventar clientes sintéticos no ayudó |
| Qué modelo usar para "cuánto invierte" | Se compararon 4 candidatos; gana el de menor sesgo agregado, no el de menor error promedio, con una prueba t pareada entre el 1º y 2º lugar | LightGBM Regressor ganó (sesgo 6.9%) sobre Random Forest Regressor (7.2%), pero la diferencia NO es estadísticamente significativa (t=-0.34, p=0.75) — es una decisión de punto estimado, no una diferencia contundente; se encontraron y corrigieron 2 errores reales en el camino (predicciones negativas, y un promedio que se disparó a billones) — ver `docs/MODELING.md` §8 |
| Plata que se cambia de producto (no es plata nueva) | Se reporta aparte de la plata nueva, con un supuesto de qué tanto migraría | No se puede predecir con los datos disponibles — se deja como supuesto explícito, no oculto |
| Rango de incertidumbre del resultado final | Se simuló el proceso 1,000 veces (Monte Carlo) con los parámetros reales de los modelos, no solo se reportó P10/P50/P90 | El histograma completo de las 1,000 simulaciones está visible en el tablero (pestaña "Resumen ejecutivo") — la desviación estándar es ~$5.7 mil millones, menos del 2% del total esperado, un rango bastante angosto |

El detalle completo de cada una está en `docs/MANUAL_DEL_PROYECTO.md`
(la historia) y en `docs/MODELING.md` / `docs/EDA.md` (el detalle técnico).

## Resultados del dimensionamiento

- **640,007** clientes que hoy no invierten y podrían empezar ·
  **220,216** que ya invierten en algún producto del banco.
- **~32,740** clientes con probabilidad de adopción esperada.
- **Plata nueva esperada**: ~$484 mil millones de pesos (podría estar
  entre $477 mil millones y $491 mil millones).
- **Plata que podría migrarse desde otros productos**: ~$1,509 mil
  millones (esto NO es plata nueva para el banco, es un traslado interno).
- **Lo que se está perdiendo por no invertir**: ~$174 mil millones de
  pesos al año, entre todos los clientes.

Estos números se recalculan cada vez que se corre
`python scripts/run_pipeline.py` — no están escritos "a mano" en ningún
lado del código, son el resultado real de la última corrida.

## Documentación del proyecto

- [`docs/MANUAL_DEL_PROYECTO.md`](docs/MANUAL_DEL_PROYECTO.md) — la
  historia completa del proyecto, en lenguaje simple. **Empieza por aquí.**
- [`docs/DATA_MODEL.md`](docs/DATA_MODEL.md) — qué información se usó, de
  dónde salió cada dato, y cómo se conecta todo.
- [`docs/EDA.md`](docs/EDA.md) — qué tan buena era la información, qué se
  tuvo que limpiar, y qué variables sí sirven.
- [`docs/MODELING.md`](docs/MODELING.md) — cómo se construyeron y
  compararon los modelos, incluyendo el error que se corrigió.
- [`docs/PROCESS_MODEL.md`](docs/PROCESS_MODEL.md) — quién usa esta
  información, cómo fluye, y en qué procesos de CREAN encaja.
- [`docs/OPERATING_MODEL.md`](docs/OPERATING_MODEL.md) — cada cuánto hay
  que actualizar esto y cómo saber si el modelo se desactualizó.

## Limitaciones conocidas

- Se pidió estimar a 12 meses, pero los datos solo alcanzan para
  comprobar contra ~10 meses reales — es lo máximo que da la información
  disponible (13 meses en total).
- La tabla de clientes es un solo dato fijo, no está fechada exactamente en
  el momento del análisis — hay un riesgo pequeño de estar usando
  información un poco más reciente de la que deberíamos para ese punto
  en el tiempo.
- El dato de tipo de vivienda casi no existe (falta en 7 de cada 10
  clientes) — se usa solo como "informado / no informado", nunca se
  inventó un valor.
- El ingreso estimado por el banco solo existe para el 87% de los
  clientes elegibles.
- El modelo de monto es bueno para el total agregado, pero no hay que
  confiar en él para adivinar el monto exacto de un cliente puntual con
  mucha plata.
- El porcentaje de "plata que migra desde otro producto" (30%) es un
  supuesto, no algo calculado — es el número menos sólido de todo el
  dimensionamiento y el primero que habría que revisar con el negocio.
