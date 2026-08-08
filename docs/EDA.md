# Análisis exploratorio de datos (EDA)

Antes de calcular nada, revisamos los datos reales que nos dieron.
Todos los números de este documento salen de correr el proceso completo
contra `data/` (podés reproducirlos vos mismo con
`python scripts/run_pipeline.py`) — no son estimaciones ni supuestos.

## 1. Fuentes de datos disponibles

7 bases de datos. Ninguna trae una tasa de interés ya calculada (eso lo
explicamos más adelante, en `docs/MODELING.md`), y ninguna de las 5
tablas de productos tiene un solo dato fijo por cliente — todas son un
historial con fecha, como se explica en detalle en `docs/DATA_MODEL.md`.

| Tabla | Filas | Clientes distintos | Desde / hasta | Cada cuánto hay dato |
|---|---|---|---|---|
| `clientes` | 860,231 (860,223 sin repetir) | 860,223 | un solo dato, sin fecha | — |
| `crean_aho_cte` | 1,000,000 | 475,719 | 2025-06-01 → 2026-06-07 | como mensual, pero disperso |
| `crean_bolsillos` | 1,000,000 | 260,714 | 2025-06-01 → 2026-06-01 | como mensual, pero disperso |
| `crean_fiducuenta` | 1,000,000 | 181,021 | 2025-06-01 → 2026-06-06 | como mensual, pero disperso |
| `crean_inv_virtual_cdt` | 994,177 | 84,104 | 2025-06-01 → 2026-06-30 | casi todos los días |
| `invesbot` | 1,000,000 | 5,214 | 2025-06-01 → 2026-06-24 | casi todos los días |
| `estimador_ing` | 745,792 | 745,792 (1 por cliente) | un solo dato, sin fecha | — |

Revisamos que todos los clientes que aparecen en las tablas de productos
también existieran en la tabla base de clientes: **el 100% coincide, sin
excepción**. Tampoco encontramos filas repetidas por error dentro de cada
tabla de saldo.

## 2. Limpieza de datos (ver el código en `pipeline/clean.py`)

- **8 clientes estaban duplicados exactamente igual** en `clientes` —
  mismo cliente, mismos datos, dos veces. Se dejó una sola copia de cada uno.
- **El tipo de vivienda casi no está informado**: falta en 591,699 de
  860,223 clientes (68.8%). En vez de inventar un valor para esos casos,
  se dejó como "no informado" — así el modelo sabe la diferencia entre
  "vive arrendado" y "no sabemos".
- **Algunos valores de ingresos, gastos y patrimonio eran absurdos** —
  números como 9 billones de pesos de ingreso mensual, imposibles para
  una persona natural (el 99.9% de los clientes gana menos de 45.6
  millones al mes). Son errores de carga de datos, no clientes reales.
  Se les puso un techo alto y razonable (muy por encima de cualquier
  cliente real) para que no distorsionen los promedios, pero sin borrar
  al cliente de la base:

  | Variable | Cuántos casos se ajustaron | De cuánto |
  |---|---|---|
  | Ingresos mensuales | 73 | 0.0085% |
  | Gastos mensuales | 181 | 0.0210% |
  | Total de activos | 100 | 0.0116% |
  | Total de pasivos | 58 | 0.0067% |
  | Patrimonio | 97 | 0.0113% |

- **Saldos en negativo**: es normal que una cuenta corriente esté en
  negativo (eso es un sobregiro, pasa en la vida real — encontramos
  1,467 casos así). No es normal que una cuenta de ahorros esté en
  negativo; los 3 casos que encontramos así se llevaron a cero.
- **6,173 clientes tienen patrimonio negativo** (deben más de lo que
  tienen) — esto es un dato real y válido, no se tocó.

## 3. Caracterización de la base de clientes

- **Por tipo de cliente (segmento)**: 75.1% son clientes "personal",
  22.8% "plus" y 2.1% "preferencial" (los de mayores ingresos/patrimonio).
- **Por edad**: la mayoría están entre 36-49 años (27.5%) y 26-35 años
  (24.7%); los de 18-25 años son la minoría (12.8%).
- **Por género**: 55% mujeres, 45% hombres, y un pequeño grupo (171
  clientes) en otras categorías, que se conservaron tal cual, sin
  agruparlas artificialmente.

## 4. Hallazgo clave: evidencia observada de adopción

Como las tablas de productos tienen fecha, pudimos ver el momento exacto
en que cada cliente empezó a tener un producto de inversión — y ese
momento **no está concentrado en un solo día**, está repartido a lo
largo de casi todo el año de datos. Eso significa que teníamos, ya
adentro de los datos, ejemplos reales de "este cliente no invertía, y en
este momento empezó a invertir".

Probamos usar distintas fechas como punto de corte para ver qué tan bien
se veía este fenómeno:

| Fecha de corte | Clientes sin inversión en esa fecha | Cuántos empezaron a invertir después | Porcentaje |
|---|---|---|---|
| 2025-09-01 | 676,829 | 37,047 | 5.47% |
| 2025-10-01 | 665,095 | 25,313 | 3.81% |
| 2025-11-01 | 659,696 | 19,914 | 3.02% |
| 2025-12-01 | 655,876 | 16,094 | 2.45% |

Se eligió el 1 de septiembre de 2025 porque deja ver más meses hacia
adelante (más parecido a los 12 meses que pedía el negocio) sin
sacrificar demasiada historia hacia atrás. El razonamiento completo está
en `docs/MANUAL_DEL_PROYECTO.md`.

## 5. Validación de variables predictoras

Antes de meter una variable al modelo, se probó sola: ¿esta variable, por
sí misma, distingue bien entre quien empezó a invertir y quien no? Para
medir eso se usa una métrica llamada AUC, que va de 0.5 (la variable no
sirve, es como tirar una moneda) a 1.0 (la variable predice perfecto). Al
lado se reporta el p-valor de la prueba de hipótesis formal detrás de ese
número (Mann-Whitney U — es, matemáticamente, la misma prueba que el
AUC, solo que expresada como probabilidad de error en vez de porcentaje).

| Variable | AUC | p-valor | Promedio en quienes sí invirtieron | Promedio en quienes no |
|---|---|---|---|---|
| Ingreso mensual | **0.747** (bien) | ≈0 | 5.5 millones | 2.7 millones |
| Ingreso estimado por el banco | **0.727** (bien) | ≈0 | 5.4 millones | 3.0 millones |
| Total de activos | 0.685 (bien) | ≈0 | 141.7 millones | 60.0 millones |
| Patrimonio | 0.664 (bien) | ≈0 | 95.8 millones | 45.3 millones |
| Relación ingreso/gasto | 0.598 (algo) | ≈0 | 18.7 | 14.4 |
| Cuánto pierde por no invertir | 0.590 (algo) | ≈0 | $205 mil | $33 mil |
| Actividad en Bolsillos | 0.553 (poco) | ≈0 | — | — |
| Total de deudas | 0.540 (poco) | ≈0 | 16.6 millones | 6.3 millones |
| Variación del saldo en Bolsillos | 0.539 (poco) | ≈0 | — | — |
| Gastos mensuales | 0.535 (poco) | ≈0 | — | — |
| Relación deuda/activos | 0.526 (poco) | ≈0 | — | — |
| Si el saldo en Bolsillos venía subiendo | **0.503 (nada)** | ≈0 (pero mira la nota abajo) | 38,941 | 16,237 |
| Si el saldo en Ahorros venía subiendo | **0.500 (nada)** | **0.283 (no significativo)** | — | — |
| Qué tan reciente fue la última actividad en Ahorros | 0.498 (nada) | **0.067 (no significativo)** | — | — |
| Qué tan reciente fue la última actividad en Bolsillos | 0.451 (nada) | ≈0 | — | — |

**Un detalle importante sobre los p-valores, no solo sobre el AUC**: con
casi 677 mil clientes, hasta una diferencia mínima entre grupos sale
"estadísticamente significativa" (p≈0) aunque no sirva para nada en la
práctica — por eso el AUC importa más que el p-valor para decidir si una
variable es útil. Dicho eso, dos variables (si el saldo en Ahorros venía
subiendo, y qué tan reciente fue la actividad en Ahorros) ni siquiera
llegan a ser significativas — con este tamaño de muestra, eso es una
señal fuerte de que en verdad no hay diferencia real ahí, no es un
problema de falta de datos.

**La sorpresa**: esperábamos que "si el cliente ahorra seguido y de
forma disciplinada en Bolsillos" fuera una señal fuerte de que va a
invertir. Los datos dicen que casi no importa por sí sola (0.45-0.55,
prácticamente nada). Lo que sí importa, y mucho, es cuánto gana y cuánto
tiene disponible. Estas variables débiles no se sacaron del modelo, pero
tampoco se les da el protagonismo que el enunciado original sugería —
se ajustó la interpretación a lo que el dato realmente muestra.

**Un giro interesante**: cuando se miran todas las variables JUNTAS (con
un Random Forest, no una por una), esas mismas variables de Bolsillos que
solas no predecían nada aparecen entre las más importantes — probablemente
porque interactúan con otras variables (por ejemplo, con el nivel de
ingreso) de una forma que un chequeo variable-por-variable no puede ver.
El detalle completo de este hallazgo, y de cómo cambió el diseño del
modelo, está en `docs/MODELING.md`, secciones 3 y 5.

## 6. Limitaciones de los datos

- No sabemos, dentro de "Bolsillos", cuántas metas de ahorro distintas
  tiene cada cliente ni para qué está ahorrando — solo vemos un saldo
  total por fecha.
- La tabla de clientes es un solo dato fijo, no tiene fecha — así que no
  podemos saber con exactitud cómo era el perfil financiero de un
  cliente en el momento preciso del corte que usamos para el modelo.
