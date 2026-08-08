# Modelo de datos

Este documento explica, en palabras simples, de dónde sale cada dato que
usa el proyecto, qué tan detallada es cada tabla, y cómo se conectan entre
sí. La idea es que cualquiera —no solo alguien tecnico— pueda entender
qué información entra al análisis y por qué se combina de esa manera.

## 1. Fuentes de datos

La prueba nos entregó 7 tablas (cada una es un archivo de base de datos).
Se dividen en dos tipos muy distintos, y esa diferencia es importante:

**Tipo A — un solo dato por cliente** (una sola fila por persona, sin fecha):

| Tabla | Qué tiene | Cuántos clientes |
|---|---|---|
| `clientes` | Edad, género, segmento, si vive en casa propia/arrendada, ingresos, gastos, lo que tiene y lo que debe | 860,223 |
| `estimador_ing` | Un ingreso mensual calculado por el banco a partir del movimiento de la cuenta (no lo que el cliente declaró, sino lo que el banco estima) | 745,792 (le falta a un 13%) |

**Tipo B — historial con fecha** (muchas filas por persona, una por cada
vez que se les tomó el saldo en una fecha):

| Tabla | Qué es | Cada cuánto hay datos |
|---|---|---|
| `crean_aho_cte` | Saldo en cuenta de ahorros y cuenta corriente | Como una vez al mes, pero no todos los meses para todos |
| `crean_bolsillos` | Saldo en "Bolsillos" (esas subcuentas de ahorro para metas) | Similar, mensual disperso |
| `crean_fiducuenta` | Saldo en Fiducuenta (un producto de inversión del banco) | Similar, mensual disperso |
| `crean_inv_virtual_cdt` | Saldo en CDT y en Inversión Virtual (dos productos de inversión, juntos en la misma tabla) | Casi todos los días |
| `invesbot` | Saldo en Invesbot (inversión automática) | Casi todos los días |

Las tablas de dato único nos dicen quién es el cliente hoy. Las tablas con historial nos dejan 
ver cómocambió su plata a lo largo de casi 13 meses (junio 2025 a junio 2026)
eso es lo que nos permitió, más adelante, ver el momento exacto en que un
cliente empezó a invertir por primera vez, en vez de tener que adivinarlo.

## 2. Modelo relacional

Todas las tablas comparten una misma columna, `numero_id`, que identifica
a cada cliente (es un código, no el nombre ni la cédula real). Verificamos
que el 100% de los clientes que aparecen en las tablas de productos
también existen en la tabla `clientes` — es decir, no hay ningún cliente
"huérfano" que aparezca en un producto sin tener un registro base. Eso nos
dio confianza para cruzar la información sin miedo a perder datos por el
camino.

```mermaid
erDiagram
    CLIENTES ||--o{ SALDO_AHORROS_CORRIENTE : "numero_id"
    CLIENTES ||--o{ SALDO_BOLSILLOS : "numero_id"
    CLIENTES ||--o{ SALDO_FIDUCUENTA : "numero_id"
    CLIENTES ||--o{ SALDO_CDT_INV_VIRTUAL : "numero_id"
    CLIENTES ||--o{ SALDO_INVESBOT : "numero_id"
    CLIENTES ||--o| ESTIMADOR_INGRESO : "numero_id"

    CLIENTES {
        int numero_id PK
        string segmento
        string grupo_edad
        float ingresos_mensuales
        float patrimonio
    }
    SALDO_AHORROS_CORRIENTE {
        int numero_id FK
        date fecha
        string producto
        float saldo
    }
    ESTIMADOR_INGRESO {
        int numero_id FK
        float estimador_ingreso
    }
```

*(Las otras 3 tablas de saldo tienen exactamente la misma forma que
`SALDO_AHORROS_CORRIENTE` — cliente, fecha, producto, saldo — así que no
se repiten en el diagrama para no saturarlo.)*

## 3. Construcción del panel analítico (grano de cliente)

Para poder comparar clientes entre sí y entrenar un modelo, necesitamos
que al final cada cliente tenga **una sola fila** con toda su información
resumida a una fecha de corte. El proceso es así:

1. **Elegimos una fecha de corte** (por ejemplo, "1 de septiembre de 2025").
2. **Para cada producto, buscamos el último saldo que el cliente tenía
   ANTES de esa fecha** — nunca después, porque eso sería "ver el
   futuro" antes de tiempo y haría trampa al modelo.
3. **Resumimos el comportamiento histórico** antes del corte: cuántas
   veces se le vio movimiento, si el saldo venía subiendo o bajando, hace
   cuánto es cliente del producto.
4. **Juntamos todo eso con el dato fijo de `clientes` y `estimador_ing`.**

El resultado es una tabla ancha, una fila por cliente, con todo lo que
sabíamos de él hasta ese momento — sin ninguna fuga de información del
futuro. Este mismo proceso se usa dos veces: una para entrenar y probar
el modelo (con una fecha de corte en el pasado, para poder comparar la
predicción contra lo que realmente pasó), y otra para generar la
recomendación real de hoy (con la fecha de corte más reciente disponible).

## 4. Trazabilidad de los resultados

Ningún número en el tablero o en los reportes "aparece de la nada". Toda
variable calculada se puede rastrear hasta su origen:

| Variable que ves | De dónde sale |
|---|---|
| Probabilidad de adopción | Calculada por el modelo, a partir de las variables de la fila de abajo |
| Monto esperado si adopta | Calculado por el modelo de monto, mismas variables |
| Liquidez total | Suma de los últimos saldos de Ahorros + Corriente + Bolsillos |
| Espacio disponible para invertir ("whitespace") | Liquidez total menos un colchón de seguridad (3 meses de gastos) |
| Lo que ya tiene invertido | Suma de los últimos saldos de Fiducuenta + CDT + Inversión Virtual + Invesbot |
| Lo que pierde por no invertir (yield gap) | Espacio disponible multiplicado por la diferencia entre la tasa de invertir y la de ahorrar |
| Ingreso, patrimonio, segmento, edad | Directo de la tabla `clientes`, después de la limpieza (ver §5) |

## 5. Limpieza de datos

Antes de calcular nada se hicieron 3 ajustes, todos documentados y
medibles:

- **8 clientes venían repetidos exactamente igual** en la tabla
  `clientes` (mismo cliente, misma fila, dos veces). Se dejó una sola copia.
- **Algunos valores de ingresos/gastos/patrimonio eran absurdos** —
  números como "9 mil millones de pesos de ingreso mensual", que
  claramente son un error de carga de datos, no un cliente real. Se les
  puso un techo razonable (muy por encima de lo que gana el cliente más
  rico real de la base) para que no distorsionen los promedios, pero sin
  borrar al cliente.
- **El tipo de vivienda no estaba informado para 7 de cada 10 clientes.**
  En vez de inventar un valor, se dejó como "no informado" — es una
  respuesta honesta, no un supuesto disfrazado de dato.

## 6. Cobertura y calidad de los datos

- El 100% de los clientes que aparecen en algún producto están en la
  tabla base `clientes` — no hay huecos ahí.
- El estimador de ingreso del banco solo existe para el 87% de los
  clientes — al 13% restante no se le inventa un número, se le marca
  como "sin dato" y el modelo lo trata así.
- Las tablas de Ahorros/Corriente/Bolsillos/Fiducuenta no tienen un dato
  para cada cliente cada mes — son datos dispersos, no un fila
  completo. Por eso, cuando un cliente "no aparece" en un mes, no
  significa que su saldo fue cero, significa que simplemente no hay un
  registro para esa fecha — y el código lo trata como "sin información",
  no como "cero", para no inventar un dato que no existe.

---

*Este documento es la versión narrada del modelo de datos. La versión
técnica (esquemas exactos, tipos de columna, reglas de validación) vive en
el código, en `src/crean_invest/architecture/schemas.py`, y se explica
paso a paso en `docs/EDA.md`.*
