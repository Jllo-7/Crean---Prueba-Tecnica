"""Aquí viven todos los números y supuestos de negocio del proyecto.

La idea de este archivo es simple: si alguien de negocio dice "cambiemos
la tasa" o "probemos con 6 meses de colchón en vez de 3", el cambio se
hace aquí, en una sola línea, y nunca hay que ir a buscar ese número
escondido dentro de la lógica de `pipeline`, `logic` o el tablero. Cada
número tiene al lado un comentario que explica de dónde salió y por qué
se eligió ese valor y no otro.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Dónde están los archivos
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

# Las 7 bases de datos que nos entregaron, una ruta por cada una.
DB_PATHS = {
    "clientes": DATA_DIR / "clientes.db",
    "aho_cte": DATA_DIR / "crean_aho_cte.db",
    "bolsillos": DATA_DIR / "crean_bolsillos.db",
    "fiducuenta": DATA_DIR / "crean_fiducuenta.db",
    "inv_virtual_cdt": DATA_DIR / "crean_inv_virtual_cdt.db",
    "invesbot": DATA_DIR / "invesbot.db",
    "estimador_ing": DATA_DIR / "estimador_ing.db",
}

# ---------------------------------------------------------------------------
# Qué tanto tiempo cubren los datos que nos dieron
# ---------------------------------------------------------------------------
# Esto lo confirmamos abriendo las 7 bases y mirando la fecha más antigua
# y la más nueva que tienen — no es un supuesto, es lo que hay de verdad.

DATA_START = "2025-06-01"
DATA_END = "2026-06-30"

# Estos son los productos que consideramos "de inversión" (los que le
# interesa vender a la nueva App). Ahorros/Corriente/Bolsillos NO cuentan
# como inversión — son productos para tener la plata a la mano, no para
# hacerla crecer.
INVESTMENT_PRODUCTS = {"FIDUCUENTA", "CDT", "INVERSIÓN VIRTUAL", "INVESBOT"}
LIQUIDITY_PRODUCTS = {"CUENTA DE AHORRO", "CUENTA DE CORRIENTE", "BOLSILLOS"}

# ---------------------------------------------------------------------------
# La fecha que usamos para entrenar y comprobar el modelo
# ---------------------------------------------------------------------------
# Por qué esta fecha y no otra: probamos 4 fechas distintas (del
# 2025-09-01 al 2025-12-01). Ganó la más temprana (2025-09-01) porque
# deja ver más meses hacia adelante para comprobar quién adoptó de verdad
# (~10 meses, lo más cerca posible a los 12 meses que pidió el negocio,
# ya que en total solo tenemos ~13 meses de datos) sin quedarnos con muy
# poca historia de comportamiento hacia atrás (3 meses antes del corte).
# Con esta fecha:
#   - 676,829 clientes no tenían ningún producto de inversión antes del corte
#   - de esos, 37,047 (5.47%) sí adoptaron uno entre el corte y DATA_END
# La comparación completa de las 4 fechas está en docs/EDA.md.
TRAIN_CUTOFF = "2025-09-01"
TRAIN_OUTCOME_END = DATA_END

# Esta es la fecha que se usa para calcular la recomendación real de hoy
# (no para entrenar, sino para generar el resultado que ve el negocio).
# Se usa TODA la historia disponible hasta esta fecha, para aprovechar el
# máximo de información de cada cliente. El resultado se presenta como
# "oportunidad a los próximos 12 meses", pero hay que ser honestos: eso es
# una proyección basada en un comportamiento que solo pudimos comprobar a
# ~10 meses reales (ver TRAIN_CUTOFF arriba) — la limitación está anotada
# en el README para que nadie la pase por alto.
SCORING_CUTOFF = "2026-07-01"  # un día después del último dato disponible

# De la plata que un cliente YA tiene invertida en otro producto del banco
# (Fiducuenta/CDT/Inversión Virtual/Invesbot), ¿qué porcentaje creemos que
# se pasaría a la nueva App si el cliente la usa? Este número NO sale de
# un modelo — no hay ninguna pista en los datos de qué canal elegiría el
# cliente — es un supuesto de negocio, igual de explícito que las tasas
# de la sección de "yield gap" más abajo.
CANNIBALIZATION_MIGRATION_RATE = 0.30


# ---------------------------------------------------------------------------
# Cómo se limpian los valores raros en clientes.db
# ---------------------------------------------------------------------------
# Al revisar los datos encontramos valores de ingresos/gastos/patrimonio
# que no tienen sentido para una persona natural (números como
# "9,000,008,796,700" — casi 9 billones de pesos de ingreso mensual). Son
# errores de carga, no clientes reales (el 99.9% de los clientes gana
# menos de 45.6 millones al mes). En vez de borrar a esos clientes, se les
# pone un techo bien alto — mucho más de lo que gana cualquier cliente
# real — para que no dañen los promedios ni el modelo.
OUTLIER_CAPS_COP = {
    "ingresos_mensuales": 500_000_000,       # como 11 veces el valor más alto real que vimos
    "total_egresos_mensuales": 500_000_000,  # como 10 veces el valor más alto real que vimos
    "total_activos": 50_000_000_000,          # como 11 veces el valor más alto real que vimos
    "total_pasivos": 10_000_000_000,          # como 11 veces el valor más alto real que vimos
    "total_patrimonio": 40_000_000_000,       # como 14 veces el valor más alto real que vimos
}

# ---------------------------------------------------------------------------
# Cuánta plata "ociosa" tiene un cliente disponible para invertir
# ---------------------------------------------------------------------------
# El colchón de seguridad es una regla clásica de finanzas personales:
# guardar 3 meses de gastos antes de pensar en invertir el resto. También
# probamos con 2 y 6 meses para ver qué tanto cambiaba el resultado (ver
# docs/MODELING.md).
LIQUIDITY_BUFFER_MONTHS = 3
LIQUIDITY_BUFFER_MIN_COP = 500_000  # un mínimo para clientes que reportan gastos casi en cero

# ---------------------------------------------------------------------------
# Cuánto pierde un cliente al año por no invertir su plata ociosa
# ---------------------------------------------------------------------------
# Estas tasas NO vienen de los datos — ninguna de las 7 tablas trae una
# tasa de interés real. Son un supuesto de mercado, con un caso base y dos
# escenarios alternativos (bajo/alto) para no depender de un solo número.
# El detalle está en el README.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class YieldRates:
    tasa_ahorro_ea: float   # lo que suele pagar una cuenta de ahorros/corriente al año
    tasa_inversion_ea: float  # lo que suele rendir un CDT o Fiducuenta al año


YIELD_SCENARIOS: dict[str, YieldRates] = {
    "bajo": YieldRates(tasa_ahorro_ea=0.015, tasa_inversion_ea=0.070),
    "base": YieldRates(tasa_ahorro_ea=0.010, tasa_inversion_ea=0.090),
    "alto": YieldRates(tasa_ahorro_ea=0.005, tasa_inversion_ea=0.110),
}
DEFAULT_YIELD_SCENARIO = "base"

# ---------------------------------------------------------------------------
# Números que controlan cómo se entrenan los modelos
# ---------------------------------------------------------------------------
RANDOM_SEED = 42  # fija la "semilla" al azar, para que cada corrida dé el mismo resultado
CALIBRATION_METHOD = "isotonic"  # forma de ajustar las probabilidades para que sean confiables
N_BOOTSTRAP = 1000  # cuántas veces se repite la simulación para calcular el rango de incertidumbre

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # carpeta donde se guardan los resultados ya calculados
