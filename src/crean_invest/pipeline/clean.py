"""Aquí se limpian los datos que trajo `ingest.py`: se quitan duplicados,
se corrigen valores que no tienen sentido, y se dejan los tipos de dato
correctos (fechas como fechas, números como números).

Importante: este archivo no sabe nada de modelos ni de "quién va a
invertir" — solo deja los datos limpios y confiables. Lo que sale de aquí
pasa primero por una revisión de forma (en `architecture/schemas.py`)
antes de que cualquier otra parte del proyecto lo use.
"""

from __future__ import annotations

import pandas as pd

from crean_invest.config import OUTLIER_CAPS_COP

_FINANCIAL_COLS = list(OUTLIER_CAPS_COP.keys())

# Estos son los productos donde un saldo negativo NO tiene sentido (a
# diferencia de una Cuenta Corriente, donde estar en negativo es normal:
# es un sobregiro real, como cuando el banco te presta un poquito porque
# gastaste más de lo que tenías).
_NON_OVERDRAFT_PRODUCTS = {
    "CUENTA DE AHORRO",
    "BOLSILLOS",
    "FIDUCUENTA",
    "CDT",
    "INVERSIÓN VIRTUAL",
    "INVESBOT",
}


def clean_clientes(raw: pd.DataFrame) -> pd.DataFrame:
    """Deja lista la tabla de clientes: sin duplicados, sin valores
    absurdos, y marcando qué datos faltan (en vez de inventarlos).

    Qué se hace exactamente (el porqué de cada número está en config.py):
    - Había 8 clientes repetidos exactamente igual -> se deja una sola copia.
    - El tipo de vivienda no está informado en 7 de cada 10 clientes -> se
      deja la columna tal cual, pero se agrega una columna extra
      (`tipo_vivienda_informado`) que dice sí/no si el dato existe. Así el
      resto del proyecto puede distinguir "no tiene casa propia" de
      "no sabemos qué tipo de vivienda tiene".
    - Algunos valores de ingresos/gastos/patrimonio eran imposibles (como
      9 billones de pesos de ingreso mensual) -> se les pone un techo
      razonable, y se deja una marca (`<columna>_outlier_capped`) de que
      ese valor se ajustó, para que quede rastro de qué se tocó y qué no.
    """
    df = raw.drop_duplicates(subset="numero_id", keep="first").copy()

    df["tipo_vivienda_informado"] = df["desc_tipo_de_vivienda"].notna()

    for col, cap in OUTLIER_CAPS_COP.items():
        capped_mask = df[col].abs() > cap
        df[f"{col}_outlier_capped"] = capped_mask.fillna(False)
        df.loc[capped_mask, col] = df.loc[capped_mask, col].clip(lower=-cap, upper=cap)

    return df


def _clean_saldo_table(raw: pd.DataFrame) -> pd.DataFrame:
    """Limpieza que se repite igual en las 5 tablas de saldo (todas tienen
    las mismas 4 columnas: numero_id, fecha, producto, saldo), así que se
    hizo una sola función en vez de copiar y pegar el mismo código 5 veces."""
    df = raw.copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["producto"] = df["producto"].str.strip().str.upper()

    # Si el producto no admite sobregiro y el saldo salió negativo, es un
    # dato raro -- se deja en cero en vez de dejar un número que no puede
    # existir en la realidad.
    non_overdraft = df["producto"].isin(_NON_OVERDRAFT_PRODUCTS)
    df.loc[non_overdraft & (df["saldo"] < 0), "saldo"] = 0.0

    # Si por error quedó más de un registro para el mismo cliente, misma
    # fecha y mismo producto, nos quedamos con el último (debería ser el
    # más confiable).
    return df.drop_duplicates(subset=["numero_id", "fecha", "producto"], keep="last")


def clean_aho_cte(raw: pd.DataFrame) -> pd.DataFrame:
    return _clean_saldo_table(raw)


def clean_bolsillos(raw: pd.DataFrame) -> pd.DataFrame:
    return _clean_saldo_table(raw)


def clean_fiducuenta(raw: pd.DataFrame) -> pd.DataFrame:
    return _clean_saldo_table(raw)


def clean_inv_virtual_cdt(raw: pd.DataFrame) -> pd.DataFrame:
    return _clean_saldo_table(raw)


def clean_invesbot(raw: pd.DataFrame) -> pd.DataFrame:
    return _clean_saldo_table(raw)


def clean_estimador_ing(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.drop_duplicates(subset="numero_id", keep="first").copy()
    df["producto"] = df["producto"].str.strip().str.upper()
    return df


def clean_all(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Limpia las 7 tablas de una sola vez y las devuelve todas juntas,
    listas para el siguiente paso (armar el panel por cliente)."""
    return {
        "clientes": clean_clientes(raw["clientes"]),
        "aho_cte": clean_aho_cte(raw["aho_cte"]),
        "bolsillos": clean_bolsillos(raw["bolsillos"]),
        "fiducuenta": clean_fiducuenta(raw["fiducuenta"]),
        "inv_virtual_cdt": clean_inv_virtual_cdt(raw["inv_virtual_cdt"]),
        "invesbot": clean_invesbot(raw["invesbot"]),
        "estimador_ing": clean_estimador_ing(raw["estimador_ing"]),
    }
