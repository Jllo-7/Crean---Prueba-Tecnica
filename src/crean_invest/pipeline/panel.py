"""Este archivo resuelve un problema puntual: las tablas de saldo tienen
muchas filas por cliente (una por cada fecha), pero para comparar
clientes entre sí necesitamos UNA sola fila por cliente, "como estaba su
plata hasta tal fecha". Eso es lo que se llama aquí "armar el panel".

Este archivo no sabe qué producto es de inversión ni qué significa tener
mucho o poco saldo — eso lo decide `logic`, más adelante. Aquí solo se
resume el historial de saldos de forma genérica, para cualquier tabla que
tenga las columnas (numero_id, fecha, producto, saldo).

Un detalle importante: este mismo código se usa dos veces — una vez con
una fecha del pasado (para entrenar y comprobar el modelo) y otra vez con
la fecha de hoy (para generar la recomendación real). Usar el mismo
código las dos veces evita que, sin querer, se calcule la información
distinto en el entrenamiento que en el uso real.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def latest_balance_as_of(
    df: pd.DataFrame, cutoff: str | pd.Timestamp, id_col: str = "numero_id"
) -> pd.DataFrame:
    """Para cada cliente y cada producto, busca cuál fue el último saldo
    registrado ANTES de la fecha de corte (nunca en esa fecha ni después).

    Esto es a propósito: si se incluyera información de la fecha de corte
    en adelante, estaríamos "viendo el futuro" sin darnos cuenta, y el
    modelo parecería más bueno de lo que realmente es (porque en la vida
    real, al momento de calcular la recomendación, ese futuro todavía no
    existe).
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pre = df[df["fecha"] < cutoff_ts]
    if pre.empty:
        return pd.DataFrame(columns=[id_col, "producto", "saldo", "fecha"])
    idx = pre.groupby([id_col, "producto"])["fecha"].idxmax()
    return pre.loc[idx, [id_col, "producto", "saldo", "fecha"]].reset_index(drop=True)


def wide_latest_balance(
    df: pd.DataFrame, cutoff: str | pd.Timestamp, prefix: str, id_col: str = "numero_id"
) -> pd.DataFrame:
    """Toma el último saldo de cada producto (calculado arriba) y lo acomoda
    en columnas separadas, una por producto (por ejemplo:
    `saldo_aho_cte_cuenta_de_ahorro`, `saldo_aho_cte_cuenta_de_corriente`).

    Si un cliente no tiene ningún registro antes de la fecha de corte,
    simplemente no aparece en el resultado — a propósito NO se le pone un
    saldo de $0, porque "no tenemos el dato" y "tiene $0 de verdad" son dos
    cosas distintas, y mezclarlas sería inventar información. Más adelante,
    quien use esta tabla decide cómo tratar esos casos vacíos.
    """
    latest = latest_balance_as_of(df, cutoff, id_col)
    if latest.empty:
        return pd.DataFrame(columns=[id_col])
    wide = latest.pivot_table(
        index=id_col, columns="producto", values="saldo", aggfunc="last"
    )
    wide.columns = [f"saldo_{prefix}_{c.lower().replace(' ', '_')}" for c in wide.columns]
    return wide.reset_index()


def summarize_balance_history(
    df: pd.DataFrame, cutoff: str | pd.Timestamp, prefix: str, id_col: str = "numero_id"
) -> pd.DataFrame:
    """Resume cómo se comportó cada cliente ANTES de la fecha de corte:
    qué tan seguido tuvo movimiento, si el saldo venía subiendo o bajando,
    y desde hace cuánto es cliente de ese producto.

    Aquí se suman todos los productos de la tabla en un solo resumen (por
    ejemplo, en la tabla de Ahorros/Corriente se juntan las dos cuentas),
    porque lo que se busca es una idea general del comportamiento, no el
    detalle producto por producto (eso ya lo da la función de arriba).

    Qué calcula cada columna:
    - `n_obs_<nombre>`: cuántas veces se le vio movimiento antes del corte
      (una forma simple de medir qué tan activo es en ese producto).
    - `tenure_dias_<nombre>`: hace cuántos días apareció su primer registro
      (una forma de medir antigüedad).
    - `recencia_dias_<nombre>`: hace cuántos días fue la última vez que se
      le vio movimiento (entre más chico, más reciente fue su actividad).
    - `saldo_prom_<nombre>` y `saldo_cv_<nombre>`: cuánto tenía en
      promedio, y qué tan parejo o disparejo era ese saldo en el tiempo
      (el segundo número compara qué tanto varía el saldo respecto a su
      propio promedio). Si el cliente solo tiene un registro, no hay forma
      de medir variación, así que se deja en 0 — no es lo mismo que
      "sabemos que no varía", es "no tenemos suficiente historia para
      saberlo", pero es la mejor aproximación posible sin inventar datos.
    - `tendencia_<nombre>`: si comparamos el primer saldo que tuvo contra
      el último antes del corte, ¿subió o bajó, y cuánto? Esto es lo que
      usamos como aproximación de "disciplina de ahorro" — aunque el
      análisis posterior mostró que esta variable en particular casi no
      ayuda a predecir quién invierte (ver docs/EDA.md).
    """
    cutoff_ts = pd.Timestamp(cutoff)
    pre = df[df["fecha"] < cutoff_ts]
    if pre.empty:
        return pd.DataFrame(columns=[id_col])

    grouped = pre.groupby(id_col)
    first_fecha = grouped["fecha"].min()
    last_fecha = grouped["fecha"].max()
    first_saldo = pre.sort_values("fecha").groupby(id_col)["saldo"].first()
    last_saldo = pre.sort_values("fecha").groupby(id_col)["saldo"].last()
    mean_saldo = grouped["saldo"].mean()
    std_saldo = grouped["saldo"].std().fillna(0.0)
    n_obs = grouped["saldo"].size()

    out = pd.DataFrame(
        {
            f"n_obs_{prefix}": n_obs,
            f"tenure_dias_{prefix}": (cutoff_ts - first_fecha).dt.days,
            f"recencia_dias_{prefix}": (cutoff_ts - last_fecha).dt.days,
            f"saldo_prom_{prefix}": mean_saldo,
            f"saldo_cv_{prefix}": (std_saldo / mean_saldo.abs().clip(lower=1)).fillna(0.0),
            f"tendencia_{prefix}": (
                (last_saldo - first_saldo) / first_saldo.abs().clip(lower=1)
            ).replace([np.inf, -np.inf], np.nan).fillna(0.0),
        }
    )
    return out.reset_index()
