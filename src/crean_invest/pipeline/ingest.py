"""Este archivo solo hace una cosa: traer los datos de las 7 bases tal
cual están, sin limpiarlos ni cambiarles nada. La limpieza de verdad pasa
después, en `clean.py`. Separar "traer" de "limpiar" en dos archivos
distintos ayuda a que, si algo sale raro, sea fácil saber si el problema
viene de cómo leemos la base o de cómo la procesamos después.
"""

from __future__ import annotations

import sqlite3

import pandas as pd

from crean_invest.config import DB_PATHS


def _read_table(db_key: str, table: str) -> pd.DataFrame:
    path = DB_PATHS[db_key]
    with sqlite3.connect(path) as conn:
        # Forzamos a que el texto se lea como UTF-8. Sin esto, palabras con
        # tilde como "Inversión" se pueden ver mal (aunque el dato en sí
        # esté bien guardado, es solo un tema de cómo Python lo interpreta).
        conn.text_factory = lambda b: b.decode("utf-8")
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)


def read_clientes() -> pd.DataFrame:
    return _read_table("clientes", "clientes")


def read_aho_cte() -> pd.DataFrame:
    return _read_table("aho_cte", "crean_aho_cte")


def read_bolsillos() -> pd.DataFrame:
    return _read_table("bolsillos", "crean_bolsillos")


def read_fiducuenta() -> pd.DataFrame:
    return _read_table("fiducuenta", "crean_fiducuenta")


def read_inv_virtual_cdt() -> pd.DataFrame:
    return _read_table("inv_virtual_cdt", "crean_inv_virtual_cdt")


def read_invesbot() -> pd.DataFrame:
    return _read_table("invesbot", "invesbot")


def read_estimador_ing() -> pd.DataFrame:
    return _read_table("estimador_ing", "estimador_ing")


def read_all_raw() -> dict[str, pd.DataFrame]:
    """Trae las 7 tablas tal cual están en la base, sin limpiar nada todavía."""
    return {
        "clientes": read_clientes(),
        "aho_cte": read_aho_cte(),
        "bolsillos": read_bolsillos(),
        "fiducuenta": read_fiducuenta(),
        "inv_virtual_cdt": read_inv_virtual_cdt(),
        "invesbot": read_invesbot(),
        "estimador_ing": read_estimador_ing(),
    }
