"""Aquí se arma la tabla final, una fila por cliente, juntando todo lo
que sabemos de él hasta una fecha de corte: sus datos personales
(`clientes`), su historial en cada producto (usando las funciones de
`panel.py`) y su ingreso estimado.

Este archivo solo junta información — no decide qué es "plata ociosa" ni
calcula ninguna fórmula de negocio (eso pasa después, en `logic.target`).
Es, literalmente, el paso de "poner todo en una sola mesa" antes de que
alguien más se siente a analizarlo.
"""

from __future__ import annotations

import pandas as pd

from crean_invest.pipeline.panel import summarize_balance_history, wide_latest_balance

_SALDO_TABLES = {
    "aho_cte": "aho_cte",
    "bolsillos": "bolsillos",
    "fiducuenta": "fiducuenta",
    "inv_virtual_cdt": "inv_virtual_cdt",
    "invesbot": "invesbot",
}


def build_feature_panel(
    clean: dict[str, pd.DataFrame], cutoff: str | pd.Timestamp
) -> pd.DataFrame:
    """Devuelve una tabla con una fila por cliente, para una fecha de corte dada.

    Si un cliente no tiene historial en alguna tabla de producto antes del
    corte, esas columnas quedan vacías (no se rellenan con 0). Es a
    propósito: "no tenemos información" y "tiene saldo cero" no son lo
    mismo, y quien use esta tabla más adelante (`logic`) necesita poder
    distinguirlas antes de decidir qué hacer con cada caso.
    """
    panel = clean["clientes"][
        [
            "numero_id",
            "grupo_edad",
            "desc_genero",
            "desc_segmento",
            "desc_tipo_de_vivienda",
            "tipo_vivienda_informado",
            "ingresos_mensuales",
            "total_egresos_mensuales",
            "total_activos",
            "total_pasivos",
            "total_patrimonio",
        ]
    ].copy()

    for prefix, key in _SALDO_TABLES.items():
        wide = wide_latest_balance(clean[key], cutoff, prefix)
        summary = summarize_balance_history(clean[key], cutoff, prefix)
        panel = panel.merge(wide, on="numero_id", how="left")
        panel = panel.merge(summary, on="numero_id", how="left")

    est = clean["estimador_ing"][["numero_id", "estimador_ingreso"]].rename(
        columns={"estimador_ingreso": "estimador_ingreso"}
    )
    panel = panel.merge(est, on="numero_id", how="left")
    panel["estimador_ingreso_informado"] = panel["estimador_ingreso"].notna()

    return panel
