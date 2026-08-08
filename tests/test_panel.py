"""Pruebas de cómo se arma el resumen por cliente a partir del historial
de saldos: que nunca se cuele información de fechas posteriores al corte
(eso sería "ver el futuro"), y que los cálculos de comportamiento
(cuántas veces hubo movimiento, si el saldo subió o bajó) den lo que
deberían dar en un caso sencillo y controlado."""

import pandas as pd

from crean_invest.pipeline.panel import (
    latest_balance_as_of,
    summarize_balance_history,
    wide_latest_balance,
)


def _saldo_df():
    return pd.DataFrame(
        {
            "numero_id": [1, 1, 1, 2, 2],
            "fecha": pd.to_datetime(
                ["2025-06-01", "2025-08-01", "2025-10-01", "2025-06-01", "2025-09-01"]
            ),
            "producto": ["BOLSILLOS"] * 5,
            "saldo": [100.0, 300.0, 900.0, 50.0, 50.0],
        }
    )


def test_latest_balance_as_of_excludes_records_on_or_after_cutoff():
    df = _saldo_df()
    out = latest_balance_as_of(df, "2025-10-01")
    # el registro justo en la fecha de corte NO debe contar -- solo lo que pasó ANTES
    row = out[out["numero_id"] == 1].iloc[0]
    assert row["saldo"] == 300.0
    assert row["fecha"] == pd.Timestamp("2025-08-01")


def test_latest_balance_as_of_empty_before_cutoff():
    df = _saldo_df()
    out = latest_balance_as_of(df, "2025-01-01")
    assert out.empty


def test_wide_latest_balance_pivots_by_producto():
    df = _saldo_df()
    wide = wide_latest_balance(df, "2025-12-01", prefix="bolsillos")
    assert "saldo_bolsillos_bolsillos" in wide.columns
    assert wide.set_index("numero_id").loc[1, "saldo_bolsillos_bolsillos"] == 900.0
    assert wide.set_index("numero_id").loc[2, "saldo_bolsillos_bolsillos"] == 50.0


def test_summarize_balance_history_counts_and_trend():
    df = _saldo_df()
    summary = summarize_balance_history(df, "2025-12-01", prefix="bolsillos").set_index(
        "numero_id"
    )
    assert summary.loc[1, "n_obs_bolsillos"] == 3
    assert summary.loc[2, "n_obs_bolsillos"] == 2
    # cliente 1: saldo crece de 100 a 900 -> tendencia positiva grande
    assert summary.loc[1, "tendencia_bolsillos"] > summary.loc[2, "tendencia_bolsillos"]
    # cliente 2: saldo constante (50 -> 50) -> tendencia 0
    assert summary.loc[2, "tendencia_bolsillos"] == 0.0


def test_summarize_balance_history_excludes_post_cutoff_data():
    df = _saldo_df()
    summary_early = summarize_balance_history(df, "2025-07-01", prefix="bolsillos").set_index(
        "numero_id"
    )
    # solo el registro de 2025-06-01 cuenta para el cliente 1 antes del 2025-07-01
    assert summary_early.loc[1, "n_obs_bolsillos"] == 1
