"""Pruebas de la limpieza de datos: que los duplicados se quiten de
verdad, que los valores absurdos se ajusten sin borrar al cliente, y que
los datos que faltan se marquen en vez de inventarse."""

import numpy as np
import pandas as pd

from crean_invest.pipeline.clean import (
    clean_clientes,
    clean_aho_cte,
)


def test_clean_clientes_dedups_exact_duplicates():
    raw = pd.DataFrame(
        {
            "numero_id": [1, 1, 2],
            "grupo_edad": ["18-25", "18-25", "26-35"],
            "desc_genero": ["femenino", "femenino", "masculino"],
            "desc_segmento": ["personal", "personal", "personal"],
            "desc_tipo_de_vivienda": [None, None, "PROPIA"],
            "ingresos_mensuales": [2_000_000.0, 2_000_000.0, 3_000_000.0],
            "total_egresos_mensuales": [200_000.0, 200_000.0, 300_000.0],
            "total_activos": [0.0, 0.0, 1_000_000.0],
            "total_pasivos": [0.0, 0.0, 0.0],
            "total_patrimonio": [0.0, 0.0, 1_000_000.0],
        }
    )
    out = clean_clientes(raw)
    assert len(out) == 2
    assert out["numero_id"].is_unique


def test_clean_clientes_caps_sentinel_outliers_and_flags_them():
    raw = pd.DataFrame(
        {
            "numero_id": [1, 2],
            "grupo_edad": ["18-25", "26-35"],
            "desc_genero": ["femenino", "masculino"],
            "desc_segmento": ["personal", "personal"],
            "desc_tipo_de_vivienda": [None, "PROPIA"],
            "ingresos_mensuales": [9_000_008_796_700.0, 3_000_000.0],
            "total_egresos_mensuales": [200_000.0, 300_000.0],
            "total_activos": [0.0, 1_000_000.0],
            "total_pasivos": [0.0, 0.0],
            "total_patrimonio": [0.0, 1_000_000.0],
        }
    )
    out = clean_clientes(raw)
    assert out.loc[out["numero_id"] == 1, "ingresos_mensuales_outlier_capped"].item()
    assert out.loc[out["numero_id"] == 1, "ingresos_mensuales"].item() == 500_000_000
    assert not out.loc[out["numero_id"] == 2, "ingresos_mensuales_outlier_capped"].item()


def test_clean_clientes_flags_missing_tipo_vivienda_without_imputing():
    raw = pd.DataFrame(
        {
            "numero_id": [1],
            "grupo_edad": ["18-25"],
            "desc_genero": ["femenino"],
            "desc_segmento": ["personal"],
            "desc_tipo_de_vivienda": [None],
            "ingresos_mensuales": [1_000_000.0],
            "total_egresos_mensuales": [100_000.0],
            "total_activos": [0.0],
            "total_pasivos": [0.0],
            "total_patrimonio": [0.0],
        }
    )
    out = clean_clientes(raw)
    assert out["tipo_vivienda_informado"].item() is np.False_ or out["tipo_vivienda_informado"].item() is False
    assert pd.isna(out["desc_tipo_de_vivienda"].item())


def test_clean_aho_cte_floors_negative_ahorro_but_keeps_corriente_overdraft():
    raw = pd.DataFrame(
        {
            "fecha": ["2025-06-01", "2025-06-01", "2025-06-01"],
            "numero_id": [1, 2, 2],
            "producto": ["cuenta de ahorro", "cuenta de corriente", "CUENTA DE CORRIENTE"],
            "saldo": [-50.0, -13745.96, -13745.96],
        }
    )
    out = clean_aho_cte(raw)
    ahorro_row = out[out["producto"] == "CUENTA DE AHORRO"]
    corriente_rows = out[out["producto"] == "CUENTA DE CORRIENTE"]
    assert ahorro_row["saldo"].item() == 0.0
    assert (corriente_rows["saldo"] == -13745.96).all()


def test_clean_aho_cte_dedups_same_client_date_product():
    raw = pd.DataFrame(
        {
            "fecha": ["2025-06-01", "2025-06-01"],
            "numero_id": [1, 1],
            "producto": ["CUENTA DE AHORRO", "CUENTA DE AHORRO"],
            "saldo": [100.0, 200.0],
        }
    )
    out = clean_aho_cte(raw)
    assert len(out) == 1
    assert out["saldo"].item() == 200.0
