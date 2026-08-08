"""Genera una tabla de mentira, del mismo tamaño y forma que la tabla de
entrenamiento real, para poder probar el banco de modelos y la
segmentación sin tener que abrir las bases de datos reales -- eso hace
que los tests corran en segundos, no en minutos. No se usa en el
proyecto real, solo en las pruebas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crean_invest.logic.target import CATEGORICAL_MODEL_FEATURES, NUMERIC_MODEL_FEATURES


def make_synthetic_table(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f: rng.normal(100.0, 20.0, n) for f in NUMERIC_MODEL_FEATURES})

    df["grupo_edad"] = rng.choice(["18-25", "26-35", "36-49", "50-65", "65+"], n)
    df["desc_segmento"] = rng.choice(["personal", "plus", "preferencial"], n, p=[0.7, 0.25, 0.05])
    df["desc_genero"] = rng.choice(["femenino", "masculino"], n)
    df["tipo_vivienda_informado"] = rng.choice([True, False], n)
    df["estimador_ingreso_informado"] = rng.choice([True, False], n)
    assert set(CATEGORICAL_MODEL_FEATURES) <= {
        "grupo_edad", "desc_segmento", "desc_genero", "tipo_vivienda_informado",
        "estimador_ingreso_informado", "tiene_bolsillos", "tiene_aho_cte",
    }

    # la señal real: entre más "ingresos_mensuales", más probable que adopte
    z = (df["ingresos_mensuales"] - df["ingresos_mensuales"].mean()) / df["ingresos_mensuales"].std()
    prob = 1 / (1 + np.exp(-z))
    df["adopto"] = rng.random(n) < (prob * 0.6)
    df["monto_adoptado"] = np.where(df["adopto"], rng.gamma(2.0, 2_000_000.0, n), 0.0)
    df["numero_id"] = np.arange(n)
    return df
