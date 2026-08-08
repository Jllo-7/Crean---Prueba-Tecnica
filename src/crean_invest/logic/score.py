"""Este archivo genera la recomendación real de hoy: toma los modelos ya
entrenados y los aplica sobre los clientes actuales, usando la
información más reciente disponible. Es distinto de `target.py`, que
arma la tabla con datos del pasado para entrenar y comprobar el modelo --
aquí ya no se está entrenando nada, solo se está usando lo aprendido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from crean_invest.config import CANNIBALIZATION_MIGRATION_RATE, SCORING_CUTOFF
from crean_invest.logic.target import (
    build_ratio_features,
    compute_whitespace_yield_gap,
    select_model_features,
    split_investor_population,
)
from crean_invest.pipeline.features import build_feature_panel


def build_scoring_panel(clean: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Arma la tabla de clientes con la información más reciente, y los
    separa en dos grupos: los que todavía no invierten (a estos se les
    va a calcular la probabilidad de adopción) y los que ya invierten en
    algún producto del banco (a estos se les calcula la posible
    canibalización, más abajo)."""
    panel = build_feature_panel(clean, SCORING_CUTOFF)
    non_investors, investors = split_investor_population(panel)
    non_investors = build_ratio_features(compute_whitespace_yield_gap(non_investors))
    investors = build_ratio_features(compute_whitespace_yield_gap(investors))
    return non_investors, investors


def score_non_investors(
    non_investors: pd.DataFrame,
    calibrated_propensity_model,
    volume_model,
) -> pd.DataFrame:
    """Le pregunta a los dos modelos, cliente por cliente: ¿qué tan
    probable es que adopte? y ¿cuánto invertiría si lo hace? Con esas dos
    respuestas se calcula el "valor esperado" (probabilidad × monto), que
    es el número que se usa para priorizar a quién contactar primero.

    `volume_model` es un `VolumeModel` (ver `logic.train_volume`) -- una
    envoltura que sabe predecir sin que a este archivo le tenga que
    importar si por dentro ganó el GLM Gamma o alguno de los otros
    candidatos del banco de modelos."""
    X, _numeric, _categorical = select_model_features(non_investors)

    df = non_investors.copy()
    df["p_adopcion"] = calibrated_propensity_model.predict_proba(X)[:, 1]
    df["monto_esperado_si_adopta"] = volume_model.predict(X)
    df["valor_esperado"] = df["p_adopcion"] * df["monto_esperado_si_adopta"]
    return df


def score_investors(investors: pd.DataFrame) -> pd.DataFrame:
    """Para los clientes que YA invierten en algún producto del banco no
    se usa ningún modelo -- no hay ninguna pista en los datos de qué
    canal elegiría un cliente para invertir. En cambio, se aplica un
    supuesto de negocio simple: qué porcentaje de esa plata ya invertida
    podría pasarse a la nueva App (`CANNIBALIZATION_MIGRATION_RATE`, ver
    config.py). Este número se reporta siempre por separado de la plata
    nueva, porque no es lo mismo: es plata que ya estaba en el banco, solo
    cambiaría de producto."""
    df = investors.copy()
    df["canibalizacion_potencial"] = df["aum_actual_inversion"] * CANNIBALIZATION_MIGRATION_RATE
    return df
